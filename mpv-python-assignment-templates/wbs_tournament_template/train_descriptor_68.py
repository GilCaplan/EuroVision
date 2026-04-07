"""
Train a tiny HardNet-style patch descriptor CNN — fast enough for CPU inference.

Architecture: 4 conv layers, ~150k params (~6x fewer than big model).
Target: < 0.3s for 1800 patches on CPU.

Run:  python3 train_descriptor.py
Output: weights.pth
"""
import os, glob, random, time
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Hyperparameters ───────────────────────────────────────────────────────────

N_EPOCHS       = 120
BATCH_SIZE     = 512
PAIRS_PER_IMG  = 80
LR             = 1e-3
MARGIN         = 1.0
CKPT_EVERY     = 5
PATIENCE       = 15
MIN_IMPROVE    = 5e-5


# ── Tiny model ────────────────────────────────────────────────────────────────

class PatchDescTiny(nn.Module):
    """Fast 4-layer descriptor — CPU-friendly, strides early to shrink spatial maps.
    Input : (N, 1, 32, 32) zero-mean/unit-std patches
    Output: (N, 128) L2-normalised descriptors
    """
    def __init__(self, dim=128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1,   16,  3, stride=2, padding=1, bias=False), nn.BatchNorm2d(16,  affine=False), nn.ReLU(),  # 16×16
            nn.Conv2d(16,  64,  3, stride=2, padding=1, bias=False), nn.BatchNorm2d(64,  affine=False), nn.ReLU(),  # 8×8
            nn.Conv2d(64,  128, 3,           padding=1, bias=False), nn.BatchNorm2d(128, affine=False), nn.ReLU(),  # 8×8
            nn.Conv2d(128, dim, 8, bias=False),                                                                      # 1×1
        )

    def forward(self, x):
        return F.normalize(self.features(x).squeeze(-1).squeeze(-1), p=2, dim=1)


# ── Loss ──────────────────────────────────────────────────────────────────────

def hardnet_loss(da, dp, margin=MARGIN):
    dist     = torch.cdist(da, dp)
    d_pos    = dist.diagonal()
    inf_diag = dist.clone().fill_diagonal_(float('inf'))
    d_neg_a  = inf_diag.min(dim=1)[0]
    d_neg_p  = inf_diag.min(dim=0)[0]
    return (F.relu(margin + d_pos - d_neg_a) +
            F.relu(margin + d_pos - d_neg_p)).mean() / 2.0


# ── Pair generation ───────────────────────────────────────────────────────────

def norm_patch(p):
    return (p - p.mean()) / (p.std() + 1e-6)


def generate_pairs(img, n_pairs=80, ps=32):
    h, w   = img.shape
    half   = ps // 2
    margin = half + 4
    if h < 2*margin+8 or w < 2*margin+8:
        return None, None

    diff = float(np.random.uniform(0.06, 0.28))
    src  = np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]], dtype=np.float32)
    nz   = ((np.random.rand(4,2).astype(np.float32)-0.5)*2*diff
             * np.array([[w,h]], dtype=np.float32))
    dst  = np.clip(src+nz, np.float32(0), np.array([w-1,h-1],np.float32)).astype(np.float32)
    try:
        H = cv2.getPerspectiveTransform(src, dst)
    except cv2.error:
        return None, None

    img_f = img.astype(np.float32) / 255.0
    img_w = cv2.warpPerspective(img_f, H, (w,h),
                                flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REFLECT_101)

    n_cand = n_pairs * 6
    ys  = np.random.randint(margin, h-margin, n_cand).astype(np.float32)
    xs  = np.random.randint(margin, w-margin, n_cand).astype(np.float32)
    pt1 = np.stack([xs,ys],1).reshape(-1,1,2).astype(np.float32)
    pt2 = cv2.perspectiveTransform(pt1, H).reshape(-1,2)

    ok  = ((pt2[:,0]>=margin)&(pt2[:,0]<w-margin)&
           (pt2[:,1]>=margin)&(pt2[:,1]<h-margin))
    xs1 = xs[ok][:n_pairs].astype(int)
    ys1 = ys[ok][:n_pairs].astype(int)
    xs2 = pt2[ok,0][:n_pairs].astype(int)
    ys2 = pt2[ok,1][:n_pairs].astype(int)
    if len(xs1) < 4:
        return None, None

    anc, pos = [], []
    for x1,y1,x2,y2 in zip(xs1,ys1,xs2,ys2):
        p1 = img_f[y1-half:y1+half, x1-half:x1+half]
        p2 = img_w[y2-half:y2+half, x2-half:x2+half]
        if p1.shape != (ps,ps) or p2.shape != (ps,ps):
            continue
        if random.random() < 0.5:
            p1 = np.clip(p1 * random.uniform(0.6,1.4), 0, 1)
        if random.random() < 0.5:
            p2 = np.clip((p2-0.5)*random.uniform(0.7,1.3)+0.5, 0, 1)
        if random.random() < 0.4:
            p1 = p1 + np.random.normal(0, 0.03, p1.shape).astype(np.float32)
        if random.random() < 0.4:
            p2 = p2 + np.random.normal(0, 0.03, p2.shape).astype(np.float32)
        anc.append(norm_patch(p1.astype(np.float32)))
        pos.append(norm_patch(p2.astype(np.float32)))

    if len(anc) < 4:
        return None, None
    return (torch.from_numpy(np.stack(anc)).unsqueeze(1),
            torch.from_numpy(np.stack(pos)).unsqueeze(1))


# ── Training loop ─────────────────────────────────────────────────────────────

def run_epoch(model, images, device, optimizer):
    random.shuffle(images)
    buf_a, buf_p, buf_n = [], [], 0
    total_loss = 0.0; n_steps = 0

    for img in images:
        ta, tp = generate_pairs(img, n_pairs=PAIRS_PER_IMG)
        if ta is None:
            continue
        buf_a.append(ta); buf_p.append(tp); buf_n += ta.shape[0]

        while buf_n >= BATCH_SIZE:
            a_all = torch.cat(buf_a, 0)
            p_all = torch.cat(buf_p, 0)
            ab = a_all[:BATCH_SIZE].to(device)
            pb = p_all[:BATCH_SIZE].to(device)
            rest_a = a_all[BATCH_SIZE:]; rest_p = p_all[BATCH_SIZE:]
            buf_a = [rest_a] if rest_a.shape[0] > 0 else []
            buf_p = [rest_p] if rest_p.shape[0] > 0 else []
            buf_n = rest_a.shape[0]

            optimizer.zero_grad()
            loss = hardnet_loss(model(ab), model(pb))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            total_loss += loss.item(); n_steps += 1

    return total_loss / max(n_steps, 1), n_steps


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    HERE = os.path.dirname(os.path.abspath(__file__))

    IMG_DIRS = [
        os.path.join(HERE, '../assignment_7_8_retrieval_template/data/imgs'),
        os.path.join(HERE, '../assignment_0_3_correspondences_template'),
    ]
    paths = []
    for d in IMG_DIRS:
        for ext in ('*.jpg', '*.jpeg', '*.png', '*.ppm'):
            paths.extend(glob.glob(os.path.join(d, ext)))
    images = []
    for p in paths:
        img = cv2.imread(p, 0)
        if img is None: continue
        h, w = img.shape
        if max(h,w) > 800:
            s = 800/max(h,w)
            img = cv2.resize(img,(int(w*s),int(h*s)),interpolation=cv2.INTER_AREA)
        images.append(img)
    print(f'Loaded {len(images)} images.', flush=True)

    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    print(f'Device: {device}', flush=True)

    model = PatchDescTiny(dim=128).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'Params: {n_params:,}', flush=True)

    # CPU speed check
    test_patches = torch.rand(1800, 1, 32, 32)
    model_cpu = PatchDescTiny(dim=128).eval()
    model_cpu(test_patches)  # warmup
    t0 = time.time()
    for _ in range(3):
        with torch.no_grad():
            model_cpu(test_patches)
    print(f'CPU inference 1800 patches: {(time.time()-t0)/3:.3f}s', flush=True)

    # Sanity check
    ta, tp = generate_pairs(images[0], n_pairs=32)
    assert ta is not None, 'generate_pairs failed!'
    print(f'Pair generation OK: {ta.shape}', flush=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=N_EPOCHS, eta_min=1e-5)

    SAVE      = os.path.join(HERE, 'weights.pth')
    CKPT_SAVE = os.path.join(HERE, 'weights_ckpt.pth')

    best_loss = float('inf')
    no_improve = 0
    train_start = time.time()

    for epoch in range(1, N_EPOCHS + 1):
        model.train()
        t0 = time.time()
        avg_loss, n_steps = run_epoch(model, images, device, optimizer)
        scheduler.step()
        elapsed = time.time() - t0
        total_elapsed = time.time() - train_start
        h_ = int(total_elapsed // 3600)
        m_ = int((total_elapsed % 3600) // 60)

        print(f'Epoch {epoch:3d}/{N_EPOCHS}  loss={avg_loss:.4f}  steps={n_steps}'
              f'  lr={scheduler.get_last_lr()[0]:.2e}  {elapsed:.0f}s'
              f'  [total {h_}h{m_:02d}m]', flush=True)

        if epoch % CKPT_EVERY == 0:
            torch.save(model.state_dict(), CKPT_SAVE)
            print(f'  [ckpt] saved weights_ckpt.pth', flush=True)

        if n_steps > 0 and avg_loss < best_loss - MIN_IMPROVE:
            best_loss = avg_loss
            no_improve = 0
            torch.save(model.state_dict(), SAVE)
            print(f'  [best] loss={best_loss:.4f}  saved weights.pth', flush=True)
        else:
            no_improve += 1
            print(f'  [no improve {no_improve}/{PATIENCE}]', flush=True)

        if no_improve >= PATIENCE:
            print(f'\nEarly stop after {epoch} epochs.', flush=True)
            break

    print(f'\nDone in {(time.time()-train_start)/60:.1f} min. Best loss={best_loss:.4f}', flush=True)
