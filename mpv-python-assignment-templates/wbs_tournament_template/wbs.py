# v2
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2


# ── CNN descriptor model (HardNet-style) ─────────────────────────────────────

class PatchDesc(nn.Module):
    """Fast 4-layer descriptor — CPU-friendly (~1.1M params).
    Strides early to shrink spatial maps quickly.
    Input: (N,1,32,32) → Output: (N,128) L2-normed."""
    def __init__(self, dim=128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1,   32,  3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32,  affine=False), nn.ReLU(),  # 16×16
            nn.Conv2d(32,  64,  3, stride=2, padding=1, bias=False), nn.BatchNorm2d(64,  affine=False), nn.ReLU(),  # 8×8
            nn.Conv2d(64,  128, 3,           padding=1, bias=False), nn.BatchNorm2d(128, affine=False), nn.ReLU(),  # 8×8
            nn.Dropout(0.1),
            nn.Conv2d(128, dim, 8, bias=False),                                                                      # 1×1
        )
    def forward(self, x):
        return F.normalize(self.features(x).squeeze(-1).squeeze(-1), p=2, dim=1)


def _best_device():
    """Pick the fastest available device for CNN inference."""
    if torch.backends.mps.is_available():
        return torch.device('mps')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')

def _load_desc_model():
    """Load CNN descriptor from weights.pth onto best available device."""
    weights = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weights_best.pth')
    if not os.path.exists(weights):
        return None, None
    dev   = _best_device()
    model = PatchDesc(dim=128).to(dev)
    model.load_state_dict(torch.load(weights, map_location=dev))
    model.eval()
    return model, dev

_DESC_MODEL, _DESC_DEV = _load_desc_model()


def _cnn_describe(patches):
    """Describe patches with CNN (MPS/CUDA/CPU). Falls back to RootSIFT if no weights.
    patches: (N,1,32,32) float32 — affine-normalised, orientation-aligned.
    Returns: (N,128) float32 L2-normalised descriptor on CPU.
    """
    if _DESC_MODEL is None:
        return _sift(patches)
    mu    = patches.mean(dim=(-2,-1), keepdim=True)
    sigma = patches.std(dim=(-2,-1), keepdim=True).clamp(min=1e-6)
    x     = ((patches - mu) / sigma).to(_DESC_DEV)
    with torch.no_grad():
        return _DESC_MODEL(x).cpu()


# Evaluation helper

def get_MAE_imgcorners(h, w, H_gt, H_est):
    pts = np.float32([[0,0],[0,h-1],[w-1,h-1],[w-1,0]]).reshape(-1,1,2)
    dst    = cv2.perspectiveTransform(pts, H_est).squeeze(1)
    dst_GT = cv2.perspectiveTransform(pts, H_gt).squeeze(1)
    return np.abs(dst - dst_GT).sum(axis=1).mean()


# ── Gaussian filters ──────────────────────────────────────────────────────────

def _gauss_ksize(sigma):
    return int(2 * math.ceil(sigma * 3.0) + 1)

def _gaussian1d(x, sigma):
    return torch.exp(-x**2 / (2.0*sigma**2)) / (math.sqrt(2.0*math.pi) * sigma)

def _gaussian_deriv1d(x, sigma):
    return -(x / sigma**2) * _gaussian1d(x, sigma)

def _gaussian_deriv2_1d(x, sigma):
    return ((x**2 / sigma**2 - 1.0) / sigma**2) * _gaussian1d(x, sigma)

def _filter2d(x, kernel):
    b, c, h, w = x.shape
    kH, kW = kernel.shape
    k = torch.flip(kernel, [0,1]).unsqueeze(0).unsqueeze(0).expand(c, 1, kH, kW)
    xp = F.pad(x, (kW//2, kW//2, kH//2, kH//2), mode='replicate')
    return F.conv2d(xp, k.to(dtype=x.dtype), groups=c)

def _gauss_filter2d(x, sigma):
    half = _gauss_ksize(sigma) // 2
    coords = torch.arange(-half, half+1, dtype=x.dtype, device=x.device)
    k = _gaussian1d(coords, sigma); k = k / k.sum()
    return _filter2d(_filter2d(x, k.unsqueeze(0)), k.unsqueeze(1))

def _spatial_grad(x, sigma):
    half = _gauss_ksize(sigma) // 2
    coords = torch.arange(-half, half+1, dtype=x.dtype, device=x.device)
    g  = _gaussian1d(coords, sigma); g = g / g.sum()
    dg = _gaussian_deriv1d(coords, sigma)
    b, c, h, w = x.shape
    out = torch.zeros(b, c, 2, h, w, dtype=x.dtype, device=x.device)
    out[:,:,0] = _filter2d(_filter2d(x, dg.unsqueeze(0)), g.unsqueeze(1))
    out[:,:,1] = _filter2d(_filter2d(x, dg.unsqueeze(1)), g.unsqueeze(0))
    return out


# ── Detectors (shared scale-space) ───────────────────────────────────────────

def _harris_response(x, sigma_d=1.0, sigma_i=1.5, alpha=0.05):
    gr = _spatial_grad(x, sigma_d)
    Ix, Iy = gr[:,:,0], gr[:,:,1]
    Ixx = _gauss_filter2d(Ix*Ix, sigma_i)
    Iyy = _gauss_filter2d(Iy*Iy, sigma_i)
    Ixy = _gauss_filter2d(Ix*Iy, sigma_i)
    return (Ixx*Iyy - Ixy**2 - alpha*(Ixx+Iyy)**2).clamp(min=0)

def _hessian_response(x, sigma_d=1.0):
    half = _gauss_ksize(sigma_d) // 2
    coords = torch.arange(-half, half+1, dtype=x.dtype, device=x.device)
    g   = _gaussian1d(coords, sigma_d); g = g / g.sum()
    dg  = _gaussian_deriv1d(coords, sigma_d)
    d2g = _gaussian_deriv2_1d(coords, sigma_d)
    Lxx = _filter2d(_filter2d(x, d2g.unsqueeze(0)), g.unsqueeze(1))
    Lyy = _filter2d(_filter2d(x, g.unsqueeze(0)), d2g.unsqueeze(1))
    Lxy = _filter2d(_filter2d(x, dg.unsqueeze(0)), dg.unsqueeze(1))
    return (Lxx * Lyy - Lxy**2).abs()

def _nms3d(x, th=0):
    pad = (1,1,1,1,1,1)
    xp = F.pad(x, pad, mode='constant', value=float('-inf'))
    d  = x.dim()
    u  = xp.unfold(d-3,3,1).unfold(d-2,3,1).unfold(d-1,3,1).reshape(*x.shape, 27)
    nb = torch.cat([u[...,:13], u[...,14:]], dim=-1).max(dim=-1)[0]
    return x * ((x > nb) & (x > th)).float()

def _topk_locs(nmsed, sigmas_t, max_kp, grid_size=4):
    """Top-k with grid-based spatial coverage.
    Divides the image into grid_size×grid_size cells; each cell contributes
    proportionally so keypoints spread across the image even in low-texture regions.
    """
    loc = torch.nonzero(nmsed)
    if loc.shape[0] == 0:
        return torch.zeros(0, 5, dtype=nmsed.dtype, device=nmsed.device)
    if loc.shape[0] <= max_kp:
        out      = loc.float()
        out[:,2] = sigmas_t[loc[:,2]]
        return out

    h = nmsed.shape[3]; w = nmsed.shape[4]
    vals    = nmsed[loc[:,0], loc[:,1], loc[:,2], loc[:,3], loc[:,4]]
    cell_h  = max(1, h // grid_size)
    cell_w  = max(1, w // grid_size)
    cy      = loc[:,3] // cell_h
    cx      = loc[:,4] // cell_w
    cell_id = cy * grid_size + cx
    n_cells = grid_size * grid_size
    per_cell = max(1, max_kp // n_cells)

    kept = []
    for c in range(n_cells):
        mask = (cell_id == c)
        if not mask.any():
            continue
        cidx = mask.nonzero(as_tuple=False).squeeze(1)
        k    = min(per_cell, cidx.shape[0])
        _, top = torch.topk(vals[cidx], k)
        kept.append(cidx[top])

    # Fill remaining budget with globally best unused points
    if kept:
        used   = torch.cat(kept)
        n_more = max_kp - used.shape[0]
        if n_more > 0:
            taken        = torch.zeros(loc.shape[0], dtype=torch.bool, device=loc.device)
            taken[used]  = True
            rest_idx     = (~taken).nonzero(as_tuple=False).squeeze(1)
            if rest_idx.shape[0] > 0:
                k2         = min(n_more, rest_idx.shape[0])
                _, top2    = torch.topk(vals[rest_idx], k2)
                kept.append(rest_idx[top2])
        keep = torch.cat(kept)
    else:
        _, keep = torch.topk(vals, max_kp)

    loc      = loc[keep]
    out      = loc.float()
    out[:,2] = sigmas_t[loc[:,2]]
    return out   # (N,5): b, c, sigma, y, x

def _detect_combined(x, n_levels=12, sigma_step=1.3,
                     max_kp_harris=1500, max_kp_hessian=600):
    """Build scale-space ONCE; run Harris and Hessian detectors on it."""
    b, ch, h, w = x.shape
    sigmas = [1.0] + [sigma_step**i for i in range(1, n_levels)]
    sigmas_t = torch.tensor(sigmas, dtype=x.dtype, device=x.device)

    ss = torch.zeros(b, ch, n_levels, h, w, dtype=x.dtype, device=x.device)
    ss[:,:,0] = x
    prev = 1.0
    for i in range(1, n_levels):
        inc = math.sqrt(max(sigmas[i]**2 - prev**2, 1e-8))
        ss[:,:,i] = _gauss_filter2d(ss[:,:,i-1], inc)
        prev = sigmas[i]

    flat    = ss.permute(0,2,1,3,4).reshape(b*n_levels, ch, h, w)
    sig_t   = sigmas_t.view(1, 1, n_levels, 1, 1)

    r_har   = _harris_response(flat).reshape(b, n_levels, ch, h, w).permute(0,2,1,3,4)
    nms_har = _nms3d(r_har * sig_t**4, th=1e-7)
    kp_har  = _topk_locs(nms_har, sigmas_t, max_kp_harris)

    r_hes   = _hessian_response(flat).reshape(b, n_levels, ch, h, w).permute(0,2,1,3,4)
    nms_hes = _nms3d(r_hes * sig_t**4, th=0.0)
    kp_hes  = _topk_locs(nms_hes, sigmas_t, max_kp_hessian)

    if kp_hes.shape[0] > 0:
        return torch.cat([kp_har, kp_hes], 0)
    return kp_har


# ── Affine patch extraction ───────────────────────────────────────────────────

def _affine_from_loc(kps):
    N = kps.shape[0]
    A = torch.eye(3, dtype=kps.dtype, device=kps.device).unsqueeze(0).repeat(N,1,1)
    s, y, x = kps[:,2], kps[:,3], kps[:,4]
    A[:,0,0] = s; A[:,1,1] = s; A[:,0,2] = x; A[:,1,2] = y
    return A, kps[:,0].long()

def _extract_patches(img, A, img_idxs, PS=32, ext=6.0):
    b, ch, h, w = img.shape
    N   = A.shape[0]
    lin = torch.linspace(-ext, ext, PS, dtype=img.dtype, device=img.device)
    gy, gx = torch.meshgrid(lin, lin, indexing='ij')
    ones   = torch.ones_like(gx).reshape(-1)
    grid_h = torch.stack([gx.reshape(-1), gy.reshape(-1), ones], 0)
    coords = (A.to(img.dtype) @ grid_h.unsqueeze(0))
    nx = (coords[:,0] / (w-1)) * 2.0 - 1.0
    ny = (coords[:,1] / (h-1)) * 2.0 - 1.0
    grid = torch.stack([nx, ny], 2).reshape(N, PS, PS, 2)
    img_exp = img.expand(N, ch, h, w)
    return F.grid_sample(img_exp, grid, mode='bilinear',
                         padding_mode='border', align_corners=True)


# ── Affine adaptation ─────────────────────────────────────────────────────────

def _affine_adapt(img, A, img_idxs, n_iter=5, PS=19, ext=5.0):
    """Iterative Harris-Affine shape adaptation (second moment matrix)."""
    c  = (PS - 1) / 2.0
    xs = torch.arange(PS, dtype=img.dtype, device=img.device)
    gy_g, gx_g = torch.meshgrid(xs, xs, indexing='ij')
    gw = torch.exp(-((gx_g-c)**2+(gy_g-c)**2) / (2.0*(PS/6.0)**2)).unsqueeze(0)

    A_cur = A.clone()
    for _ in range(n_iter):
        patches = _extract_patches(img, A_cur, img_idxs, PS, ext)
        gr = _spatial_grad(patches, 1.0)
        Ix, Iy = gr[:,0,0], gr[:,0,1]
        Ixx = (gw*Ix*Ix).sum((-2,-1))
        Ixy = (gw*Ix*Iy).sum((-2,-1))
        Iyy = (gw*Iy*Iy).sum((-2,-1))
        N = A_cur.shape[0]
        M = torch.stack([Ixx, Ixy, Ixy, Iyy], dim=1).reshape(N, 2, 2)
        eigvals, eigvecs = torch.linalg.eigh(M)
        eigvals = eigvals.clamp(min=1e-8)
        raw = eigvecs @ torch.diag_embed(eigvals.rsqrt()) @ eigvecs.transpose(-1,-2)
        det = (raw[:,0,0]*raw[:,1,1] - raw[:,0,1]*raw[:,1,0]).abs().clamp(min=1e-8)
        inv_sqrt = raw / det.sqrt().unsqueeze(-1).unsqueeze(-1)
        A_new = A_cur.clone()
        A_new[:,:2,:2] = A_cur[:,:2,:2] @ inv_sqrt
        sv     = torch.linalg.svdvals(A_new[:,:2,:2])
        stable = (sv[:,0] / sv[:,1].clamp(min=1e-8) < 6.0)
        stable = stable.unsqueeze(-1).unsqueeze(-1).expand(N, 2, 2)
        A_cur[:,:2,:2] = torch.where(stable, A_new[:,:2,:2], A_cur[:,:2,:2])
    return A_cur


# ── Orientation ───────────────────────────────────────────────────────────────

def _all_orientations(patches, n_bins=36, peak_ratio=0.8, max_peaks=2):
    B, C, PS, _ = patches.shape
    gr  = _spatial_grad(patches, 1.0)
    gx, gy = gr[:,0,0], gr[:,0,1]
    mag = (gx**2+gy**2).sqrt()
    ori = torch.atan2(gy, gx)
    c   = (PS-1)/2.0
    xs  = torch.arange(PS, dtype=patches.dtype, device=patches.device)
    gy2, gx2 = torch.meshgrid(xs, xs, indexing='ij')
    gw  = torch.exp(-((gx2-c)**2+(gy2-c)**2)/(2*(PS/6)**2))
    wmag = mag * gw.unsqueeze(0)
    ob   = (ori+math.pi)/(2*math.pi)*n_bins
    lo   = ob.floor().long() % n_bins
    hi   = (lo+1) % n_bins
    fhi  = ob-ob.floor(); flo = 1.0-fhi
    hist = torch.zeros(B, n_bins, dtype=patches.dtype, device=patches.device)
    hist.scatter_add_(1, lo.reshape(B,-1), (wmag*flo).reshape(B,-1))
    hist.scatter_add_(1, hi.reshape(B,-1), (wmag*fhi).reshape(B,-1))
    ks = 5; k = torch.arange(-(ks//2), ks//2+1, dtype=patches.dtype, device=patches.device)
    sk = torch.exp(-k**2/(2*1.5**2)); sk = sk/sk.sum()
    pad = ks//2
    hc  = torch.cat([hist[:,-pad:], hist, hist[:,:pad]], 1)
    hs  = F.conv1d(hc.unsqueeze(1), sk.view(1,1,-1)).squeeze(1)
    original_max  = hs.max(dim=1)[0]
    suppress_half = max(1, n_bins//12)
    oris  = torch.zeros(B, max_peaks, dtype=patches.dtype, device=patches.device)
    valid = torch.zeros(B, max_peaks, dtype=torch.bool, device=patches.device)
    hs_w  = hs.clone()
    for pk in range(max_peaks):
        peak_vals, peak_bins = hs_w.max(dim=1)
        is_valid = (peak_vals >= peak_ratio*original_max) if pk > 0 \
                   else torch.ones(B, dtype=torch.bool, device=patches.device)
        oris[:,pk]  = (peak_bins.float()+0.5)/n_bins*2*math.pi - math.pi
        valid[:,pk] = is_valid
        suppress = torch.zeros(B, n_bins, dtype=torch.bool, device=patches.device)
        for k_off in range(-suppress_half, suppress_half+1):
            suppress.scatter_(1, (peak_bins.unsqueeze(1)+k_off)%n_bins, True)
        hs_w = hs_w.masked_fill(suppress, 0.0)
    return oris, valid

def _apply_orientation(A, ori):
    a = ori[:,0]; ca, sa = torch.cos(a), torch.sin(a)
    N = A.shape[0]
    R = torch.stack([ca, sa, -sa, ca], dim=1).reshape(N, 2, 2)
    A_new = A.clone(); A_new[:,:2,:2] = A[:,:2,:2] @ R
    return A_new

def _expand_by_orientation(A, img_idxs, oris, valid):
    A_list, i_list = [], []
    for pk in range(oris.shape[1]):
        mask = valid[:,pk]
        if not mask.any(): continue
        A_list.append(_apply_orientation(A[mask], oris[mask, pk:pk+1]))
        i_list.append(img_idxs[mask])
    if not A_list:
        return A, img_idxs
    return torch.cat(A_list, 0), torch.cat(i_list, 0)


# ── Descriptor (RootSIFT) ─────────────────────────────────────────────────────

def _sift(patches, na=8, ns=4):
    B, _, PS, _ = patches.shape
    gr  = _spatial_grad(patches, 1.0)
    gx, gy = gr[:,0,0], gr[:,0,1]
    mag = (gx**2+gy**2).sqrt()
    ori = torch.atan2(gy, gx)
    c   = (PS-1)/2.0
    xs  = torch.arange(PS, dtype=patches.dtype, device=patches.device)
    gy2, gx2 = torch.meshgrid(xs, xs, indexing='ij')
    gw  = torch.exp(-((gx2-c)**2+(gy2-c)**2)/(2*(PS/2)**2))
    mw  = mag * gw.unsqueeze(0)
    bs  = PS / ns
    ob  = (ori+math.pi)/(2*math.pi)*na
    lo  = ob.floor().long() % na
    hi  = (lo+1) % na
    fhi = ob-ob.floor(); flo = 1.0-fhi
    desc = torch.zeros(B, ns, ns, na, dtype=patches.dtype, device=patches.device)
    for si in range(ns):
        for sj in range(ns):
            cy, cx = (si+0.5)*bs, (sj+0.5)*bs
            gb = torch.exp(-((gx2-cx)**2+(gy2-cy)**2)/(2*(bs/2)**2))
            w  = mw * gb.unsqueeze(0)
            ah = torch.zeros(B, na, dtype=patches.dtype, device=patches.device)
            ah.scatter_add_(1, lo.reshape(B,-1), (w*flo).reshape(B,-1))
            ah.scatter_add_(1, hi.reshape(B,-1), (w*fhi).reshape(B,-1))
            desc[:,si,sj,:] = ah
    desc = desc.reshape(B,-1).clamp(min=0)
    desc = F.normalize(desc, p=1, dim=1)
    desc = desc.clamp(max=0.2)
    desc = F.normalize(desc, p=1, dim=1)
    return desc.sqrt()


# ── Matching ──────────────────────────────────────────────────────────────────

def _match_smnn(d1, d2, th=0.85):
    """Symmetric nearest-neighbour matching with Lowe ratio test.
    Returns (idxs (M,2), scores (M,), dist_matrix (N1,N2))."""
    if d1.shape[0] == 0 or d2.shape[0] == 0:
        return (torch.zeros(0,2,dtype=torch.long,device=d1.device),
                torch.zeros(0,dtype=d1.dtype,device=d1.device),
                torch.zeros(d1.shape[0], d2.shape[0], dtype=d1.dtype, device=d1.device))
    dist = torch.cdist(d1, d2)
    if d2.shape[0] >= 2:
        nf, if_ = dist.topk(2, dim=1, largest=False)
        rf = nf[:,0]/(nf[:,1]+1e-8)
    else:
        _, if_0 = dist.min(1); if_ = if_0.unsqueeze(1)
        rf = torch.zeros(d1.shape[0], device=d1.device)
    if d1.shape[0] >= 2:
        nb, ib = dist.topk(2, dim=0, largest=False)
        rb = nb[0]/(nb[1]+1e-8); nn2 = ib[0]
    else:
        _, nn2 = dist.min(0)
        rb = torch.zeros(d2.shape[0], device=d1.device)
    nn1    = if_[:,0]
    mutual = nn2[nn1] == torch.arange(d1.shape[0], device=d1.device)
    good   = mutual & (rf < th) & (rb[nn1] < th)
    if not good.any():
        return (torch.zeros(0,2,dtype=torch.long,device=d1.device),
                torch.zeros(0,dtype=d1.dtype,device=d1.device),
                dist)
    i1 = torch.where(good)[0]; i2 = nn1[good]
    return torch.stack([i1,i2],1), torch.maximum(rf[good], rb[i2]), dist


# ── RANSAC + iterated LO ──────────────────────────────────────────────────────

def _hdist(H, pts):
    N = pts.shape[0]
    ones = torch.ones(N,1,dtype=pts.dtype,device=pts.device)
    p    = (H @ torch.cat([pts[:,:2],ones],1).T).T
    pe   = p[:,:2] / p[:,2:3].clamp(min=1e-8)
    return ((pe - pts[:,2:])**2).sum(1, keepdim=True)

def _build_C(pts):
    N = pts.shape[0]; dtype, dev = pts.dtype, pts.device
    x,y,xp,yp = pts[:,0],pts[:,1],pts[:,2],pts[:,3]
    z = torch.zeros(N,dtype=dtype,device=dev)
    o = -torch.ones(N,dtype=dtype,device=dev)
    C = torch.zeros(2*N, 9, dtype=dtype, device=dev)
    C[0::2] = torch.stack([-x,-y, o, z, z,z,xp*x,xp*y,xp],dim=1)
    C[1::2] = torch.stack([ z, z, z,-x,-y,o,yp*x,yp*y,yp],dim=1)
    return C

def _build_C_batch(pts4):
    """Build DLT constraint matrix for a batch of 4-point samples.
    pts4: (B,4,4)  → C: (B,8,9)
    """
    B = pts4.shape[0]; dtype, dev = pts4.dtype, pts4.device
    x,y,xp,yp = pts4[:,:,0],pts4[:,:,1],pts4[:,:,2],pts4[:,:,3]  # (B,4)
    z = torch.zeros(B,4,dtype=dtype,device=dev)
    o = -torch.ones(B,4,dtype=dtype,device=dev)
    # rows for x': [-x,-y,-1,0,0,0,xp*x,xp*y,xp]
    # rows for y': [0,0,0,-x,-y,-1,yp*x,yp*y,yp]
    rx = torch.stack([-x,-y,o, z, z,z,xp*x,xp*y,xp],dim=2)  # (B,4,9)
    ry = torch.stack([ z, z,z,-x,-y,o,yp*x,yp*y,yp],dim=2)  # (B,4,9)
    C  = torch.zeros(B,8,9,dtype=dtype,device=dev)
    C[:,0::2] = rx; C[:,1::2] = ry
    return C

def _fitH_lsq(pts):
    _, _, Vh = torch.linalg.svd(_build_C(pts))
    H = Vh[-1].reshape(3,3)
    return None if abs(H[2,2].item()) < 1e-8 else H/H[2,2]

def _lo_refine(H, pts, th2, n_iter=10):
    H_cur = H
    for _ in range(n_iter):
        inl = _hdist(H_cur, pts) < th2
        if inl.sum() < 4: break
        H_new = _fitH_lsq(pts[inl.squeeze(1)])
        if H_new is None: break
        H_cur = H_new
    return H_cur

def _nsamples(n_inl, n_tc, conf):
    r = max(n_inl/max(n_tc,1), 1e-10)
    if r >= 1.0: return 1
    return int(math.log(max(1-conf,1e-10)) / math.log(max(1-r**4,1e-10))) + 1

def _ransac(pts, th=4.0, conf=0.999, max_iter=2000, scores=None):
    """Batched RANSAC: sample CHUNK hypotheses at once, score all, keep best."""
    N = pts.shape[0]
    if N < 4:
        return torch.eye(3,dtype=pts.dtype), torch.zeros(N,1,dtype=torch.bool)

    CHUNK = 64   # hypotheses per batch — tune for CPU cache
    Hbest    = torch.eye(3, dtype=pts.dtype, device=pts.device)
    best_inl = torch.zeros(N, 1, dtype=torch.bool, device=pts.device)
    best_n   = 0
    th2      = th**2
    cur_max  = max_iter

    # PROSAC: prefer top-quality matches
    if scores is not None:
        top_idx = torch.argsort(scores)[:max(4, N//4)]
        pts_top = pts[top_idx]
    else:
        pts_top = pts

    iters_done = 0
    while iters_done < cur_max:
        B = min(CHUNK, cur_max - iters_done)
        iters_done += B

        # Sample B sets of 4 points
        use_top = (scores is not None) and (iters_done % 5 != 0)
        pool = pts_top if use_top else pts
        M    = pool.shape[0]
        # Draw B*4 random indices, reshape to (B,4)
        idx4 = torch.stack([torch.randperm(M, device=pts.device)[:4] for _ in range(B)])  # (B,4)
        pts4 = pool[idx4]   # (B,4,4)

        # Batch DLT
        C    = _build_C_batch(pts4)          # (B,8,9)
        try:
            _, _, Vh = torch.linalg.svd(C)  # Vh: (B,9,9)
        except Exception:
            continue
        Hs   = Vh[:,-1,:].reshape(B,3,3)    # (B,3,3) last right singular vector
        # Normalise by h33
        h33  = Hs[:,2,2:3].unsqueeze(2).clamp(min=1e-8)
        Hs   = Hs / h33                     # (B,3,3)

        # Score each hypothesis: transfer error for all N points
        ones = torch.ones(N,1,dtype=pts.dtype,device=pts.device)
        pts_h = torch.cat([pts[:,:2],ones],1).T  # (3,N)
        # Hs @ pts_h → (B,3,N)
        proj  = Hs @ pts_h.unsqueeze(0)          # (B,3,N)
        pz    = proj[:,2:3,:].clamp(min=1e-8)
        pe    = proj[:,:2,:] / pz                # (B,2,N)
        tgt   = pts[:,2:].T.unsqueeze(0)         # (1,2,N)
        err2  = ((pe - tgt)**2).sum(dim=1)       # (B,N)
        inl_b = err2 < th2                       # (B,N)
        counts = inl_b.sum(dim=1)                # (B,)

        best_b = int(counts.argmax())
        n_b    = int(counts[best_b])
        if n_b > best_n:
            H_cand = Hs[best_b]
            # LO refinement
            H_cand = _lo_refine(H_cand, pts, th2)
            inl_c  = _hdist(H_cand, pts) < th2
            n_c    = int(inl_c.sum())
            if n_c > best_n:
                best_n, Hbest, best_inl = n_c, H_cand, inl_c
                cur_max = min(max_iter, _nsamples(best_n, N, conf))

    return Hbest, best_inl


# ── Guided second-pass matching ───────────────────────────────────────────────

def _guided_match(A1, A2, dist_matrix, H, th_px, desc_th=0.60):
    """Reuses pre-computed dist_matrix; no second cdist call."""
    centers1 = A1[:,:2,2]; N1 = centers1.shape[0]
    dtype, device = centers1.dtype, centers1.device
    ones  = torch.ones(N1, 1, dtype=dtype, device=device)
    proj  = (H.to(dtype) @ torch.cat([centers1,ones],1).T).T
    c1in2 = proj[:,:2] / proj[:,2:3].clamp(min=1e-8)
    centers2 = A2[:,:2,2]
    geo      = torch.cdist(c1in2, centers2)
    ddist_m  = dist_matrix.masked_fill(geo >= th_px, float('inf'))
    best_d, best_j = ddist_m.min(dim=1)
    valid = (best_d < desc_th) & (geo.min(dim=1)[0] < th_px)
    if not valid.any(): return None
    i1s = torch.where(valid)[0]; i2s = best_j[valid]
    return torch.cat([centers1[i1s], centers2[i2s]], dim=1)


# ── Dense grid fallback ───────────────────────────────────────────────────────

def _dense_grid_pts(img, stride=32, patch_scale=6.0, PS=32):
    """Sample keypoints on a regular grid and return affine matrices + indices.
    Used as fallback when detector-based matching finds too few inliers.
    stride: grid spacing in pixels.
    """
    b, c, h, w = img.shape
    sigma = stride / patch_scale
    ys = torch.arange(stride, h - stride, stride, dtype=img.dtype, device=img.device)
    xs = torch.arange(stride, w - stride, stride, dtype=img.dtype, device=img.device)
    gy, gx = torch.meshgrid(ys, xs, indexing='ij')
    N = gy.numel()
    A = torch.eye(3, dtype=img.dtype, device=img.device).unsqueeze(0).repeat(N, 1, 1)
    A[:, 0, 0] = sigma; A[:, 1, 1] = sigma
    A[:, 0, 2] = gx.reshape(-1)
    A[:, 1, 2] = gy.reshape(-1)
    idx = torch.zeros(N, dtype=torch.long, device=img.device)
    return A, idx


def _dense_match(img1, img2, th_px):
    """Grid-based dense matching fallback. Returns pts (M,4) or None."""
    A1, i1 = _dense_grid_pts(img1)
    A2, i2 = _dense_grid_pts(img2)
    if A1.shape[0] < 4 or A2.shape[0] < 4:
        return None, None

    # Orientation
    oris1, valid1 = _all_orientations(_extract_patches(img1, A1, i1, 19, 5.0))
    oris2, valid2 = _all_orientations(_extract_patches(img2, A2, i2, 19, 5.0))
    A1e, i1e = _expand_by_orientation(A1, i1, oris1, valid1)
    A2e, i2e = _expand_by_orientation(A2, i2, oris2, valid2)

    d1 = _cnn_describe(_extract_patches(img1, A1e, i1e, 32, 10.0))
    d2 = _cnn_describe(_extract_patches(img2, A2e, i2e, 32, 10.0))

    idxs, scores, _ = _match_smnn(d1, d2, th=0.85)
    if idxs.shape[0] < 4:
        return None, None

    pts = torch.cat([A1e[idxs[:,0],:2,2], A2e[idxs[:,1],:2,2]], dim=1)
    return pts, scores


# ── Photometric LK refinement (Inverse Compositional) ────────────────────────
# NOTE: removed — IC-LK breaks for wide-baseline stereo because occlusions and
# illumination differences violate the brightness-constancy assumption, causing
# convergence to wrong local minima. Score dropped 0.62 → 0.43 when enabled.

def _lk_refine(img1, img2, H_init, **kwargs):
    return H_init  # disabled — see comment above


# ── Main entry point ──────────────────────────────────────────────────────────

def matchImages(timg1: torch.Tensor, timg2: torch.Tensor) -> torch.Tensor:
    """Return 3×3 homography mapping timg1 coordinates into timg2.
    Input tensors: (1,1,H,W) float32 in [0,1].
    """
    with torch.no_grad():
        h1, w1 = timg1.shape[-2:]
        h2, w2 = timg2.shape[-2:]

        MAX_EDGE = 1200.0
        scale1 = 1.0; scale2 = 1.0
        if max(h1, w1) > MAX_EDGE:
            scale1 = MAX_EDGE / max(h1, w1)
            timg1 = F.interpolate(timg1, scale_factor=scale1, mode='area')
        if max(h2, w2) > MAX_EDGE:
            scale2 = MAX_EDGE / max(h2, w2)
            timg2 = F.interpolate(timg2, scale_factor=scale2, mode='area')

        h1_s, w1_s = timg1.shape[-2:]
        h2_s, w2_s = timg2.shape[-2:]
        diag  = math.sqrt(max(h1_s, h2_s)**2 + max(w1_s, w2_s)**2)
        th_px = max(2.0, 0.005 * diag)   # 0.5% of diagonal

        # ── Detect: Harris + Hessian on one shared scale-space ───────────────
        kp1 = _detect_combined(timg1, n_levels=12, sigma_step=1.3,
                                max_kp_harris=1200, max_kp_hessian=600)
        kp2 = _detect_combined(timg2, n_levels=12, sigma_step=1.3,
                                max_kp_harris=1200, max_kp_hessian=600)
        if kp1.shape[0] < 4 or kp2.shape[0] < 4:
            return torch.eye(3)

        # ── Affine adaptation ────────────────────────────────────────────────
        A1, i1 = _affine_from_loc(kp1)
        A2, i2 = _affine_from_loc(kp2)
        A1 = _affine_adapt(timg1, A1, i1, n_iter=5)
        A2 = _affine_adapt(timg2, A2, i2, n_iter=5)

        # ── Multi-orientation (up to 2 per keypoint) ─────────────────────────
        oris1, valid1 = _all_orientations(_extract_patches(timg1, A1, i1, 19, 5.0))
        oris2, valid2 = _all_orientations(_extract_patches(timg2, A2, i2, 19, 5.0))
        A1e, i1e = _expand_by_orientation(A1, i1, oris1, valid1)
        A2e, i2e = _expand_by_orientation(A2, i2, oris2, valid2)

        # ── Descriptor (CNN if weights.pth present, else RootSIFT) ───────────
        d1 = _cnn_describe(_extract_patches(timg1, A1e, i1e, 32, 10.0))
        d2 = _cnn_describe(_extract_patches(timg2, A2e, i2e, 32, 10.0))

        # ── SMNN matching (returns dist_matrix for guided-match reuse) ────────
        idxs, scores, dist_mat = _match_smnn(d1, d2, th=0.90)
        if idxs.shape[0] < 4:
            return torch.eye(3)
        pts = torch.cat([A1e[idxs[:,0],:2,2], A2e[idxs[:,1],:2,2]], dim=1)

        # ── RANSAC + iterated LO (PROSAC-biased sampling) ────────────────────
        H, inl = _ransac(pts, th=th_px, conf=0.9999, max_iter=8000, scores=scores)

        # ── Guided second-pass matching (geometric + descriptor filter) ───────
        if int(inl.sum()) >= 6:
            pts_g = _guided_match(A1e, A2e, dist_mat, H,
                                   th_px=th_px*4, desc_th=0.75)
            if pts_g is not None:
                pts_inl = pts[inl.squeeze(1)]
                pts_all = torch.cat([pts_inl, pts_g], 0)
                if pts_all.shape[0] >= 4:
                    H, inl = _ransac(pts_all, th=th_px, conf=0.9999, max_iter=5000)

        # ── Dense grid fallback (only when detector matching completely fails) ──
        if int(inl.sum()) < 4:
            pts_d, scores_d = _dense_match(timg1, timg2, th_px)
            if pts_d is not None:
                H_d, inl_d = _ransac(pts_d, th=th_px, conf=0.9999,
                                     max_iter=8000, scores=scores_d)
                if int(inl_d.sum()) > int(inl.sum()):
                    H, inl = H_d, inl_d

        # ── Undo image rescaling ─────────────────────────────────────────────
        if scale1 != 1.0 or scale2 != 1.0:
            S1    = torch.tensor([[scale1,0,0],[0,scale1,0],[0,0,1]],
                                  dtype=torch.float32)
            S2inv = torch.tensor([[1/scale2,0,0],[0,1/scale2,0],[0,0,1]],
                                  dtype=torch.float32)
            H = S2inv @ H @ S1
            H = H / H[2,2]

        return H
