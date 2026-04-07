"""
Local evaluation of matchImages using synthetic homography pairs.
Generates pairs at increasing viewpoint difficulty from a real image,
then computes mAA with the same thresholds as the tournament.
"""
import sys, time, math, random
import numpy as np
import cv2
import torch

sys.path.insert(0, '.')
from wbs import matchImages, get_MAE_imgcorners

IMG_PATH = '../assignment_7_8_retrieval_template/data/imgs/pokemons_view00.jpg'
THRESHOLDS = [1.0, 2.0, 5.0, 10.0, 15.0, 20.0]   # same as tournament (% of diagonal)
N_PAIRS = 5
SEED = 42


def load_gray(path):
    img = cv2.imread(path, 0)
    if img is None:
        raise FileNotFoundError(path)
    return img


def make_homo_pair(img, rng, difficulty=0.3):
    """
    Apply a random perspective homography to `img`.
    difficulty controls max corner displacement (fraction of image size).
    Returns (img_tensor, warped_tensor, H_gt).
    """
    h, w = img.shape
    # Random perspective: perturb each corner by up to difficulty*(w or h)
    src = np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    dx = rng.uniform(-difficulty*w, difficulty*w, (4,))
    dy = rng.uniform(-difficulty*h, difficulty*h, (4,))
    dst = src + np.stack([dx, dy], 1).astype(np.float32)

    H_gt = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(img, H_gt, (w, h),
                                  flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)

    def to_tensor(x):
        return torch.from_numpy(x).float().unsqueeze(0).unsqueeze(0) / 255.0

    return to_tensor(img), to_tensor(warped), H_gt


def compute_mAA(pairs_results, thresholds, diag):
    """pairs_results: list of MAE values in pixels."""
    accs = []
    for th_pct in thresholds:
        th_px = th_pct / 100.0 * diag
        acc = np.mean([mae < th_px for mae in pairs_results])
        accs.append(acc)
    return float(np.mean(accs))


def main():
    rng = np.random.RandomState(SEED)
    random.seed(SEED)

    img = load_gray(IMG_PATH)
    h, w = img.shape
    diag = math.sqrt(h**2 + w**2)
    print(f'Image: {w}×{h}  diagonal={diag:.1f}px')

    # Mix of difficulties: 20% easy, 40% medium, 40% hard
    difficulties = (
        [0.10] * (N_PAIRS // 5) +
        [0.20] * (2*N_PAIRS // 5) +
        [0.35] * (N_PAIRS - N_PAIRS//5 - 2*N_PAIRS//5)
    )
    random.shuffle(difficulties)

    maes = []
    t0 = time.time()
    for i, diff in enumerate(difficulties):
        t1_img, t2_img, H_gt = make_homo_pair(img, rng, diff)

        t_start = time.time()
        H_est = matchImages(t1_img, t2_img).numpy()
        elapsed = time.time() - t_start

        mae = get_MAE_imgcorners(h, w, H_gt, H_est)
        maes.append(mae)

        status = '✓' if mae < diag * 0.05 else '✗'   # rough pass/fail at 5% diag
        print(f'  [{i+1:02d}] diff={diff:.2f}  MAE={mae:7.2f}px  ({elapsed:.2f}s) {status}')

    total = time.time() - t0
    maa = compute_mAA(maes, THRESHOLDS, diag)

    print()
    print(f'mAA  = {maa:.5f}')
    print(f'Mean MAE = {np.mean(maes):.2f}px  |  Median = {np.median(maes):.2f}px')
    print(f'Total time: {total:.1f}s  ({total/N_PAIRS:.2f}s/pair)')
    print()
    # Per-threshold breakdown
    print('Per-threshold accuracy:')
    for th, acc in zip(THRESHOLDS, [
            np.mean([m < th/100*diag for m in maes]) for th in THRESHOLDS]):
        print(f'  th={th:5.1f}%  ({th/100*diag:.1f}px)  acc={acc:.3f}')


if __name__ == '__main__':
    main()
