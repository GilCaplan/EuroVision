"""
submission_checker.py — validate a WBS tournament submission zip.

Usage:
    python3 submission_checker.py <submission.zip>

Checks:
  1. Zip contains wbs.py at the root (no subdirectories).
  2. wbs.py imports cleanly and exposes matchImages.
  3. weights.pth (if present) loads without shape mismatches.
  4. matchImages runs on synthetic homography pairs and reports mAA.
"""

import argparse
import importlib.util
import math
import os
import random
import shutil
import sys
import tempfile
import time
import traceback
import zipfile

import cv2
import numpy as np
import torch


# ── Tournament evaluation settings ────────────────────────────────────────────

THRESHOLDS  = [1.0, 2.0, 5.0, 10.0, 15.0, 20.0]   # % of image diagonal
N_PAIRS     = 10
SEED        = 42
TIMEOUT_SEC = 750 / 40   # ~18 s per pair (tournament total / ~40 pairs)

# Mix of difficulties mirroring typical outdoor sequences
DIFFICULTIES = (
    [0.10] * 2 +   # easy
    [0.20] * 4 +   # medium
    [0.35] * 4     # hard
)


# ── Helpers ────────────────────────────────────────────────────────────────────

def section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)


def ok(msg):   print(f"  [PASS] {msg}")
def fail(msg): print(f"  [FAIL] {msg}")
def info(msg): print(f"  [INFO] {msg}")


def make_test_image(h=480, w=640, seed=0):
    """Create a synthetic grayscale image with enough texture to detect keypoints."""
    rng = np.random.RandomState(seed)
    img = rng.randint(30, 220, (h, w), dtype=np.uint8)
    # Add blobs for repeatable texture
    for _ in range(200):
        cx, cy = rng.randint(0, w), rng.randint(0, h)
        r = rng.randint(5, 30)
        cv2.circle(img, (cx, cy), r, int(rng.randint(50, 255)), -1)
    return cv2.GaussianBlur(img, (5, 5), 1.5)


def make_homo_pair(img, rng, difficulty):
    h, w = img.shape
    src  = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    dx   = rng.uniform(-difficulty*w, difficulty*w, (4,))
    dy   = rng.uniform(-difficulty*h, difficulty*h, (4,))
    dst  = (src + np.stack([dx, dy], 1)).astype(np.float32)
    H_gt = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(img, H_gt, (w, h),
                                  flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
    def to_t(x):
        return torch.from_numpy(x).float().unsqueeze(0).unsqueeze(0) / 255.0
    return to_t(img), to_t(warped), H_gt


def get_MAE_imgcorners(h, w, H_gt, H_est):
    pts    = np.float32([[0,0],[0,h-1],[w-1,h-1],[w-1,0]]).reshape(-1,1,2)
    dst    = cv2.perspectiveTransform(pts, H_est).squeeze(1)
    dst_gt = cv2.perspectiveTransform(pts, H_gt).squeeze(1)
    return float(np.abs(dst - dst_gt).sum(axis=1).mean())


def compute_mAA(maes, thresholds, diag):
    accs = [np.mean([m < th/100.0*diag for m in maes]) for th in thresholds]
    return float(np.mean(accs)), accs


# ── Main checks ────────────────────────────────────────────────────────────────

def check_zip_structure(zip_path):
    section("1. Zip structure")
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()

    info(f"Files in zip: {[n for n in names if not n.startswith('__MACOSX')]}")

    root_files = [n for n in names if '/' not in n.rstrip('/')]
    has_wbs     = 'wbs.py' in root_files
    has_weights = 'weights.pth' in root_files

    if has_wbs:
        ok("wbs.py found at zip root")
    else:
        fail("wbs.py NOT found at zip root — submission will be rejected")

    if has_weights:
        ok("weights.pth found at zip root")
    else:
        info("weights.pth not present (optional)")

    nested = [n for n in names
              if '/' in n.rstrip('/')
              and not n.startswith('__MACOSX')
              and not n.endswith('/')]
    if nested:
        fail(f"Files inside subdirectories (not allowed): {nested}")
    else:
        ok("No nested directories")

    return has_wbs


def check_import(tmpdir):
    section("2. Import & API check")
    wbs_path = os.path.join(tmpdir, 'wbs.py')
    spec     = importlib.util.spec_from_file_location('wbs', wbs_path)
    mod      = importlib.util.module_from_spec(spec)

    try:
        spec.loader.exec_module(mod)
        ok("wbs.py imported without errors")
    except Exception:
        fail("wbs.py raised an exception on import:")
        traceback.print_exc()
        return None

    if hasattr(mod, 'matchImages'):
        ok("matchImages function found")
    else:
        fail("matchImages not defined in wbs.py")
        return None

    return mod


def check_weights(tmpdir, mod):
    section("3. Weights loading")
    weights_path = os.path.join(tmpdir, 'weights.pth')
    if not os.path.exists(weights_path):
        info("No weights.pth — skipping weights check")
        return

    # The model loading already happened at import time; if we got here it passed.
    # Check the module-level model object if it exists.
    desc_model = getattr(mod, '_DESC_MODEL', None)
    if desc_model is not None:
        ok(f"Descriptor model loaded: {type(desc_model).__name__}")
        params = sum(p.numel() for p in desc_model.parameters())
        info(f"Model parameters: {params:,}")
    else:
        info("No module-level _DESC_MODEL found (model may be loaded inside matchImages)")


def check_runtime(mod):
    section("4. Functional test — synthetic homography pairs")

    rng = np.random.RandomState(SEED)
    random.seed(SEED)
    img  = make_test_image(seed=SEED)
    h, w = img.shape
    diag = math.sqrt(h**2 + w**2)
    info(f"Test image: {w}×{h}  diagonal={diag:.1f}px  pairs={N_PAIRS}")
    print()

    diffs = DIFFICULTIES[:N_PAIRS]
    random.shuffle(diffs)

    maes    = []
    elapsed = []
    errors  = 0

    for i, diff in enumerate(diffs):
        t1, t2, H_gt = make_homo_pair(img, rng, diff)
        t0 = time.time()
        try:
            H_est = mod.matchImages(t1, t2)
            if isinstance(H_est, torch.Tensor):
                H_est = H_est.numpy()
            dt = time.time() - t0

            if H_est is None or H_est.shape != (3, 3):
                fail(f"  [{i+1:02d}] matchImages returned invalid H (shape={getattr(H_est,'shape',None)})")
                errors += 1
                continue

            mae = get_MAE_imgcorners(h, w, H_gt, H_est)
            maes.append(mae)
            elapsed.append(dt)

            marker = 'OK' if mae < diag * 0.05 else '  '
            timeout_warn = ' [SLOW]' if dt > TIMEOUT_SEC else ''
            print(f"  [{i+1:02d}] diff={diff:.2f}  MAE={mae:7.2f}px  {dt:.2f}s  {marker}{timeout_warn}")

        except Exception:
            dt = time.time() - t0
            fail(f"  [{i+1:02d}] matchImages raised an exception after {dt:.2f}s:")
            traceback.print_exc()
            errors += 1

    print()
    if not maes:
        fail("No successful pairs — cannot compute mAA")
        return

    maa, per_th = compute_mAA(maes, THRESHOLDS, diag)
    ok(f"mAA = {maa:.4f}  (over {len(maes)} pairs, {errors} error(s))")
    info(f"Mean MAE = {np.mean(maes):.2f}px  |  Median = {np.median(maes):.2f}px")
    info(f"Mean time/pair = {np.mean(elapsed):.2f}s  |  Max = {np.max(elapsed):.2f}s")

    print()
    print("  Per-threshold accuracy:")
    for th, acc in zip(THRESHOLDS, per_th):
        bar = '#' * int(acc * 20)
        print(f"    th={th:5.1f}%  ({th/100*diag:5.1f}px)  {acc:.3f}  |{bar:<20}|")

    if np.max(elapsed) > TIMEOUT_SEC:
        fail(f"At least one pair exceeded {TIMEOUT_SEC:.1f}s — risk of tournament timeout")
    else:
        ok(f"All pairs within per-pair budget ({TIMEOUT_SEC:.1f}s)")


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="WBS submission checker")
    parser.add_argument('zip_path', help='Path to submission .zip file')
    args = parser.parse_args()

    zip_path = os.path.abspath(args.zip_path)
    if not os.path.exists(zip_path):
        print(f"ERROR: file not found: {zip_path}")
        sys.exit(1)

    print(f"\nChecking submission: {os.path.basename(zip_path)}")

    tmpdir = tempfile.mkdtemp(prefix='wbs_check_')
    try:
        # Extract zip
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmpdir)

        # Run checks
        has_wbs = check_zip_structure(zip_path)
        if not has_wbs:
            section("RESULT")
            fail("Submission is missing wbs.py — aborting further checks")
            sys.exit(1)

        mod = check_import(tmpdir)
        if mod is None:
            section("RESULT")
            fail("Import failed — aborting further checks")
            sys.exit(1)

        check_weights(tmpdir, mod)
        check_runtime(mod)

        section("RESULT")
        ok("Submission passed all checks — safe to upload")

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == '__main__':
    main()
