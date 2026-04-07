# WBS Tournament Strategy

## Current Score: 0.62
## Target: 0.8+

---

## Pipeline Overview (current)

```
Harris + Hessian detection (scale-space)
  → Affine adaptation (Harris-Affine, 3 iters)
  → Multi-orientation extraction (up to 2 per kp)
  → RootSIFT descriptor (4x4x8 = 128-d)
  → SMNN matching (mutual nearest-neighbour + Lowe ratio test 0.85)
  → RANSAC + iterative LO-RANSAC (PROSAC-biased sampling, 7000 iters)
  → Guided second-pass matching (geometric + descriptor filter)
  → Second RANSAC (3500 iters)
```

---

## Key Changes (v4 — targeting 0.8+)

### 1. Inverse-Compositional Lucas-Kanade Photometric Refinement (BIG WIN)

**Why this helps:** After RANSAC gives a rough H (accurate to maybe 2-5px), we can
refine it dramatically by minimizing dense photometric error:

    H* = argmin Σ_x || I2(H(x)) - I1(x) ||²

This is the inverse-compositional LK algorithm (Baker & Matthews, 2004):

1. Precompute steepest-descent images (constant across iterations):
   SD(x) = ∇I1(x) · J_id(x)       where J_id = Jacobian of identity warp
2. Precompute Hessian: H = Σ SD^T SD  (8×8, computed ONCE)
3. Each iteration (Gauss-Newton):
   a. Warp I2 using current H → compute residual r(x) = I2(H(x)) - I1(x)
   b. Solve: Δp = -(Σ SD^T SD_w)^{-1} (Σ SD^T r_w)  [Huber-reweighted]
   c. Compose: H ← H ∘ ΔH^{-1}

Uses 4-level image pyramid for convergence basin. Expected gain: **~10-20% mAA**.

### 2. More Scale Levels (n_levels: 8→12, sigma_step: 1.4→1.3)

Wider scale range (σ up to 18px instead of 10px). Detects features at larger scales
that appear when viewpoint changes are large. Matches 0.62 baseline's scale range but
with combined Harris+Hessian detector.

### 3. More Keypoints (Harris: 800→1500, Hessian: 400→600)

More candidates = more matches = higher inlier count = better RANSAC convergence.
Time budget (750s / 40 pairs = 18s/pair) allows this.

### 4. More Affine Adaptation Iterations (3→5)

Better convergence of the affine shape matrix for large viewpoint changes.

### 5. More RANSAC Iterations (7000→10000)

PROSAC sampling already biases toward high-quality matches, so extra iterations
only kick in when inlier ratio is low (bad pairs). Minimal time cost on easy pairs.

---

## What Was NOT Changed (and why)

- **Descriptor**: RootSIFT (128-d) is already very good for affine-covariant regions.
  The affine adaptation makes descriptors much more robust than plain SIFT.

- **Matching strategy**: SMNN + ratio test 0.85 is well-calibrated. Guided second pass
  already handles the "expand with geometry" case.

- **RANSAC algorithm**: LO-RANSAC + PROSAC is close to state-of-the-art for pure
  feature matching. The main gap is refinement quality, not RANSAC.

---

## Jacobian Derivation for IC-LK (for reference)

For homography H parameterized as 8-vector p = [h1..h8] (h33=1):

    W_x(x,y) = (h1*x + h2*y + h3) / (h7*x + h8*y + 1)
    W_y(x,y) = (h4*x + h5*y + h6) / (h7*x + h8*y + 1)

At identity warp (p=0, W=I):
    J_x = [x, y, 1, 0, 0, 0, -x², -xy]
    J_y = [0, 0, 0, x, y, 1, -xy, -y²]

Steepest descent: SD(x) = [∂I1/∂x, ∂I1/∂y] · [J_x; J_y]   shape (N, 8)

---

## Expected Performance

| Version | Approach                       | Est. mAA |
|---------|-------------------------------|----------|
| 0.62    | Harris + SIFT (basic)         | 0.62     |
| current | Harris+Hessian, guided match  | ~0.68?   |
| v4      | + LK refinement, more kps    | 0.80+    |
