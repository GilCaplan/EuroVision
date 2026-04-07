# WBS Tournament — Attempts Log

---

## Score 0.62 — baseline (`wbs_0.62.py.zip`)

**Pipeline:**
- Harris scale-space detector (12 levels, σ-step 1.3, max 2000 kp)
- Affine adaptation (3 iter, Harris-Affine second-moment matrix)
- Multi-orientation (up to 2 peaks per keypoint)
- RootSIFT descriptor (4×4×8 = 128-d)
- SMNN matching (mutual nearest-neighbour + Lowe ratio test, th=0.85)
- LO-RANSAC + guided second-pass matching

---

## Score 0.43 — failed attempt (LK photometric refinement)

Added inverse-compositional Lucas-Kanade refinement after RANSAC to minimise
dense photometric error `||I2(H(x)) − I1(x)||²`.

**Why it failed:** IC-LK requires brightness constancy between image pairs.
Wide-baseline stereo violates this — occlusions, view-dependent appearance,
and illumination changes cause it to converge to wrong local minima.
Score dropped from 0.62 → 0.43.

---

## Current system (`wbs.py`) — CNN descriptor + tuned pipeline

### Full pipeline

```
Input: (1,1,H,W) float32 tensors in [0,1]
  │
  ├─ Rescale to max 1200px edge (preserves aspect ratio)
  │
  ├─ DETECTION: Combined Harris + Hessian scale-space
  │     • 10 scale levels, σ-step 1.4 (σ up to ~21px)
  │     • Harris: top 800 keypoints
  │     • Hessian (DoH): top 400 keypoints
  │     • 3D NMS across (scale, y, x)
  │
  ├─ AFFINE ADAPTATION (Harris-Affine)
  │     • 3 iterations of second-moment matrix update
  │     • Stability guard: reject if condition number > 6
  │
  ├─ ORIENTATION
  │     • Gradient histogram (36 bins, smoothed)
  │     • Up to 2 dominant orientations per keypoint
  │     • Expands keypoint set by orientation count
  │
  ├─ DESCRIPTION: CNN (PatchDesc) or RootSIFT fallback
  │     • Extracts 32×32 affine-normalised, oriented patches
  │     • If weights.pth present → CNN descriptor (128-d L2-normed)
  │     • Otherwise → RootSIFT (128-d, L1-norm → clip → sqrt)
  │
  ├─ MATCHING: Symmetric mutual nearest-neighbour (SMNN)
  │     • Lowe ratio test (th=0.85) both directions
  │     • Returns distance matrix for reuse in guided matching
  │
  ├─ RANSAC: LO-RANSAC + PROSAC-biased sampling
  │     • 4-point DLT minimal solver
  │     • Iterative LO refinement (LSQ refit on inliers, 20 iter)
  │     • PROSAC: samples top-25% matches preferentially (4/5 iters)
  │     • Adaptive iteration count (RANSAC formula, conf=0.999)
  │     • Max 7000 iterations
  │
  ├─ GUIDED SECOND-PASS MATCHING
  │     • Project kp1 via estimated H → expected positions in img2
  │     • Accept matches within 4×th_px geometric + desc_th=0.65
  │     • Reuses pre-computed distance matrix (no extra cdist)
  │     • Second RANSAC on combined inliers + guided matches (4000 iter)
  │
  └─ Undo image rescaling (scale H back to original coords)
```

### CNN Descriptor — PatchDesc

**Architecture** (HardNet-style, 1.33M parameters):
```
Conv(1→32, 3×3) BN ReLU
Conv(32→32, 3×3) BN ReLU
Conv(32→64, 3×3, stride=2) BN ReLU     # 16×16
Conv(64→64, 3×3) BN ReLU
Conv(64→128, 3×3, stride=2) BN ReLU    # 8×8
Conv(128→128, 3×3) BN ReLU
Dropout(0.3)
Conv(128→128, 8×8)                      # 1×1
L2-normalise → (N, 128)
```

**Training** (`train_descriptor.py`):
- **Data:** 1506 images from Oxford5k + retrieval dataset
- **Pairs:** random perspective homographies (difficulty 0.06–0.28), 80 pairs/image/epoch
- **Augmentation:** independent brightness scale + additive noise per patch
- **Loss:** HardNet hard-negative mining triplet loss (within-batch)
  - `loss = mean(relu(margin + d_pos − d_neg_anchor) + relu(margin + d_pos − d_neg_positive)) / 2`
- **Optimiser:** Adam lr=1e-3, cosine annealing to 1e-5, weight_decay=1e-5
- **Checkpointing:** best model → `weights.pth`, periodic → `weights_ckpt.pth` every 5 epochs
- **Early stop:** patience=12 epochs, min improvement=1e-4

**Training progress (in progress):**
| Epoch | Loss | Time |
|-------|------|------|
| 1 | 0.6071 | 2m |
| 5 | 0.5179 | 12m |
| 9 | 0.5062 | 22m |
| 13 | 0.4971 | 53m ← best |
| 15 | 0.4999 | 60m |

---

## What was NOT tried (future ideas)

- DoG (Difference-of-Gaussians) detector
- DEGENSAC for planar/degenerate scenes
- MAGSAC soft inlier weighting
- Grid-based NMS for more uniform keypoint distribution
- Larger CNN / deeper descriptor
- Training on HPatches dataset (designed specifically for this task)
