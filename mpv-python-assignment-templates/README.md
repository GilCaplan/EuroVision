# EuroVision — Computer Vision Methods (MPV)

Coursework for **BE4M33MPV — Computer Vision Methods** (CTU FEE), taken as part of the
EuroTeQ course exchange. The course builds modern computer vision from the ground up:
local features and correspondences, geometric verification (RANSAC, homographies),
image indexing and retrieval / Structure-from-Motion, deep CNNs for classification and
image colorization, and classical/correlation-based **object tracking**.

Author: **Gil Caplan**. Final course grade: **B** (assessor: Prof. J. Matas), 6 ECTS.
See `assignment_8_9_tracking_template/Study_Results_Caplan_Gil.pdf` for the transcript.

> A live, in-browser port of the tracking assignment (draw a box, watch a self-implemented
> KCF correlation-filter tracker follow the object across real frames) is published as part
> of my portfolio. It re-implements the same algorithm found in `kcf.py` in vanilla JS.

---

## Stack

`PyTorch 2.8` · `torchvision 0.23` · `kornia 0.8` · `OpenCV` · `NumPy` / `SciPy` ·
`matplotlib` · `TensorBoard`. Python 3.13.

```bash
pip install -r requirements.txt
```

---

## Assignments

### `assignment_0_3_correspondences_template/` — Local features & correspondences
Image filtering, the **Harris** corner detector, scale-space blob detection, local
descriptors, nearest-neighbour matching, and geometric verification with **RANSAC**
(homography estimation, `ransac.py`). Wide-baseline stereo demo. Notebooks include the
worked results inline.

### `assignment_4_5_indexing_template/` — Image indexing
Bag-of-words / inverted-file style indexing of local descriptors for large-scale search
(`indexing` utilities).

### `assignment_7_8_retrieval_template/` — Retrieval & Structure-from-Motion
Descriptor-based image **retrieval** (`retrieval.py`) feeding a Structure-from-Motion
pipeline. (The SfM scratch work lives in the untracked `sfm_lab/`; the dataset is not
committed.)

### `assignment_6_7_cnn_template/` — CNN training + colorization
- **`cnn_training.py`** — an **SE-ResNet**-style classifier (`SimpleCNN`): a wide 64-ch
  stem, four stages of residual blocks with **Squeeze-and-Excitation** channel attention
  (channels 64→128→256→512), BatchNorm, Dropout, Kaiming init. Trained on the
  **Imagenette-160** subset of ImageNet (10 classes: tench, English springer, cassette
  player, chainsaw, church, French horn, garbage truck, gas pump, golf ball, parachute).
  Includes an LR-range-finder (`lr_find`), gradient clipping, and a OneCycle schedule with
  TensorBoard logging.
- **`colorization.py`** — image **colorization** with a U-Net decoder built on a frozen
  pretrained **VGG13-BN** encoder (`UnetFromPretrained`), trained with a perceptual
  **content loss** (AlexNet features). Antialiased rescaling via kornia.

**Results** (`results.html`, exported training notebook). Best classification run
(AdamW + OneCycle, 20 epochs on Apple-Silicon MPS):

| Run | Epochs | Best val accuracy |
|-----|-------:|------------------:|
| AdamW, no scheduler | 10 | 67.5% |
| AdamW + OneCycle    | 20 | **79.5%** |

Validation accuracy climbed steadily: ep0 29% → ep5 50% → ep10 70% → ep15 78% → ep19 79.5%.
The dataset (`imagenette2-160/`) and TensorBoard `runs/` are intentionally **not** committed
(see `.gitignore`); they are regenerable / downloadable.

### `assignment_8_9_tracking_template/` — Object tracking (KCF & KLT)
Two trackers implemented and studied on a 284-frame "leaflet" sequence (`data/`, not
committed):

- **`klt.py` — Lucas–Kanade / KLT** sparse point tracker. Harris keypoints on the first
  frame are tracked frame-to-frame by iteratively solving the 2×2 structure-tensor system
  (`klt_compute_updates`, Cramer's rule), with sub-pixel patch extraction via kornia affine
  warps. Tracked correspondences between the first and last frames feed **RANSAC homography**
  estimation to localize the planar object (`compute_and_show_homography`). Params in
  `klt_params.py` (window 10, 20 iters, σ_d = 1.3).
- **`kcf.py` — Kernelized Correlation Filter** tracker. Trains a discriminative filter in
  the Fourier domain on a single bounding box: a Gaussian target response, an RBF (or linear)
  **kernel correlation**, a cosine window to suppress FFT boundary effects, and on-line
  template adaptation (`gamma = 0.075`). Detection finds the response peak each frame and
  shifts the box. Params in `kcf_params.py`.

`Study_Results_Caplan_Gil.pdf` / `result.pdf` document the tracking study and outcomes.
`tracked_points.pt` holds the KLT first/last-frame correspondences used for the homography.

### `assignment_11_dml_template/`, `assignment_12_ssl_template/`
Deep **metric learning** (`dml.py`) and **self-supervised learning** (`ssl.py`) mini-assignments.

### `wbs_tournament_template/`
Wide-baseline-stereo descriptor **tournament** pipeline — training and evaluating a custom
local descriptor (`train_descriptor.py`, `wbs.py`, `plot_training.py`).

---

## Notes
- Large data is excluded from version control: Imagenette dataset, tracking image sequences,
  TensorBoard logs, notebook image-export folders, virtualenvs, and zips. See `.gitignore`.
- This started from the official MPV assignment **templates**; the implementations in the
  `YOUR_IMPLEMENTATION` blocks and the study results are my own work.
