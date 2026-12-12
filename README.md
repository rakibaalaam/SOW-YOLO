# SOW-YOLO: Scale-Optimal Image Warping for Real-Time Detection

Code, warp designs, training configurations and result tables for the article

> Alam, R., Sayeed, M. S., & Abdul Razak, S. F. **Scale-Optimal Image Warping for Real-Time Detection of Road Users
> with YOLO.**

Real-time detectors shrink every camera frame to a small input tensor, so distant vehicles, pedestrians and cyclists cover
only a few pixels. The **Scale-Optimal Warp (SOW)** is a fixed, separable and monotone resampling of the camera image onto
the same tensor. It maximizes a concave objective (the class-balanced mean log size of the training objects) with a
ceiling at the native camera resolution and a floor at half the uniform scale, and it is computed from the training labels
alone. The detector, its input size and its FLOPs do not change. Boxes stay boxes, so labels transfer exactly and
detections map back to the camera image exactly.

![What the network sees: letterbox (a) and SOW (b) on the same 640 x 224 tensor](figures/fig1_sow_canvas.png)

## Main results

**KITTI** (Chen split, test set of 1,885 images, 640 x 224 input, COCO-style mAP50-95 in the camera frame; 95% CI from
10,000 image-level bootstrap resamples):

| Model | Seeds | mAP50 | mAP50-95 | 95% CI | GFLOPs |
|---|---|---|---|---|---|
| **SOW-YOLO26-s (ours)** | 3 | 0.660 ± 0.010 | **0.405 ± 0.004** | [0.394, 0.418] | 7.21 |
| YOLO26-s + density warp (FOVEA-style) | 3 | 0.639 (seed 0) | 0.391 ± 0.008 | [0.380, 0.403] | 7.21 |
| YOLO26-s (letterbox host) | 3 | 0.617 ± 0.005 | 0.370 ± 0.003 | [0.359, 0.383] | 7.21 |
| YOLO11-s | 1 | 0.583 | 0.357 | [0.345, 0.369] | 7.47 |
| YOLO26-s + P2 head | 1 | 0.598 | 0.356 | [0.345, 0.370] | 8.46 |
| YOLOv9-s | 1 | 0.578 | 0.350 | [0.338, 0.363] | 9.36 |
| YOLOv8-s | 1 | 0.584 | 0.349 | [0.337, 0.363] | 9.95 |
| YOLO12-s | 1 | 0.624 | 0.344 | [0.333, 0.357] | 7.66 |
| YOLOv10-s | 1 | 0.545 | 0.332 | [0.321, 0.346] | 7.51 |

Paired bootstrap tests (10,000 shared resamples, three seeds per model averaged within each resample):

| Comparison | Δ mAP50-95 | 95% CI | p |
|---|---|---|---|
| SOW vs. letterbox host | +0.035 | [0.028, 0.043] | < 0.001 |
| SOW vs. density warp | +0.015 | [0.009, 0.021] | < 0.001 |
| Density warp vs. letterbox host | +0.021 | [0.013, 0.029] | < 0.001 |

The gain comes mainly from cars (+0.028) and cyclists (+0.073); pedestrians gained +0.005 (p = 0.36). On the 1,841 test
images with no near-duplicate in the validation split, SOW still led the host by 0.037 (95% CI [0.030, 0.045]).

**Argoverse-HD** (5,035 test frames from 24 drives, 640 x 416 input, COCO AP in %, mean ± SD over three seeds):

| Model | AP | APS | APL |
|---|---|---|---|
| **SOW-YOLO26-s (ours)** | **32.2 ± 0.9** | 18.1 ± 0.8 | **49.6 ± 2.0** |
| YOLO26-s + density warp | 30.9 ± 0.4 | **19.0 ± 0.8** | 45.6 ± 1.2 |
| YOLO26-s (letterbox host) | 23.4 ± 0.5 | 8.7 ± 0.1 | 47.3 ± 2.2 |

Paired drive-level bootstrap (10,000 resamples of the 24 test drives, three seeds per model): SOW vs. letterbox
host +8.8 AP (95% CI [5.7, 11.6], p < 0.001, better on all 24 drives); SOW vs. density warp +1.3 AP
(95% CI [0.1, 2.9], p = 0.018, better on 15 of 24 drives; seed-level Welch test p = 0.051).

**Latency** (GPU-side, before NMS: from the 8-bit frame in GPU memory to the raw network output; NVIDIA T4, batch 1, FP16,
CUDA graphs): KITTI 2.85 ms (letterbox) vs. 3.00 ms (SOW); Argoverse-HD 4.56 ms vs. 4.57 ms. NMS and the frame upload are
the same for every model.

Limitations reported in the paper: a 960-pixel letterbox is more accurate than SOW at 640 pixels (at 2.2 times the
FLOPs); recall beyond 50 m fell; the pedestrian gain on KITTI is small and not significant; SOW gave no gain on YOLO11-s;
the other detectors were trained with one seed each; under severe synthetic corruption SOW loses its lead; the
self-calibrated horizon was tested only on synthetic pitch shifts; the KITTI validation and test images share drives.

## Repository layout

| Path | Content |
|---|---|
| [`sow/sepwarp.py`](sow/sepwarp.py) | The warp: design from labels (`design_warps`, `optimal_density`), image resampling on CPU (`apply`) and GPU (`torch_apply`), exact box mapping (`boxes_to_canvas`, `boxes_to_source`), horizon shift (`shifted_y`) |
| [`notebooks/SOW_YOLO_KITTI_Colab.ipynb`](notebooks/SOW_YOLO_KITTI_Colab.ipynb) | Full KITTI experiment for Google Colab: data, warp design, training of all models, evaluation, statistics, speed and deployment benchmarks, figures and tables |
| [`notebooks/SOW_YOLO_Argoverse_Colab.ipynb`](notebooks/SOW_YOLO_Argoverse_Colab.ipynb) | Full Argoverse-HD experiment for Google Colab |
| [`warps/`](warps/) | The warps used in the paper (JSON; `optimal` = SOW, `optimal_y` = rows only, `kde` = density warp, `uniform` = uniform stretch, `optimal_960` = SOW at 960 x 320) |
| [`splits/`](splits/) | Image lists of the KITTI (Chen et al.) and Argoverse-HD splits used |
| [`configs/`](configs/) | The Ultralytics `args.yaml` and per-epoch `results.csv` of every training run (21 KITTI, 9 Argoverse-HD), and the software and hardware environment of each experiment (`configs/environment/`) |
| [`results/`](results/) | All result tables (CSV) produced by the notebooks; [`results/reanalysis/`](results/reanalysis/) holds the outputs of the re-analysis scripts |
| [`analysis/`](analysis/) | CPU scripts that re-check the paper's statistics from the released predictions (see below) |
| [`figures/`](figures/) | The figures of the paper |
| [`examples/warp_demo.py`](examples/warp_demo.py) | Warp an image, optionally detect with SOW-trained weights and map the boxes back |

## Quick start

```bash
pip install -r requirements.txt
python examples/warp_demo.py path/to/kitti_image.png                    # writes sow_demo_canvas.jpg
python examples/warp_demo.py path/to/kitti_image.png --weights best.pt  # also detects and maps boxes back
```

Use the warp in your own pipeline:

```python
import json
from sow.sepwarp import SepWarp

w = SepWarp.from_json(json.load(open("warps/kitti_warps.json"))["optimal"])
canvas = w.apply(image)                          # H x W x 3 uint8 -> 224 x 640 x 3 uint8
boxes_cam = w.boxes_to_source(boxes_canvas, W, H)  # exact inverse mapping of detections
```

To design a warp for a new camera or canvas, call `design_warps(objects, (W, H), out_w, out_h)` with the training boxes
`(class, x1, y1, x2, y2, W, H)`; no image is read and no network is trained.

## Reproducing the experiments

1. Open a notebook in Google Colab with a GPU runtime (a free T4 is enough) and run the cells in order. The notebooks mount
   Google Drive and keep every run, cache and result there, so a disconnected session resumes where it stopped.
2. KITTI is fetched with `kagglehub` from public Kaggle mirrors of the KITTI 2D object benchmark. Argoverse-HD annotations
   and the Argoverse 1.1 front-camera frames are streamed from their public sources by the notebook.
3. Every model is trained with Ultralytics 8.4.210 (pinned) for 60 epochs at batch 16: SGD with momentum 0.937 and weight
   decay 0.0005, learning rate 0.01 decaying linearly to 0.0001 after a 3-epoch warm-up, mixed precision, mosaic switched
   off for the last 10 epochs, and the default augmentation (scale 0.5-1.5, translation 10%, horizontal flips, colour
   jitter, RandAugment, random erasing; rotation, shear, perspective, mixup and copy-paste off). The exact arguments of
   each run are in `configs/`. The KITTI notebook keeps its files in the Drive folder `PS_YOLO_KITTI` (a legacy name from
   an earlier experiment).
4. Training every KITTI model takes about 30 GPU-hours on a T4 (per-run times in
   `results/kitti/table10_training_cost.csv`); the nine Argoverse-HD runs take about 12 GPU-hours, plus a one-time download
   of the front-camera frames.

## Re-analysis scripts (CPU only)

The scripts in [`analysis/`](analysis/) recompute the statistics of the paper from the predictions saved by the notebooks
(Drive folders `PS_YOLO_KITTI/` and `SOW_ARGOVERSE/`). They need only NumPy, SciPy and Pillow; `p2_params.py` also needs
Ultralytics. Each script states its inputs in its docstring.

| Script | What it does |
|---|---|
| `export_notebook_code.py NOTEBOOK OUT_DIR` | Writes the KITTI notebook's code cells to `nb_all_code.py` and its evaluator cell to `c08_evaluator.py`; the KITTI scripts read the evaluator from these files, so the numbers come from the same code as the notebook |
| `kitti_boot10k.py NB_ALL_CODE C08_EVALUATOR RES_DIR META_JSON OUT_DIR B NPROC` | KITTI: checks that every run reproduces the reported mAP, draws B shared image-level bootstrap resamples (`default_rng(2026)`; the first 1,000 equal the released ones), and recomputes precision, recall and recall by distance and height at thresholds chosen on the validation split |
| `argo_boot10k.py EVAL_DIR SPLITS_JSON OUT_DIR B NPROC` | Argoverse-HD: checks that the re-accumulated AP equals the official COCO AP of every run, draws B drive-level bootstrap resamples and checks that the train, validation and test drives are disjoint |
| `solver_check.py META_JSON SPLIT_JSON WARPS_JSON SEPWARP_DIR OUT_JSON` | Re-solves the KITTI warp, compares it with SciPy's SLSQP solver, reports the Frank-Wolfe duality gap and the effect of the smoothing width |
| `kitti_neardup.py IMG_DIR SPLIT_JSON RES_DIR META_JSON NB_ALL_CODE C08 OUT_JSON B` | Flags KITTI test images that have a near-duplicate in the validation split and re-scores the main comparisons without them |
| `combine_numbers.py KITTI_BOOT_DIR ARGO_BOOT_DIR SOLVER_JSON NEARDUP_JSON OUT_JSON [REPORT_JSON]` | Turns the outputs above into the formatted numbers that the manuscript quotes |
| `make_figures.py`, `p2_params.py` | The figures of the paper; the per-part parameter count of the P2-head variant |

The outputs used in the paper are in [`results/reanalysis/`](results/reanalysis/).

## Data and licenses

- The code is released under the **GNU Affero General Public License v3.0** (see `LICENSE`), because it builds on
  Ultralytics YOLO, which is AGPL-3.0.
- No dataset images or labels are included. KITTI is available from <https://www.cvlibs.net/datasets/kitti/> under its own
  (non-commercial) license; Argoverse 1.1 and Argoverse-HD are available from <https://www.argoverse.org/> under their own
  licenses.
- Trained weights are not included because of their size; they are available from the authors on reasonable request.

## Citation

If you use this code, please cite the article (see [`CITATION.cff`](CITATION.cff)); the reference will be updated with the
DOI once the article is published.
