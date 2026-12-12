"""Split-integrity check for the KITTI validation/test division (images of Chen et al.'s evaluation half, split by image).

Chen et al.'s train and evaluation halves come from different drives, so the similarity of each validation image to its
closest TRAINING image is a null distribution for "different drive".  A test image whose closest VALIDATION image is more
similar than the 99th percentile of that null is flagged as a likely same-drive neighbour.  Similarity: Pearson correlation
of 128 x 40 grayscale thumbnails (whole image, lower 3/4 also checked).  The SOW-host comparison is then re-scored on the
test images with no flagged neighbour (paired bootstrap within that subset, seeds pooled as in the paper).
usage: python kitti_neardup.py IMG_DIR SPLIT_JSON RES_DIR META_JSON NB_ALL_CODE C08 OUT_JSON B
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

IMG, SPLIT_F, RES, META_F, NB_SRC, C08_SRC, OUT_F, B = sys.argv[1:9]
B = int(B)
sp = json.loads(Path(SPLIT_F).read_text())


def thumbs(ids):
    X = np.zeros((len(ids), 40 * 128), np.float32)
    for k, s in enumerate(ids):
        a = np.asarray(Image.open(Path(IMG) / f"{s}.jpg").convert("L").resize((128, 40), Image.BILINEAR), np.float32).ravel()
        a -= a.mean()
        X[k] = a / (np.linalg.norm(a) + 1e-6)
    return X


Xtr, Xva, Xte = thumbs(sp["train"]), thumbs(sp["val"]), thumbs(sp["test"])
null = (Xva @ Xtr.T).max(1)            # val -> closest train image (different drives by construction)
te_va = (Xte @ Xva.T).max(1)           # test -> closest val image
te_tr = (Xte @ Xtr.T).max(1)           # test -> closest train image (also different drives)
thr = float(np.quantile(null, 0.99))
flag = te_va > thr
print(f"null (val->train) corr: median {np.median(null):.3f}, 99th pct {thr:.3f}; test->val: median {np.median(te_va):.3f}; "
      f"test->train: median {np.median(te_tr):.3f}, share above thr {np.mean(te_tr > thr):.3f}")
print(f"test images with a likely same-drive neighbour in validation: {flag.sum()} of {len(flag)} ({flag.mean():.1%})")

# ---- re-score SOW vs host (3 seeds) and SOW vs density on the unflagged subset ----
import re  # noqa: E402


def _extract(src, names):
    text = Path(src).read_text(encoding="utf-8")
    return "\n".join(re.search(rf"^def {n}\(.*?(?=^\S)", text, re.S | re.M).group(0) for n in names)


g = dict(np=np, NC=3, NAMES=["Car", "Pedestrian", "Cyclist"], MAX_DETS=100, IOUS=np.round(np.linspace(0.5, 0.95, 10), 2),
         DIST_EDGES=[0, 10, 20, 30, 40, 50, 60, 80], CAR_LIKE=[0], VRU=[1, 2], META=json.load(open(META_F)))
exec(_extract(NB_SRC, ["iou_matrix", "ioa_max", "build_gt", "match", "average_precision"]), g)
exec(_extract(C08_SRC, ["load_dets_arr"]), g)
GT = g["build_gt"](sp["test"])
E = Path(RES) / "eval" / "3class_chen_s640_e60"
keep_idx = np.nonzero(~flag)[0]
n_keep = len(keep_idx)
runs = {m: [f"{p}-s{s}" for s in (0, 1, 2)] for m, p in (("host", "yolo26s"), ("sow", "sow-yolo26s"), ("kde", "kde-yolo26s"))}
M = {r: g["match"](GT, g["load_dets_arr"](np.load(E / r / "preds_deploy.npz")["det"], len(GT))) for rs in runs.values() for r in rs}
base_w = np.zeros(len(GT))
base_w[keep_idx] = 1.0
point = {r: float(np.nanmean(g["average_precision"](M[r], weights=base_w))) for r in M}
rng = np.random.default_rng(2026)
boot = {r: np.zeros(B) for r in M}
for b in range(B):
    w = np.zeros(len(GT))
    np.add.at(w, keep_idx[rng.integers(0, n_keep, n_keep)], 1.0)
    for r in M:
        boot[r][b] = np.nanmean(g["average_precision"](M[r], weights=w))
out = dict(threshold=thr, null_median=float(np.median(null)), test_val_median=float(np.median(te_va)),
           n_test=len(flag), n_flagged=int(flag.sum()), n_kept=n_keep, point=point, comparisons={})
for a, b_ in (("sow", "host"), ("sow", "kde"), ("kde", "host")):
    D = np.mean([boot[r] for r in runs[a]], 0) - np.mean([boot[r] for r in runs[b_]], 0)
    d0 = np.mean([point[r] for r in runs[a]]) - np.mean([point[r] for r in runs[b_]])
    p = 2 * min((np.sum(D <= 0) + 1) / (B + 1), (np.sum(D >= 0) + 1) / (B + 1))
    out["comparisons"][f"{a}-{b_}"] = dict(delta=float(d0), lo=float(np.percentile(D, 2.5)), hi=float(np.percentile(D, 97.5)), p=float(min(p, 1)))
    print(f"unflagged subset ({n_keep} images), {a} - {b_}: {d0:+.4f} [{np.percentile(D, 2.5):+.4f}, {np.percentile(D, 97.5):+.4f}] p = {min(p, 1):.4f}")
Path(OUT_F).write_text(json.dumps(out, indent=1))
