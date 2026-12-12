"""KITTI re-analysis from the released predictions (CPU): 10,000 shared bootstrap resamples, validation-chosen thresholds.

Per run (one process each):
  * mAP50-95 / per-class AP of the deployed-path test predictions (must equal the paper's numbers),
  * B shared image resamples (numpy default_rng(2026), the generator of the notebook; the first 1,000 resamples must equal the
    released boot_strong_1000_deploy.npy),
  * confidence thresholds chosen on the VALIDATION predictions of the same model (pooled-F1 threshold for recall analyses,
    class-mean-F1 threshold for precision/recall), and the test precision, recall, recall by distance and by height there.
The evaluator functions are copied verbatim from the notebook source (nb_all_code.py, c08_evaluator.py).
usage: python kitti_boot10k.py NB_ALL_CODE C08_EVALUATOR RES_DIR META_JSON OUT_DIR B NPROC
"""
import json
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

NB_SRC, C08_SRC, RES, META_F, OUT, B, NPROC = sys.argv[1:8]
B, NPROC = int(B), int(NPROC)
RES, OUT = Path(RES), Path(OUT)
E = RES / "eval" / "3class_chen_s640_e60"
RUNS = ["yolo26s-s0", "yolo26s-s1", "yolo26s-s2", "sow-yolo26s-s0", "sow-yolo26s-s1", "sow-yolo26s-s2", "kde-yolo26s-s0",
        "kde-yolo26s-s1", "kde-yolo26s-s2", "yolov8s-s0", "sow-yolov8s-s0", "yolo11s-s0", "sow-yolo11s-s0", "yolo26s-960-s0",
        "sow-yolo26s-960-s0", "yolo12s-s0", "yolov9s-s0", "yolov10s-s0", "p2pan-yolo26s-s0", "uni-yolo26s-s0", "sowy-yolo26s-s0"]
H_BINS = np.geomspace(8, 300, 13)


def _extract(src, names):
    """Source text of the top-level functions `names` (and nothing else) from a notebook source file."""
    text = Path(src).read_text(encoding="utf-8")
    out = []
    for n in names:
        m = re.search(rf"^def {n}\(.*?(?=^\S)", text, re.S | re.M)
        assert m, f"{n} not found in {src}"
        out.append(m.group(0))
    return "\n".join(out)


def _env():
    g = dict(np=np, NC=3, NAMES=["Car", "Pedestrian", "Cyclist"], MAX_DETS=100, IOUS=np.round(np.linspace(0.5, 0.95, 10), 2),
             DIST_EDGES=[0, 10, 20, 30, 40, 50, 60, 80], CAR_LIKE=[0], VRU=[1, 2], META=json.load(open(META_F)))
    exec(_extract(NB_SRC, ["iou_matrix", "ioa_max", "build_gt", "match", "average_precision", "best_f1_threshold",
                           "distance_recall"]), g)
    exec(_extract(C08_SRC, ["mean_pr", "load_dets_arr"]), g)
    return g


def pr_at(M, thr, NC=3):
    """Class-mean precision and recall (IoU 0.5) at a FIXED confidence threshold (chosen elsewhere)."""
    P, R = [], []
    npos = M["npos"].sum(0)
    for c in range(NC):
        sel = M["order"][c]
        if npos[c] == 0:
            continue
        k = int(np.sum(M["score"][sel] >= thr))
        tp, fp = M["tpk"][c][:k, 0].sum(), M["fpk"][c][:k, 0].sum()
        R.append(tp / npos[c])
        P.append(tp / max(tp + fp, 1e-12) if k else 1.0)
    return float(np.mean(P)), float(np.mean(R))


def work(run):
    t0 = time.time()
    g = _env()
    ids = json.loads((RES / "cache" / "split_3class_chen.json").read_text())
    GT, GV = g["build_gt"](ids["test"]), g["build_gt"](ids["val"])
    d = E / run
    tf = d / "preds_deploy.npz" if (d / "preds_deploy.npz").exists() else d / "preds.npz"
    MT = g["match"](GT, g["load_dets_arr"](np.load(tf)["det"], len(GT)))
    ap = g["average_precision"](MT)
    base = np.r_[np.nanmean(ap), np.nanmean(ap, 1)]
    thr_pool_test = g["best_f1_threshold"](MT)
    P_t, R_t, thr_cm_test = g["mean_pr"](MT)
    dist_test = g["distance_recall"](GT, MT, thr_pool_test)
    val = {}
    if (d / "preds_val.npz").exists():  # validation predictions were kept for the seed-0 host and SOW models
        MV = g["match"](GV, g["load_dets_arr"](np.load(d / "preds_val.npz")["det"], len(GV)))
        thr_pool_val = g["best_f1_threshold"](MV)
        _, _, thr_cm_val = g["mean_pr"](MV)
        P_v, R_v = pr_at(MT, thr_cm_val)
        h = np.concatenate([x["h"] for x in GT])
        c = np.concatenate([x["cls"] for x in GT])
        hrec = {}
        for thr_name, thr in (("valthr", thr_pool_val), ("testthr", thr_pool_test)):
            found = np.concatenate(MT["gms"]) >= thr
            for name, mask in (("vehicle", c == 0), ("vru", c > 0)):
                xs, ys, ns = [], [], []
                for lo, hi in zip(H_BINS[:-1], H_BINS[1:]):
                    s_ = mask & (h >= lo) & (h < hi)
                    if s_.sum() >= 10:
                        xs.append(float(np.sqrt(lo * hi))), ys.append(float(found[s_].mean())), ns.append(int(s_.sum()))
                hrec[f"{name}_{thr_name}"] = dict(h=xs, recall=ys, n=ns)
        val = dict(mAP_val=float(np.nanmean(g["average_precision"](MV))), thr_pool_val=thr_pool_val, thr_cm_val=thr_cm_val,
                   P_valthr=P_v, R_valthr=R_v, dist_valthr=g["distance_recall"](GT, MT, thr_pool_val), height_recall=hrec)
    # bootstrap
    rng, n = np.random.default_rng(2026), len(GT)
    boot = np.zeros((B, 4))
    for b in range(B):
        a = np.nanmean(g["average_precision"](MT, weights=np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)), 1)
        boot[b] = np.nanmean(a), *a
    np.save(OUT / f"boot{B}_{run}.npy", boot)
    ref_f = d / "boot_strong_1000_deploy.npy"
    ref = np.load(ref_f) if ref_f.exists() else None
    k = min(B, 1000)
    same1000 = None if ref is None else float(np.abs(boot[:k] - ref[:k]).max())
    an = json.loads((d / "analysis_v3.json").read_text()) if (d / "analysis_v3.json").exists() else {}
    res = dict(run=run, test_file=tf.name, mAP=float(base[0]), ap=base[1:].tolist(), paper_mAP=an.get("mAP"), paper_P=an.get("P"),
               paper_R=an.get("R"), paper_f1_thr=an.get("f1_thr"), thr_pool_test=thr_pool_test, thr_cm_test=thr_cm_test,
               P_testthr=P_t, R_testthr=R_t, dist_testthr=dist_test, val=val, boot_first1000_maxdiff=same1000,
               seconds=time.time() - t0)
    (OUT / f"run_{run}.json").write_text(json.dumps(res, indent=1))
    return (f"{run:20s} mAP {base[0]:.5f} (paper {an.get('mAP')}) P/R@test-thr {P_t:.4f}/{R_t:.4f} (paper {an.get('P')}/{an.get('R')}) "
            f"thr {thr_pool_test:.4f} (paper {an.get('f1_thr')}) | val {({k: v for k, v in val.items() if k.startswith(('thr', 'P_', 'R_', 'mAP'))})} "
            f"| boot maxdiff {same1000} | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [r for r in RUNS if not (OUT / f"run_{r}.json").exists()]
    with Pool(NPROC) as pool:
        for line in pool.imap_unordered(work, todo):
            print(line, flush=True)
