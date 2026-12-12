"""Argoverse-HD re-analysis from the released per-image COCO evaluations (CPU): drive-level bootstrap with B resamples.

* loads coco_test.pkl of each run with a restricted unpickler (numpy arrays and builtin containers only),
* checks that the unweighted re-accumulation equals the official COCO AP of the run,
* resamples whole drives with numpy default_rng(2026) exactly as the notebook did (so B = 1000 reproduces the released
  pairs/*.json), and saves the per-run AP of every resample,
* also checks split integrity at the drive level (train / validation / test drives disjoint).
usage: python argo_boot10k.py EVAL_DIR SPLITS_JSON OUT_DIR B NPROC
"""
import io
import json
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

EVAL, SPLITS_F, OUT, B, NPROC = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
RUNS = [f"{m}-s{s}" for m in ("yolo26s", "sow-yolo26s", "kde-yolo26s") for s in (0, 1, 2)]
REC_THR = np.linspace(0, 1, 101)


class SafeUnpickler(pickle.Unpickler):
    OK = {("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
          ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"), ("builtins", "dict"), ("builtins", "list"),
          ("builtins", "tuple"), ("builtins", "float"), ("builtins", "int"), ("builtins", "bool"), ("collections", "OrderedDict")}

    def find_class(self, module, name):
        if (module, name) in self.OK:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def weighted_ap(comp, wimg):
    """Copied verbatim from the notebook (a08_eval.py): pycocotools accumulation with per-image weights."""
    aps = []
    for c in comp:
        npig = float((c["npig"] * wimg).sum())
        if npig <= 0:
            continue
        if c["tp"] is None:
            aps.append(0.0)
            continue
        wd = wimg[c["img"]][None, :]
        keep = ~c["ig"]
        tp = np.cumsum((c["tp"] & keep) * wd, 1)
        fp = np.cumsum((~c["tp"] & keep) * wd, 1)
        rc, pr = tp / npig, tp / (tp + fp + np.spacing(1))
        pr = np.maximum.accumulate(pr[:, ::-1], 1)[:, ::-1]
        q = 0.0
        for t in range(rc.shape[0]):
            k = np.searchsorted(rc[t], REC_THR, side="left")
            q += np.where(k < rc.shape[1], pr[t][np.minimum(k, rc.shape[1] - 1)], 0.0).mean()
        aps.append(q / rc.shape[0])
    return float(np.mean(aps)) if aps else float("nan")


def drive_index():
    test = json.load(open(SPLITS_F))["test"]
    pre = [s.split("_")[0] for s in test]
    logs = sorted(set(pre))
    return np.array([logs.index(p) for p in pre]), logs


def work(run):
    t0 = time.time()
    res, comp = SafeUnpickler(io.BytesIO((EVAL / run / "coco_test.pkl").read_bytes())).load()
    di, logs = drive_index()
    one = np.ones(len(di))
    ap0 = weighted_ap(comp, one)
    rng = np.random.default_rng(2026)
    boot = np.zeros(B)
    for b in range(B):
        boot[b] = weighted_ap(comp, np.bincount(rng.integers(0, len(logs), len(logs)), minlength=len(logs)).astype(np.float64)[di])
    per_drive = [weighted_ap(comp, (di == j).astype(np.float64)) for j in range(len(logs))]
    np.save(OUT / f"argo_boot{B}_{run}.npy", boot)
    out = dict(run=run, AP_official=res["AP"], AP_reaccumulated=ap0, APs=res["APs"], APm=res["APm"], APl=res["APl"],
               per_class=res["per_class"], per_drive=per_drive, n_frames=len(di), n_drives=len(logs), seconds=time.time() - t0)
    (OUT / f"argo_run_{run}.json").write_text(json.dumps(out, indent=1))
    return f"{run}: AP official {res['AP']:.5f} re-accumulated {ap0:.5f} | {time.time() - t0:.0f}s"


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    sp = json.load(open(SPLITS_F))
    drv = {k: {s.split("_")[0] for s in sp[k]} for k in ("train", "val", "test")}
    hold = {s.split("-")[0] for s in sp["holdout"]}
    integ = dict(n_drives={k: len(v) for k, v in drv.items()}, train_test=len(drv["train"] & drv["test"]), val_test=len(drv["val"] & drv["test"]),
                 train_val=len(drv["train"] & drv["val"]), val_drives_are_holdout=drv["val"] <= hold)
    print("drive-level split integrity:", integ)
    (OUT / "argo_split_integrity.json").write_text(json.dumps({k: (v if not isinstance(v, set) else sorted(v)) for k, v in integ.items()}))
    todo = [r for r in RUNS if not (OUT / f"argo_run_{r}.json").exists()]
    with Pool(NPROC) as pool:
        for line in pool.imap_unordered(work, todo):
            print(line, flush=True)
