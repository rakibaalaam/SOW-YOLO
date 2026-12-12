"""Turn the re-analysis result files into the formatted numbers used by the manuscript (numbers.json).

Every number written here is computed from the result files; nothing is typed in by hand.
  * KITTI: 10,000 shared image-level bootstrap resamples per run (kitti_boot10k.py) -> model CIs, paired comparisons,
    per-class tests, per-class seed means.  Three-seed models are averaged over their seeds inside each resample.
  * Argoverse-HD: 10,000 drive-level resamples per run (argo_boot10k.py) -> pooled one-sided tests.
  * Solver check (solver_check.py) and split check (kitti_neardup.py), when their result files exist.
p-values: KITTI two-sided 2*min((#D<=0 + 1)/(B + 1), (#D>=0 + 1)/(B + 1)); Argoverse one-sided (#D<=0 + 1)/(B + 1).
usage: python combine_numbers.py KITTI_BOOT_DIR ARGO_BOOT_DIR SOLVER_JSON NEARDUP_JSON OUT_JSON [REPORT_JSON]
"""
import json
import sys
from pathlib import Path

import numpy as np

KB, AB, SOLVER_F, ND_F, OUT = (Path(a) for a in sys.argv[1:6])
REPORT = Path(sys.argv[6]) if len(sys.argv) > 6 else None
N = {}      # formatted strings for the manuscript
RAW = {}    # unformatted values, for the record


def fmt_p(p, floor):
    """Table form and running-text form of a p-value."""
    if p <= floor * 1.0000001 or p < 0.001:
        return "< 0.001", "p < 0.001"
    s = f"{p:.3f}" if p < 0.1 else f"{p:.2f}"
    return s, f"p = {s}"


def num(v, nd=3):
    """Fixed decimals; one more decimal when rounding would print a non-zero value as 0.000."""
    s = f"{abs(v):.{nd}f}"
    if v != 0 and float(s) == 0:
        s = f"{abs(v):.{nd + 1}f}"
    return s


def sgn(x, nd=3):
    return f"{'+' if x >= 0 else '−'}{num(x, nd)}"


def ci(lo, hi, nd=3, signed=True):
    f = (lambda v: sgn(v, nd)) if signed else (lambda v: ("−" if v < 0 else "") + num(v, nd))
    return f"[{f(lo)}, {f(hi)}]"


# ---------------------------------------------------------------- KITTI ---------------------------------------------
runs = {}
for f in sorted(KB.glob("run_*.json")):
    d = json.loads(f.read_text())
    runs[d["run"]] = d
B = None
boot = {}
for r in runs:
    a = np.load(KB / f"boot10000_{r}.npy")
    boot[r], B = a, a.shape[0]
KFLOOR = 2 / (B + 1)
MODELS = {"sow": [f"sow-yolo26s-s{i}" for i in range(3)], "host": [f"yolo26s-s{i}" for i in range(3)],
          "kde": [f"kde-yolo26s-s{i}" for i in range(3)], "y11": ["yolo11s-s0"], "p2": ["p2pan-yolo26s-s0"],
          "v9": ["yolov9s-s0"], "v8": ["yolov8s-s0"], "y12": ["yolo12s-s0"], "v10": ["yolov10s-s0"],
          "sow_v8": ["sow-yolov8s-s0"], "sow_y11": ["sow-yolo11s-s0"], "host960": ["yolo26s-960-s0"],
          "sow960": ["sow-yolo26s-960-s0"], "sow0": ["sow-yolo26s-s0"]}
missing = sorted({r for rs in MODELS.values() for r in rs} - set(runs))
assert not missing, f"KITTI runs missing: {missing}"


def kpoint(m, col=0):
    """Seed-mean point estimate; col 0 = mAP50-95, 1..3 = car, pedestrian, cyclist AP50-95."""
    return float(np.mean([runs[r]["mAP"] if col == 0 else runs[r]["ap"][col - 1] for r in MODELS[m]]))


def kboot(m, col=0):
    return np.mean([boot[r][:, col] for r in MODELS[m]], 0)


def kcompare(key, a, b, col=0):
    D = kboot(a, col) - kboot(b, col)
    d = kpoint(a, col) - kpoint(b, col)
    p = min(1.0, 2 * min((np.sum(D <= 0) + 1) / (B + 1), (np.sum(D >= 0) + 1) / (B + 1)))
    lo, hi = np.percentile(D, [2.5, 97.5])
    pt, ptt = fmt_p(p, KFLOOR)
    N[f"{key}.d"], N[f"{key}.dabs"], N[f"{key}.ci"], N[f"{key}.p"], N[f"{key}.pt"] = sgn(d), f"{abs(d):.3f}", ci(lo, hi, signed=False), pt, ptt
    RAW[key] = dict(delta=d, lo=float(lo), hi=float(hi), p=float(p), B=B)


for m in ("sow", "host", "kde", "y11", "p2", "v9", "v8", "y12", "v10"):
    lo, hi = np.percentile(kboot(m), [2.5, 97.5])
    N[f"ci.{m}"] = ci(lo, hi, signed=False)
    for k, c in (("car", 1), ("ped", 2), ("cyc", 3)):
        N[f"pc.{m}.{k}"] = f"{kpoint(m, c):.3f}"
    RAW[f"model.{m}"] = dict(mAP=kpoint(m), lo=float(lo), hi=float(hi), per_class=[kpoint(m, c) for c in (1, 2, 3)])
kcompare("sow_host", "sow", "host")
kcompare("sow_kde", "sow", "kde")
kcompare("kde_host", "kde", "host")
for k, c in (("pc_car", 1), ("pc_ped", 2), ("pc_cyc", 3)):
    kcompare(k, "sow", "host", c)
kcompare("v8", "sow_v8", "v8")
kcompare("y11", "sow_y11", "y11")
kcompare("host960_host640", "host960", "host")
kcompare("sow640_host960", "sow", "host960")
kcompare("sow960_host960", "sow960", "host960")
ps = []
for m in ("y11", "v9", "v8", "y12", "v10"):
    kcompare(f"s0_{m}", "sow0", m)
    ps.append(RAW[f"s0_{m}"]["p"])
    assert RAW[f"s0_{m}"]["delta"] > 0
pmax = max(ps)
N["s0_vs_base"] = "p < 0.001 for all five" if pmax < 0.001 else f"p ≤ {fmt_p(pmax, KFLOOR)[0]} for all five"
RAW["kitti_resamples"] = B

# ---------------------------------------------------------------- Argoverse-HD --------------------------------------
abs_ = {}
for f in sorted(AB.glob("argo_run_*.json")):
    d = json.loads(f.read_text())
    abs_[d["run"]] = d
if abs_:
    AM = {m: [f"{p}-s{i}" for i in range(3)] for m, p in (("host", "yolo26s"), ("sow", "sow-yolo26s"), ("kde", "kde-yolo26s"))}
    if all(r in abs_ for rs in AM.values() for r in rs):
        ab = {r: np.load(AB / f"argo_boot{10000}_{r}.npy") for rs in AM.values() for r in rs}
        BA = next(iter(ab.values())).shape[0]
        for key, a, b in (("a_sow_host", "sow", "host"), ("a_sow_kde", "sow", "kde"), ("a_kde_host", "kde", "host")):
            D = 100 * (np.mean([ab[r] for r in AM[a]], 0) - np.mean([ab[r] for r in AM[b]], 0))
            d = 100 * (np.mean([abs_[r]["AP_official"] for r in AM[a]]) - np.mean([abs_[r]["AP_official"] for r in AM[b]]))
            p = (np.sum(D <= 0) + 1) / (BA + 1)
            lo, hi = np.percentile(D, [2.5, 97.5])
            pt, ptt = fmt_p(p, 1 / (BA + 1))
            N[f"{key}.d"], N[f"{key}.ci"], N[f"{key}.p"], N[f"{key}.pt"] = f"{d:.1f}", ci(lo, hi, 1, signed=False), pt, ptt
            RAW[key] = dict(delta_AP_points=float(d), lo=float(lo), hi=float(hi), p_one_sided=float(p), B=BA)
            # per-drive sign counts from the per-drive AP of each run
            pdA = np.mean([abs_[r]["per_drive"] for r in AM[a]], 0)
            pdB = np.mean([abs_[r]["per_drive"] for r in AM[b]], 0)
            RAW[key]["drives_positive"] = int(np.sum(pdA > pdB))
            RAW[key]["n_drives"] = int(len(pdA))
        RAW["argo_resamples"] = BA

# ---------------------------------------------------------------- solver check -------------------------------------
if SOLVER_F.exists():
    sv = json.loads(SOLVER_F.read_text())
    ax = sv["axes"]

    def fac(Lx, Ly):
        gx, gy = np.exp(Lx - ax["x"]["L_uniform"]), np.exp(Ly - ax["y"]["L_uniform"])
        return f"{gx:.3f}", f"{gy:.3f}", f"{gx * gy:.3f}"

    def gapf(g, text=False):
        # the gap is >= 0 in exact arithmetic; values below 1e-12 (including round-off negatives) are reported as a bound
        if g < 1e-12:
            return "10<sup>−12</sup>" if text else "< 10<sup>−12</sup>"
        e = int(np.floor(np.log10(g)))
        return f"{g / 10 ** e:.1f}×10<sup>{'−' if e < 0 else ''}{abs(e)}</sup>"

    rows = {"it400": (ax["x"]["L_iter400_presmooth"], ax["y"]["L_iter400_presmooth"], ax["x"]["gap_iter400_presmooth"],
                      ax["y"]["gap_iter400_presmooth"]),
            "slsqp": (ax["x"]["slsqp"]["L"], ax["y"]["slsqp"]["L"], ax["x"]["slsqp"]["gap"], ax["y"]["slsqp"]["gap"]),
            "dep": (ax["x"]["L_deployed"], ax["y"]["L_deployed"], ax["x"]["gap_deployed"], ax["y"]["gap_deployed"])}
    for s_ in ("0", "2", "12"):
        rows[f"s{s_}"] = (ax["x"]["sigma_sweep"][s_]["L"], ax["y"]["sigma_sweep"][s_]["L"], ax["x"]["sigma_sweep"][s_]["gap"],
                          ax["y"]["sigma_sweep"][s_]["gap"])
    for k, (Lx, Ly, gx, gy) in rows.items():
        N[f"sv.{k}.w"], N[f"sv.{k}.h"], N[f"sv.{k}.a"] = fac(Lx, Ly)
        N[f"sv.{k}.gx"], N[f"sv.{k}.gy"] = gapf(gx), gapf(gy)
        N[f"sv.{k}.gx_t"], N[f"sv.{k}.gy_t"] = gapf(gx, True), gapf(gy, True)
    dec = sum(ax[a]["monotone_first400"]["n_decreases"] for a in ("x", "y"))
    N["sv.mono"] = "never decreased $L$" if dec == 0 else f"decreased $L$ in {dec} of 800 steps"
    RAW["solver"] = dict(reproduction=sv["reproduction"], **{f"{a}_{k}": ax[a][k] for a in ("x", "y") for k in (
        "L_uniform", "L_iter400_presmooth", "gap_iter400_presmooth", "L_iter3000", "gap_iter3000", "L_deployed",
        "gap_deployed", "L_star_lower", "L_star_upper", "monotone_first400", "max_abs_diff_iter400_vs_slsqp")},
        slsqp={a: ax[a]["slsqp"] for a in ("x", "y")}, geomean=sv["geomean_factor_vs_uniform"])

# ---------------------------------------------------------------- split check --------------------------------------
if ND_F.exists():
    nd = json.loads(ND_F.read_text())
    RAW["neardup"] = nd
    for key in ("sow-host", "sow-kde", "kde-host"):
        c = nd["comparisons"][key]
        pt, ptt = fmt_p(c["p"], 2 / (5000 + 1))
        k2 = "nd." + key.replace("-", "_")
        N[f"{k2}.d"], N[f"{k2}.ci"], N[f"{k2}.pt"] = sgn(c["delta"]), ci(c["lo"], c["hi"], signed=False), ptt
        N[f"{k2}.dabs"] = f"{abs(c['delta']):.3f}"
    N["nd.n_flagged"], N["nd.n_kept"] = f"{nd['n_flagged']:,}", f"{nd['n_kept']:,}"
    # verdict: are the full-split estimates inside the subset intervals?
    full = {k: RAW[k]["delta"] for k in ("sow_host", "sow_kde")}
    sub = {"sow_host": nd["comparisons"]["sow-host"], "sow_kde": nd["comparisons"]["sow-kde"]}
    inside = all(sub[k]["lo"] <= full[k] <= sub[k]["hi"] for k in full)
    fs = " and ".join(sgn(full[k]) for k in full)
    N["nd.verdict"] = (f"and the full-split differences ({fs}) lie inside both intervals" if inside else
                       f"against {fs} on the full split")
    RAW["neardup_vs_full"] = dict(full=full, inside=inside)

OUT.write_text(json.dumps(N, indent=1, ensure_ascii=False), encoding="utf-8")
if REPORT:
    REPORT.write_text(json.dumps(RAW, indent=1, default=float), encoding="utf-8")
print(f"{len(N)} numbers written to {OUT}")
for k in ("sow_host", "sow_kde", "kde_host", "pc_car", "pc_ped", "pc_cyc", "v8", "y11", "host960_host640", "sow640_host960",
          "sow960_host960", "a_sow_host", "a_sow_kde"):
    if k in RAW:
        print(f"  {k:16s} {RAW[k]}")
print("  s0_vs_base:", N["s0_vs_base"], [round(p, 5) for p in ps])
