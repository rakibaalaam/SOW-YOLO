"""Independent validation of the SOW warp solver on KITTI (training labels only; CPU, minutes).

For each axis it reports the objective L(p) (class-balanced mean log extent) of
  (a) the exact optimum from an independent general-purpose constrained solver (SciPy SLSQP / trust-constr),
  (b) the multiplicative update + KL projection after T iterations, before smoothing,
  (c) the deployed warp (smoothed with sigma = 6 bins, re-projected, mirror-symmetrised), read from the released JSON,
and certifies optimality with the Frank-Wolfe duality gap  gap(p) = max_{s in P} grad L(p).(s - p) >= L* - L(p),
which is an exact upper bound on the sub-optimality for a concave objective over the polytope P.
It also traces convergence over iterations and the effect of the smoothing width sigma in {0, 2, 6, 12}.
usage: python solver_check.py META_JSON SPLIT_JSON WARPS_JSON SEPWARP_DIR OUT_JSON
"""
import json
import sys
import time

import numpy as np
from scipy.optimize import minimize, Bounds, LinearConstraint
import scipy.sparse as sps

meta_f, split_f, warps_f, sepwarp_dir, out_f = sys.argv[1:6]
sys.path.insert(0, sepwarp_dir)
import sepwarp  # noqa: E402  (the released implementation)

META = json.load(open(meta_f))
TRAIN = json.load(open(split_f))["train"]
DEP = json.load(open(warps_f))
o = np.array([(c, x1, y1, x2, y2, META[s]["w"], META[s]["h"]) for s in TRAIN for c, x1, y1, x2, y2, *_ in META[s]["obj"]], float)
W0, H0 = float(np.median([META[s]["w"] for s in META])), float(np.median([META[s]["h"] for s in META]))
CW, CH = DEP["optimal"]["out_w"], DEP["optimal"]["out_h"]
cfg = dict(nbins_x=621, nbins_y=375, mag_max=1.0, mag_min_frac=0.5, class_balanced=True, smooth=6.0)
print(f"{len(o)} training boxes from {len(TRAIN)} images; reference size {W0:.0f} x {H0:.0f}; canvas {CW} x {CH}")

# ---- 0. the released implementation reproduces the deployed warp bit-for-bit? ----
t0 = time.time()
rep = sepwarp.design_warps(o, (W0, H0), CW, CH, **cfg)
dep_px = np.array(DEP["optimal"]["px"], float); dep_px /= dep_px.sum()
dep_py = np.array(DEP["optimal"]["py"], float); dep_py /= dep_py.sum()
rep_px, rep_py = rep["optimal"].px / rep["optimal"].px.sum(), rep["optimal"].py / rep["optimal"].py.sum()
repro = dict(max_abs_diff_px=float(np.abs(rep_px - dep_px).max()), max_abs_diff_py=float(np.abs(rep_py - dep_py).max()),
             seconds=time.time() - t0)
print("reproduction:", repro)

# ---- the two axis problems exactly as in sepwarp.design_warps / optimal_density ----
cls, x1, y1, x2, y2, Wi, Hi = (o[:, k] for k in range(7))
cnt = {c: (cls == c).sum() for c in np.unique(cls)}
wt = np.array([1.0 / cnt[c] for c in cls])
u1, u2 = x1 / Wi, x2 / Wi
prob = {
    "x": dict(lo=np.concatenate([u1, 1 - u2]), hi=np.concatenate([u2, 1 - u1]), w=np.concatenate([wt, wt]) / 2, n=cfg["nbins_x"],
              m_uni=CW / W0, dep=dep_px),
    "y": dict(lo=y1 / Hi, hi=y2 / Hi, w=wt, n=cfg["nbins_y"], m_uni=CH / H0, dep=dep_py),
}


def lmo(g, plo, phi):
    """argmax_{s in P} g.s for P = {plo <= s <= phi, sum s = 1}: greedy fill in descending gradient order."""
    n = len(g)
    s = np.full(n, plo)
    rest = 1.0 - n * plo
    for j in np.argsort(-g):
        add = min(phi - plo, rest)
        s[j] += add
        rest -= add
        if rest <= 0:
            break
    return s


res = dict(reproduction=repro, n_boxes=int(len(o)), axes={})
for ax, P in prob.items():
    C = sepwarp._coverage(P["lo"], P["hi"], P["n"])  # the released dense construction ...
    keep = C.sum(1) > 0
    C, w = sps.csr_matrix(C[keep]), P["w"][keep] / P["w"][keep].sum()  # ... stored sparse (same values) for speed
    n = P["n"]
    plo, phi = cfg["mag_min_frac"] / n, min(cfg["mag_max"] / P["m_uni"], 50.0) / n

    def L(p):
        return float(w @ np.log(np.maximum(C @ p, 1e-300)))

    def grad(p):
        return C.T @ (w / np.maximum(C @ p, 1e-300))

    def gap(p):
        g = grad(p)
        return float(g @ (lmo(g, plo, phi) - p))

    def feas(p):
        return dict(sum_err=float(abs(p.sum() - 1)), below=float(max(0.0, (plo - p).max())), above=float(max(0.0, (p - phi).max())))

    uni = np.full(n, 1.0 / n)
    # (b) multiplicative update + KL projection, with a long trace for convergence
    T_long = 3000
    p = uni.copy()
    trace = []
    p400 = None
    for t in range(1, T_long + 1):
        p = sepwarp._project(p * grad(p), plo, phi)
        if t in (1, 2, 5, 10, 20, 50, 100, 200, 300, 400, 600, 800, 1000, 1500, 2000, 3000):
            trace.append(dict(t=t, L=L(p), gap=gap(p)))
        if t == 400:
            p400 = p.copy()
    p_long = p
    dL = np.diff([L(q) for q in [uni]]) if False else None
    # monotonicity of the iteration over the first 400 steps
    p = uni.copy()
    Ls = [L(p)]
    for t in range(400):
        p = sepwarp._project(p * grad(p), plo, phi)
        Ls.append(L(p))
    steps = np.diff(Ls)
    mono = dict(min_step=float(steps.min()), n_decreases=int((steps < -1e-13).sum()),
                last10_change=float(Ls[-1] - Ls[-11]))

    # (a) independent solver: SLSQP on the same problem, started from the uniform density (not from the iterate)
    t0 = time.time()
    r = minimize(lambda q: -L(q), uni, jac=lambda q: -grad(q), method="SLSQP", bounds=Bounds(np.full(n, plo), np.full(n, phi)),
                 constraints=[LinearConstraint(np.ones((1, n)), 1.0, 1.0)], options=dict(maxiter=1500, ftol=1e-14))
    p_slsqp = np.clip(r.x, plo, phi)
    p_slsqp /= p_slsqp.sum()
    slsqp = dict(L=L(p_slsqp), gap=gap(p_slsqp), success=bool(r.success), message=str(r.message), iters=int(r.nit),
                 seconds=time.time() - t0, feas=feas(r.x))
    # best certified optimum value: the largest L among the candidates, with the smallest certified gap
    cands = {"slsqp": p_slsqp, "mult_3000": p_long}
    L_star_lb = max(L(q) for q in cands.values())                       # L* >= this (it is attained)
    L_star_ub = min(L(q) + gap(q) for q in cands.values())             # L* <= L(q) + gap(q) for every feasible q

    # (c) deployed warp and the smoothing sweep (smoothing applied to the 400-step iterate, as in the design)
    def finish(q, sigma):
        q = sepwarp._project(sepwarp._smooth(q, sigma), plo, phi)
        return (q + q[::-1]) / 2 if ax == "x" else q

    sweep = {}
    for sigma in (0, 2, 6, 12):
        q = finish(p400, sigma)
        sweep[str(sigma)] = dict(L=L(q), gap=gap(q), subopt_vs_Lstar_lb=L_star_lb - L(q))
    dep = P["dep"]
    res["axes"][ax] = dict(
        n_bins=n, n_intervals=int(C.shape[0]), p_min=plo, p_max=phi,
        L_uniform=L(uni), L_iter400_presmooth=L(p400), gap_iter400_presmooth=gap(p400), feas_iter400=feas(p400),
        L_iter3000=L(p_long), gap_iter3000=gap(p_long),
        L_deployed=L(dep), gap_deployed=gap(dep), feas_deployed=feas(dep),
        L_star_lower=L_star_lb, L_star_upper=L_star_ub, slsqp=slsqp, monotone_first400=mono, trace=trace, sigma_sweep=sweep,
        max_abs_diff_iter400_vs_slsqp=float(np.abs(p400 - p_slsqp).max() * n),
    )
    a = res["axes"][ax]
    json.dump(res, open(out_f + ".partial", "w"), indent=1)
    print(f"[{ax}] L uniform {a['L_uniform']:.6f} | iter400 {a['L_iter400_presmooth']:.6f} (gap {a['gap_iter400_presmooth']:.2e}) | "
          f"SLSQP {slsqp['L']:.6f} (gap {slsqp['gap']:.2e}, {slsqp['message']}, {slsqp['iters']} it, {slsqp['seconds']:.0f}s) | "
          f"L* in [{L_star_lb:.6f}, {L_star_ub:.6f}] | deployed {a['L_deployed']:.6f} (gap {a['gap_deployed']:.2e}) | mono {mono}")
    for s_, v in sweep.items():
        print(f"     sigma {s_:>2}: L {v['L']:.6f}  subopt {v['subopt_vs_Lstar_lb']:.2e}  gap {v['gap']:.2e}")

# geometric-mean extent factors relative to the uniform stretch (class-balanced), per axis and for the area
gm = {}
for key in ("L_iter400_presmooth", "L_deployed", "L_star_lower"):
    gx = np.exp(res["axes"]["x"][key] - res["axes"]["x"]["L_uniform"])
    gy = np.exp(res["axes"]["y"][key] - res["axes"]["y"]["L_uniform"])
    gm[key] = dict(width=float(gx), height=float(gy), area=float(gx * gy))
for s_ in ("0", "2", "6", "12"):
    gx = np.exp(res["axes"]["x"]["sigma_sweep"][s_]["L"] - res["axes"]["x"]["L_uniform"])
    gy = np.exp(res["axes"]["y"]["sigma_sweep"][s_]["L"] - res["axes"]["y"]["L_uniform"])
    gm[f"sigma_{s_}"] = dict(width=float(gx), height=float(gy), area=float(gx * gy))
res["geomean_factor_vs_uniform"] = gm
print(json.dumps(gm, indent=1))
json.dump(res, open(out_f, "w"), indent=1)
print("saved", out_f)
