"""Figures 1-5 of the revised manuscript, redrawn in one style (print, light background).

Palette (validated with the dataviz validator, light mode, all pairs): SOW #2a78d6, letterbox host #eb6834, density warp
#1baf7a; other detectors neutral grey with direct labels. Every legend sits outside the data area. Seed means +- SD are
plotted wherever three seeds exist.
Fig. 1 keeps the style of the experiment notebook's canvas figure (fig03_canvas): a white grid drawn on the camera image
before resampling, thin boxes in the notebook's class colours (car #2a78d6, pedestrian #eb6834, cyclist #1baf7a), bold
panel titles and no legend.
All figure text is set in Times New Roman, the typeface of the manuscript body. Every figure is drawn at the width at which
the manuscript places it (column 3.0 in, full page 6.5 in) and saved without a tight bounding box, so all text prints at
the 9 pt of the body text. check_layout() reports overlapping or clipped text.
usage: python make_figures.py SCRATCH GITHUB_DIR OUT_DIR [FIGURES, e.g. 1 or 1,3]
"""
import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

S, G, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(G / "sow"))
import sepwarp  # noqa: E402

SOW, HOST, KDE, GREY, INK, INK2, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "Times New Roman", "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 9,
    "ytick.labelsize": 9, "legend.fontsize": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 600, "pdf.fonttype": 42,
    "axes.titleweight": "normal", "axes.titlelocation": "left", "axes.titlepad": 4,
})
RES = S / "res12" / "PS_YOLO_KITTI"
TAB = RES / "tables" / "3class_chen_s640_e60_sow"
META = json.load(open(S / "rp3" / "work" / "data" / "3class" / "all" / "meta.json"))
SPLIT = json.load(open(G / "splits" / "kitti_chen_split.json"))
WJ = json.load(open(G / "warps" / "kitti_warps.json"))
WARPS = {k: sepwarp.SepWarp.from_json(v) for k, v in WJ.items()}
W0, H0 = 1242.0, 375.0
CW, CH = 640, 224
LB = CW / W0  # letterbox scale


PT = 9                    # manuscript body text size (pt); every figure text uses it
COL_IN, PAGE_IN = 3.0, 6.5  # widths at which the manuscript places column and full-width figures


def check_layout(fig, name, markers=()):
    """Print text that overlaps other text or a marker, or that falls outside the figure."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    hidden = set()                                   # tick labels of ticks outside the view limits are never drawn
    for ax in fig.axes:
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = min(lim), max(lim)
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                if not (lo - 1e-9 <= tk.get_loc() <= hi + 1e-9):
                    hidden.update({id(tk.label1), id(tk.label2)})
    texts = [t for t in fig.findobj(matplotlib.text.Text)
             if t.get_visible() and t.get_text().strip() and t.figure is fig and id(t) not in hidden]
    boxes = [(t, t.get_window_extent(r)) for t in texts]
    issues = []
    for t, bb in boxes:
        if bb.x0 < -0.5 or bb.y0 < -0.5 or bb.x1 > W + 0.5 or bb.y1 > H + 0.5:
            issues.append(f"clipped: {t.get_text()!r}")
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            (t1, b1), (t2, b2) = boxes[i], boxes[j]
            if b1.overlaps(b2) and min(b1.x1, b2.x1) - max(b1.x0, b2.x0) > 0.5 and min(b1.y1, b2.y1) - max(b1.y0, b2.y0) > 0.5:
                issues.append(f"overlap: {t1.get_text()!r} / {t2.get_text()!r}")
    for ax, x, y, rad_pt in markers:
        px, py = ax.transData.transform((x, y))
        rad = rad_pt * fig.dpi / 72
        for t, bb in boxes:
            if bb.x0 < px + rad and bb.x1 > px - rad and bb.y0 < py + rad and bb.y1 > py - rad:
                issues.append(f"text on marker at ({x:.3g}, {y:.3g}): {t.get_text()!r}")
    print(f"[{name}] layout check:", "OK" if not issues else "")
    for m in issues:
        print("   ", m)
    return issues


def save(fig, name, markers=()):
    check_layout(fig, name, markers)
    fig.savefig(OUT / f"{name}.png", dpi=600, facecolor="white")  # no tight bbox: the PNG keeps the placed width
    w, h = fig.get_size_inches()
    plt.close(fig)
    print("saved", name, f"({w:.2f} x {h:.2f} in)")


def panel_title(ax, letter, text):
    ax.set_title(f"({letter}) {text}", loc="left", fontsize=PT, color=INK)


# ------------------------------------------------------------------------------------------------------------------
# Fig. 1  network input with the letterbox and with SOW (single column)
# ------------------------------------------------------------------------------------------------------------------
def fig1():
    """The notebook's canvas figure, redrawn at its printed width (3.0 in) with 9 pt text."""
    BODY_PT, WIDTH_IN = 9, 3.0                       # manuscript body text size; width at which the figure is placed
    BODY_FONT = "Times New Roman"                    # typeface of the manuscript body text
    NB_CLASS = {0: "#2a78d6", 1: "#eb6834", 2: "#1baf7a"}  # car, pedestrian, cyclist (notebook CLASS_COLOR)
    tr = SPLIT["train"]

    def n_small_vru(sid):                            # notebook rule: most pedestrians/cyclists under 24 px after letterboxing
        g = 640 / max(META[sid]["w"], META[sid]["h"])
        return sum(1 for o in META[sid]["obj"] if o[0] in (1, 2) and (o[4] - o[2]) * g < 24)
    best = max(tr, key=n_small_vru)
    m = META[best]
    im = np.asarray(Image.open(S / "rp3" / "work" / "data" / "3class" / "all" / "images" / f"{best}.jpg").convert("RGB")).copy()
    H, W = im.shape[:2]
    for x in np.linspace(0, W - 1, 13):              # regular grid on the camera image (white, 1 px), as in the notebook
        im[:, int(x)] = 255
    for y in np.linspace(0, H - 1, 9):
        im[int(y), :] = 255
    g = CW / max(W, H)                               # letterbox: area resize, grey (114) padding top and bottom
    r = np.asarray(Image.fromarray(im).resize((int(round(W * g)), int(round(H * g))), Image.BOX))
    top = (CH - r.shape[0]) // 2
    canvas_lb = np.full((CH, CW, 3), 114, np.uint8)
    canvas_lb[top:top + r.shape[0], :r.shape[1]] = r[:, :CW]
    sow = WARPS["optimal"]
    canvas_sow = np.clip(np.rint(sow.apply(im.astype(np.float32))), 0, 255).astype(np.uint8)
    boxes = np.array([o[1:5] for o in m["obj"]], float)
    cls = [int(o[0]) for o in m["obj"]]
    panels = ((canvas_lb, boxes * g + np.array([0, top, 0, top]), "(a) letterbox, as fed to the baselines"),
              (canvas_sow, sow.boxes_to_canvas(boxes, W, H), "(b) SOW canvas, same size and network"))
    # layout in inches, so that the saved PNG is exactly WIDTH_IN wide and 9 pt prints as 9 pt
    img_h = WIDTH_IN * CH / CW
    title_h, gap = 0.20, 0.05
    fig_h = 2 * (title_h + img_h) + gap
    fig = plt.figure(figsize=(WIDTH_IN, fig_h))
    y = fig_h
    for img, bb, title in panels:
        y -= title_h
        fig.text(0.0, (y + 0.05) / fig_h, title, fontsize=BODY_PT, fontweight="bold", family=BODY_FONT, color="black",
                 ha="left", va="baseline")
        y -= img_h
        ax = fig.add_axes((0.0, y / fig_h, 1.0, img_h / fig_h))
        ax.imshow(img, interpolation="bilinear", aspect="auto")
        for (x1, y1, x2, y2), c in zip(bb, cls):
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=NB_CLASS[c], lw=0.6))
        ax.set_xlim(-0.5, CW - 0.5), ax.set_ylim(CH - 0.5, -0.5)
        ax.axis("off")
        y -= gap
    check_layout(fig, "fig1_sow_canvas")
    fig.savefig(OUT / "fig1_sow_canvas.png", dpi=600, facecolor="white")   # no tight bbox: keep the 3.0 in width
    plt.close(fig)
    print("saved fig1_sow_canvas", f"({WIDTH_IN} x {fig_h:.2f} in)")
    return best


# ------------------------------------------------------------------------------------------------------------------
# Fig. 2  geometry and warp design (full width)
# ------------------------------------------------------------------------------------------------------------------
def fig2():
    law = pd.read_csv(TAB / "scale_law_fit.csv")
    rows = [(int(o[0]), o[2], o[4]) for s in SPLIT["train"] for o in META[s]["obj"]]
    yb = np.array([r[2] for r in rows])
    h = np.array([r[2] - r[1] for r in rows])
    fig, ax = plt.subplots(1, 4, figsize=(PAGE_IN, 2.55), layout="constrained",
                           gridspec_kw=dict(width_ratios=[1.1, 0.95, 1.0, 1.0]))
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.06)
    # (a) scale law
    a = ax[0]
    a.scatter(yb, h, s=1.2, c="#b9b8b3", lw=0, alpha=0.55, rasterized=True)
    styles = {"Car": "-", "Pedestrian": "--", "Cyclist": ":"}
    xs = np.linspace(172, 375, 50)
    short = {"Car": ("Car", -12), "Pedestrian": ("Ped.", 10), "Cyclist": ("Cyc.", -2)}
    for r in law.itertuples():
        a.plot(xs, r.kappa * (xs - r.y_horizon), styles[r.cls], color=INK, lw=0.9)
        yend = r.kappa * (375 - r.y_horizon)
        a.text(380, yend + short[r.cls][1], short[r.cls][0], fontsize=PT, color=INK, va="center", ha="left")
    a.set_xlim(165, 440), a.set_ylim(0, 255)
    a.set_xticks([200, 300]), a.set_yticks([0, 100, 200])
    a.set_xlabel("box bottom $y_b$ (px)"), a.set_ylabel("box height $h$ (px)")
    panel_title(a, "a", "Scale law")
    # (b) vertical magnification against the image row
    v = np.linspace(0, 1, 1500)
    rows_px = v * H0
    b = ax[1]
    b.axhline(171.6, color=GREY, lw=0.6, ls=(0, (1, 1.5)))
    b.text(0.625, 171.6 + 5, "horizon", ha="left", va="top", fontsize=PT, color=INK2)  # below the line, clear of the curves
    b.plot(np.full_like(v, LB), rows_px, color=HOST, lw=1.1, ls=(0, (1.2, 1.2)), label="letterbox")
    b.plot(np.full_like(v, CH / H0), rows_px, color=GREY, lw=1.0, ls="--", label="uniform stretch")
    b.plot(WARPS["kde"].mag_y(v, H0), rows_px, color=KDE, lw=1.2, label="density warp")
    b.plot(WARPS["optimal"].mag_y(v, H0), rows_px, color=SOW, lw=1.6, label="SOW")
    b.set_ylim(H0, 0), b.set_xlim(0.25, 1.05)
    b.set_xticks([0.5, 1.0]), b.set_yticks([0, 100, 200, 300])
    b.set_xlabel("magnification"), b.set_ylabel("image row (px)")
    panel_title(b, "b", "Rows")
    # (c) horizontal magnification against the image column
    u = np.linspace(0, 1, 2500)
    c = ax[2]
    c.plot(u * W0, np.full_like(u, LB), color=HOST, lw=1.1, ls=(0, (1.2, 1.2)))
    c.plot(u * W0, WARPS["kde"].mag_x(u, W0), color=KDE, lw=1.2)
    c.plot(u * W0, WARPS["optimal"].mag_x(u, W0), color=SOW, lw=1.6)
    c.set_xlim(0, W0), c.set_ylim(0.2, 1.08)
    c.set_xticks([0, 600, 1200]), c.set_yticks([0.4, 0.6, 0.8, 1.0])
    c.set_xlabel("image column (px)"), c.set_ylabel("magnification")
    panel_title(c, "c", "Columns")
    # (d) height at the network input of the training pedestrians and cyclists
    d = ax[3]
    vr = [(s, o) for s in SPLIT["train"] for o in META[s]["obj"] if o[0] in (1, 2)]
    hb = np.array([o[4] - o[2] for _, o in vr]) * LB
    bx = np.array([o[1:5] for _, o in vr], float)
    hs = np.array([WARPS["optimal"].boxes_to_canvas(bx[i:i + 1], META[s]["w"], META[s]["h"])[0] for i, (s, _) in enumerate(vr)])
    hs = hs[:, 3] - hs[:, 1]
    bins = np.geomspace(3, 250, 34)
    d.hist(hb, bins=bins, histtype="stepfilled", color=HOST, alpha=0.18, lw=0)
    d.hist(hb, bins=bins, histtype="step", color=HOST, lw=1.1)
    d.hist(hs, bins=bins, histtype="stepfilled", color=SOW, alpha=0.18, lw=0)
    d.hist(hs, bins=bins, histtype="step", color=SOW, lw=1.3)
    d.axvline(16, color=INK2, lw=0.7, ls="--")
    d.text(16 * 1.1, 0.98, "16 px", ha="left", va="top", fontsize=PT, color=INK2, transform=d.get_xaxis_transform())
    d.set_xscale("log")
    d.set_xlim(3, 250)
    d.set_xticks([10, 100]), d.set_xticklabels(["10", "100"])
    d.set_ylim(0, d.get_ylim()[1] * 1.12)
    d.set_xlabel("input height (px)"), d.set_ylabel("number of objects")
    panel_title(d, "d", "VRU height")
    hdl, lab = b.get_legend_handles_labels()
    fig.legend(hdl, lab, loc="outside lower center", ncol=4, handlelength=2.2, columnspacing=1.6)
    save(fig, "fig2_geometry_and_warp")


# ------------------------------------------------------------------------------------------------------------------
# Fig. 3  recall against object height at the validation-chosen threshold (full width, short)
# ------------------------------------------------------------------------------------------------------------------
def fig3():
    R = {k: json.load(open(S / "rev" / "boot_test" / f"run_{r}.json")) for k, r in (("host", "yolo26s-s0"), ("sow", "sow-yolo26s-s0"))}
    fig, ax = plt.subplots(1, 2, figsize=(PAGE_IN, 2.35), sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.04)
    for a, key, t, l in ((ax[0], "vehicle", "Cars", "a"), (ax[1], "vru", "Pedestrians and cyclists", "b")):
        for k, col, lab, lw in (("host", HOST, "YOLO26-s (letterbox)", 1.2), ("sow", SOW, "SOW-YOLO26-s", 1.6)):
            hr = R[k]["val"]["height_recall"][f"{key}_valthr"]
            a.plot(hr["h"], hr["recall"], color=col, lw=lw, marker="o", ms=2.8, label=lab)
        a.set_xscale("log")
        a.set_xlim(9, 300)
        a.set_xticks([10, 20, 50, 100, 200]), a.set_xticklabels(["10", "20", "50", "100", "200"])
        a.set_xlabel("object height in the camera image (px)")
        panel_title(a, l, t)
    ax[0].set_ylabel("recall")
    ax[0].set_ylim(0, 1.02)
    h_, l_ = ax[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="outside lower center", ncol=2, handlelength=2.0, columnspacing=2.0)
    save(fig, "fig3_recall_by_height")


# ------------------------------------------------------------------------------------------------------------------
# Fig. 4  accuracy against compute (full width); seed means +- SD for the three-seed models
# ------------------------------------------------------------------------------------------------------------------
def fig4():
    t1 = pd.read_csv(TAB / "table1_main_results.csv")
    t13 = pd.read_csv(TAB / "table13_accuracy_vs_compute.csv")
    runs = {Path(f).stem[4:]: json.load(open(f)) for f in glob.glob(str(S / "rev" / "boot_test" / "run_*.json"))}
    ms = lambda names: (np.mean([runs[n]["mAP"] for n in names]), np.std([runs[n]["mAP"] for n in names], ddof=1) if len(names) > 1 else 0)
    pts = []  # (label, gpu_ms, gflops, mean, sd, kind)
    gpu = dict(zip(t1.Model, t1["GPU b32 (ms/img)"]))
    gfl = dict(zip(t1.Model, t1.GFLOPs))
    pts.append(("SOW-YOLO26-s", gpu["SOW-YOLO26-s (ours)"], gfl["SOW-YOLO26-s (ours)"], *ms([f"sow-yolo26s-s{i}" for i in range(3)]), "sow"))
    pts.append(("YOLO26-s", gpu["YOLO26-s"], gfl["YOLO26-s"], *ms([f"yolo26s-s{i}" for i in range(3)]), "host"))
    for lab, r in (("YOLO11-s", "yolo11s-s0"), ("YOLOv9-s", "yolov9s-s0"), ("YOLOv8-s", "yolov8s-s0"), ("YOLO12-s", "yolo12s-s0"),
                   ("YOLOv10-s", "yolov10s-s0")):
        pts.append((lab, gpu[lab], gfl[lab], runs[r]["mAP"], 0, "other"))
    pts.append(("YOLO26-s + P2", gpu["YOLO26-s + P2 head"], gfl["YOLO26-s + P2 head"], runs["p2pan-yolo26s-s0"]["mAP"], 0, "extra"))
    g13 = dict(zip(t13.Model, t13["GPU b32 (ms/img)"]))
    f13 = dict(zip(t13.Model, t13.GFLOPs))
    pts.append(("YOLO26-s @960", g13["YOLO26-s @960"], f13["YOLO26-s @960"], runs["yolo26s-960-s0"]["mAP"], 0, "host960"))
    pts.append(("SOW-YOLO26-s @960", g13["SOW-YOLO26-s @960"], f13["SOW-YOLO26-s @960"], runs["sow-yolo26s-960-s0"]["mAP"], 0, "sow960"))
    style = dict(sow=dict(c=SOW, m="o", fill=True, s=4.6), host=dict(c=HOST, m="o", fill=True, s=4.6),
                 other=dict(c=GREY, m="o", fill=True, s=3.4), extra=dict(c=GREY, m="s", fill=False, s=3.8),
                 host960=dict(c=HOST, m="D", fill=False, s=4.0), sow960=dict(c=SOW, m="D", fill=False, s=4.0))
    # label offsets (points, ha) chosen so that no label covers a marker or another label; checked by check_layout()
    off = {
        0: {"SOW-YOLO26-s": (6, 0), "YOLO26-s": (6, 0), "YOLO11-s": (-6, 3, "right"), "YOLOv9-s": (6, 2), "YOLOv8-s": (-6, -4, "right"),
            "YOLO12-s": (6, -5), "YOLOv10-s": (6, 0), "YOLO26-s + P2": (6, 5), "YOLO26-s @960": (-7, 0, "right"),
            "SOW-YOLO26-s @960": (-7, 0, "right")},
        1: {"SOW-YOLO26-s": (6, 0), "YOLO26-s": (6, 0), "YOLO11-s": (-6, 3, "right"), "YOLOv9-s": (3, -10), "YOLOv8-s": (6, 3),
            "YOLO12-s": (-6, -4, "right"), "YOLOv10-s": (6, 0), "YOLO26-s + P2": (6, 6), "YOLO26-s @960": (-7, 0, "right"),
            "SOW-YOLO26-s @960": (-7, 0, "right")},
    }
    fig, ax = plt.subplots(1, 2, figsize=(PAGE_IN, 3.05), sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.04)
    markers = []
    for k, (a, xi, xl, t) in enumerate(((ax[0], 1, "GPU time per image (ms)", "Throughput (T4, FP16, batch 32)"),
                                        (ax[1], 2, "GFLOPs at the deployed tensor", "Compute"))):
        for p in pts:
            st = style[p[5]]
            x, y, sd = p[xi], p[3], p[4]
            if sd:
                a.errorbar(x, y, yerr=sd, fmt="none", ecolor=st["c"], elinewidth=0.8, capsize=1.8, zorder=2)
            a.plot(x, y, st["m"], ms=st["s"], mfc=st["c"] if st["fill"] else "white", mec=st["c"], mew=1.0, zorder=3)
            markers.append((a, x, y, st["s"] / 2 + 0.5))
            o = off[k][p[0]]
            a.annotate(p[0], (x, y), xytext=o[:2], textcoords="offset points", fontsize=PT, color=INK if p[5] in ("sow", "host") else INK2,
                       ha=o[2] if len(o) > 2 else "left", va="center")
        a.set_xlabel(xl)
        panel_title(a, "ab"[k], t)
    ax[0].set_xlim(0.45, 3.55), ax[1].set_xlim(3.4, 17.2)
    ax[0].set_ylabel("test mAP50-95")
    ax[0].set_ylim(0.322, 0.434)
    hs = [plt.Line2D([], [], ls="", marker="o", ms=4.6, mfc=SOW, mec=SOW, label="SOW (3 seeds)"),
          plt.Line2D([], [], ls="", marker="o", ms=4.6, mfc=HOST, mec=HOST, label="letterbox host (3 seeds)"),
          plt.Line2D([], [], ls="", marker="o", ms=3.4, mfc=GREY, mec=GREY, label="other detectors (1 seed)"),
          plt.Line2D([], [], ls="", marker="s", ms=3.8, mfc="white", mec=GREY, label="P2 head (1 seed)"),
          plt.Line2D([], [], ls="", marker="D", ms=4.0, mfc="white", mec=INK2, label="960-px input (1 seed)")]
    fig.legend(handles=hs, loc="outside lower center", ncol=3, handletextpad=0.3, columnspacing=1.4)
    save(fig, "fig4_accuracy_compute", markers)


# ------------------------------------------------------------------------------------------------------------------
# Fig. 5  per-drive gains on Argoverse-HD (single column)
# ------------------------------------------------------------------------------------------------------------------
def fig5():
    R = {Path(f).stem[9:]: json.load(open(f)) for f in glob.glob(str(S / "rev" / "argo_test" / "argo_run_*.json"))}
    pd_ = lambda m: np.mean([R[f"{m}-s{i}"]["per_drive"] for i in range(3)], 0) * 100
    g_lb = pd_("sow-yolo26s") - pd_("yolo26s")
    g_kde = pd_("sow-yolo26s") - pd_("kde-yolo26s")
    o = np.argsort(g_lb)
    x = np.arange(len(o)) + 1
    fig, a = plt.subplots(figsize=(COL_IN, 2.45), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02)
    a.axhline(0, color=INK2, lw=0.6)
    a.bar(x, g_lb[o], width=0.72, color=SOW, label="SOW − letterbox host", zorder=2)
    a.plot(x, g_kde[o], "D", ms=3.2, mfc="white", mec=KDE, mew=1.1, label="SOW − density warp", zorder=3)
    a.set_xlim(0.3, len(o) + 0.7)
    a.set_xticks([1, 6, 12, 18, 24])
    a.set_xlabel("drive, sorted by gain over the letterbox")
    a.set_ylabel("AP gain (points)")
    a.grid(axis="x", visible=False)
    h_, l_ = a.get_legend_handles_labels()
    fig.legend([h_[1], h_[0]], [l_[1], l_[0]], loc="outside lower center", ncol=1, handlelength=1.4)
    save(fig, "fig5_gain_per_drive")
    return dict(positive_vs_lb=int((g_lb > 0).sum()), positive_vs_kde=int((g_kde > 0).sum()), min_lb=float(g_lb.min()),
                max_lb=float(g_lb.max()))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    todo = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else {"1", "2", "3", "4", "5"}
    if "1" in todo:
        print("fig1 frame:", fig1())
    if "2" in todo:
        fig2()
    if "3" in todo:
        fig3()
    if "4" in todo:
        fig4()
    if "5" in todo:
        print("fig5:", fig5())
