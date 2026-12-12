"""Separable, exactly invertible image warps for object detection.

A warp is a pair of monotone maps u' = Fx(u), v' = Fy(v) of the normalised image axes onto the
normalised axes of a fixed network canvas (W_out x H_out). Because the two maps are separable and
monotone, an axis-aligned box maps to an axis-aligned box: labels are transferred exactly and
predicted boxes are mapped back to the camera image exactly (no approximation).

Each map is stored as a piecewise-constant density over equal bins of the source axis; the warp is
applied as two banded resampling operators (area-weighted where the warp shrinks, bilinear where
it enlarges), i.e. out = Ry @ img @ Rx^T.

Warps provided
--------------
  uniform     stretch to the canvas (no foveation; only removes the letterbox padding)
  optimal     the proposed Scale-Optimal Warp: maximises the class-balanced mean log scale of the
              training objects under a native-resolution cap and a minimum-resolution floor
  kde         density prior in the spirit of FOVEA (Thavamani et al., ICCV 2021): magnification
              proportional to a size-adaptive kernel density of the training boxes, rescaled to the
              same magnification range as the optimal warp
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------------------------
# 1-D resampling operator
# --------------------------------------------------------------------------------------------


def _taps(n_src, n_dst, inv):
    """Banded resampling weights from n_src source pixels to n_dst target pixels.

    inv(t) maps normalised target coordinates (0..1) to normalised source coordinates (monotone).
    Returns (idx, w) of shape (n_dst, K): out[k] = sum_t w[k, t] * src[idx[k, t]].
    """
    edges = inv(np.arange(n_dst + 1) / n_dst) * n_src  # preimage of every target pixel, source px
    a, b = edges[:-1], edges[1:]
    c, width = (a + b) / 2, np.maximum(b - a, 1.0)  # width < 1 px -> unit box = bilinear interpolation
    lo, hi = c - width / 2, c + width / 2
    K = int(np.ceil(width.max())) + 2
    i0 = np.floor(lo).astype(np.int64)
    idx = i0[:, None] + np.arange(K)[None, :]
    ov = np.clip(np.minimum(hi[:, None], idx + 1) - np.maximum(lo[:, None], idx), 0, None)
    idx = np.clip(idx, 0, n_src - 1)  # outside the image: replicate the border pixel
    w = ov / np.maximum(ov.sum(1, keepdims=True), 1e-12)
    return idx.astype(np.int64), w.astype(np.float32)


class SepWarp:
    """Separable monotone warp from a camera image of any size onto a fixed (out_w x out_h) canvas."""

    def __init__(self, px, py, out_w, out_h, name="warp", meta=None):
        px, py = np.asarray(px, np.float64), np.asarray(py, np.float64)
        assert (px > 0).all() and (py > 0).all(), "densities must be positive (the warp must be invertible)"
        self.px, self.py = px / px.sum(), py / py.sum()
        self.out_w, self.out_h, self.name, self.meta = int(out_w), int(out_h), name, dict(meta or {})
        self.gx, self.gy = np.linspace(0, 1, len(px) + 1), np.linspace(0, 1, len(py) + 1)
        self.cx = np.concatenate([[0.0], np.cumsum(self.px)])
        self.cy = np.concatenate([[0.0], np.cumsum(self.py)])
        self.cx[-1] = self.cy[-1] = 1.0
        self._ops = {}

    # ---- coordinate maps (normalised) ----------------------------------------------------------
    def fx(self, u):
        return np.interp(u, self.gx, self.cx)

    def fy(self, v):
        return np.interp(v, self.gy, self.cy)

    def ix(self, u):
        return np.interp(u, self.cx, self.gx)

    def iy(self, v):
        return np.interp(v, self.cy, self.gy)

    # ---- local magnification (canvas pixels per source pixel) -----------------------------------
    def mag_x(self, u, W):
        j = np.clip((np.asarray(u) * len(self.px)).astype(int), 0, len(self.px) - 1)
        return self.px[j] * len(self.px) * self.out_w / W

    def mag_y(self, v, H):
        j = np.clip((np.asarray(v) * len(self.py)).astype(int), 0, len(self.py) - 1)
        return self.py[j] * len(self.py) * self.out_h / H

    # ---- boxes ------------------------------------------------------------------------------------
    def boxes_to_canvas(self, b, W, H):
        """(n, 4) x1 y1 x2 y2 in source pixels -> canvas pixels."""
        b = np.asarray(b, np.float64).reshape(-1, 4)
        return np.stack([self.fx(b[:, 0] / W) * self.out_w, self.fy(b[:, 1] / H) * self.out_h,
                         self.fx(b[:, 2] / W) * self.out_w, self.fy(b[:, 3] / H) * self.out_h], 1)

    def boxes_to_source(self, b, W, H):
        """(n, 4) x1 y1 x2 y2 in canvas pixels -> source pixels (exact inverse of boxes_to_canvas)."""
        b = np.asarray(b, np.float64).reshape(-1, 4)
        u = np.clip(b[:, [0, 2]] / self.out_w, 0, 1)
        v = np.clip(b[:, [1, 3]] / self.out_h, 0, 1)
        return np.stack([self.ix(u[:, 0]) * W, self.iy(v[:, 0]) * H, self.ix(u[:, 1]) * W, self.iy(v[:, 1]) * H], 1)

    # ---- images -----------------------------------------------------------------------------------
    def operators(self, W, H):
        key = (int(W), int(H))
        if key not in self._ops:
            self._ops[key] = (_taps(W, self.out_w, self.ix), _taps(H, self.out_h, self.iy))
        return self._ops[key]

    def sparse_operators(self, W, H):
        """The same operators as CSR matrices (out_w x W, out_h x H), or None without scipy."""
        key = ("csr", int(W), int(H))
        if key not in self._ops:
            try:
                import scipy.sparse as sps
            except ImportError:
                return None
            (ix, wx), (iy, wy) = self.operators(W, H)
            Rx = sps.csr_matrix((wx.ravel(), (np.repeat(np.arange(self.out_w), ix.shape[1]), ix.ravel())), shape=(self.out_w, W))
            Ry = sps.csr_matrix((wy.ravel(), (np.repeat(np.arange(self.out_h), iy.shape[1]), iy.ravel())), shape=(self.out_h, H))
            self._ops[key] = (Rx, Ry)
        return self._ops[key]

    def apply(self, im):
        """Warp an H x W (x C) uint8 / float image onto the canvas (out_h x out_w (x C)), same dtype."""
        H, W = im.shape[:2]
        x = im.astype(np.float32)
        C = x.shape[2] if x.ndim == 3 else 1
        sp = self.sparse_operators(W, H)
        if sp is not None:  # out = Ry @ img @ Rx^T with banded sparse matrices (fast path)
            Rx, Ry = sp
            t = (Ry @ x.reshape(H, W * C)).reshape(self.out_h, W, C).transpose(1, 0, 2).reshape(W, self.out_h * C)
            x = (Rx @ t).reshape(self.out_w, self.out_h, C).transpose(1, 0, 2)
            x = x if im.ndim == 3 else x[..., 0]
        else:  # same operators by gathering the taps
            (ix, wx), (iy, wy) = self.operators(W, H)
            ex = (None, slice(None), slice(None)) + ((None,) if x.ndim == 3 else ())
            x = (x[:, ix] * wx[ex]).sum(2)  # (H, out_w, K[, C]) -> (H, out_w[, C])
            ey = (slice(None), slice(None), None) + ((None,) if x.ndim == 3 else ())
            x = (x[iy] * wy[ey]).sum(1)  # (out_h, K, out_w[, C]) -> (out_h, out_w[, C])
        if im.dtype == np.uint8:
            return np.ascontiguousarray(np.clip(np.rint(x), 0, 255).astype(np.uint8))
        return np.ascontiguousarray(x.astype(im.dtype))

    def torch_apply(self, x):
        """GPU path: x is a (B, C, H, W) float tensor of camera images of one size -> (B, C, out_h, out_w), in x's dtype
        (FP16 runs the two products on the tensor cores; the operators are assembled in FP32 and rounded once)."""
        import torch

        H, W = x.shape[-2:]
        (ix, wx), (iy, wy) = self.operators(W, H)
        key = ("t", x.device, x.dtype, W, H)
        if key not in self._ops:
            f32 = torch.float32
            Rx = torch.zeros(self.out_w, W, dtype=f32, device=x.device)
            Ry = torch.zeros(self.out_h, H, dtype=f32, device=x.device)
            Rx.index_put_((torch.arange(self.out_w).repeat_interleave(ix.shape[1]).to(x.device), torch.from_numpy(ix.ravel()).to(x.device)),
                          torch.from_numpy(wx.ravel()).to(x.device, f32), accumulate=True)
            Ry.index_put_((torch.arange(self.out_h).repeat_interleave(iy.shape[1]).to(x.device), torch.from_numpy(iy.ravel()).to(x.device)),
                          torch.from_numpy(wy.ravel()).to(x.device, f32), accumulate=True)
            self._ops[key] = (Rx.to(x.dtype), Ry.to(x.dtype))
        Rx, Ry = self._ops[key]
        return Ry @ x @ Rx.T

    # ---- a displaced horizon ------------------------------------------------------------------------
    def shifted_y(self, dy, H):
        """Copy whose vertical profile follows a horizon displaced by dy source pixels (+ = lower in the image): the density is
        moved by dy, extended at the image borders and renormalised, so the canvas still shows exactly the whole image."""
        n = len(self.py)
        c = np.arange(n) + 0.5
        q = np.interp(c - float(dy) / float(H) * n, c, self.py)
        return SepWarp(self.px, q, self.out_w, self.out_h, name=f"{self.name}{float(dy):+.0f}", meta=self.meta)

    # ---- persistence --------------------------------------------------------------------------------
    def to_json(self):
        return dict(name=self.name, out_w=self.out_w, out_h=self.out_h, px=self.px.tolist(), py=self.py.tolist(), meta=self.meta)

    @classmethod
    def from_json(cls, d):
        return cls(d["px"], d["py"], d["out_w"], d["out_h"], d.get("name", "warp"), d.get("meta"))

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_json()))

    @classmethod
    def load(cls, path):
        return cls.from_json(json.loads(Path(path).read_text()))


# --------------------------------------------------------------------------------------------
# warp design (training labels only)
# --------------------------------------------------------------------------------------------


def _coverage(lo, hi, nbins):
    """Dense (n, nbins) matrix: overlap (in bin units) of normalised intervals [lo, hi] with each bin."""
    e = np.linspace(0, 1, nbins + 1)
    return np.clip(np.minimum(hi[:, None], e[None, 1:]) - np.maximum(lo[:, None], e[None, :-1]), 0, None) * nbins


def _project(p, lo, hi):
    """KL (information) projection onto {lo <= q <= hi, sum q = 1}: q = clip(lam * p, lo, hi), lam by bisection."""
    p = np.maximum(np.asarray(p, np.float64), 1e-300)
    n = len(p)
    assert n * lo <= 1 + 1e-9 <= n * hi + 2e-9, f"infeasible bounds: {n} bins in [{lo}, {hi}]"
    a, b = np.log(lo / p.max()) - 1, np.log(hi / p.min()) + 1  # sum(clip) <= 1 at a, >= 1 at b
    for _ in range(200):
        m = (a + b) / 2
        if np.clip(np.exp(m) * p, lo, hi).sum() > 1:
            b = m
        else:
            a = m
    q = np.clip(np.exp((a + b) / 2) * p, lo, hi)
    return q / q.sum()


def _smooth(p, sigma_bins):
    if sigma_bins <= 0:
        return p
    r = int(np.ceil(3 * sigma_bins))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_bins) ** 2)
    k /= k.sum()
    q = np.convolve(np.pad(p, r, mode="edge"), k, mode="valid")
    return q / q.sum()


def optimal_density(lo_n, hi_n, weight, nbins, p_lo, p_hi, iters=400, smooth_bins=2.0):
    """Maximise sum_i weight_i * log(extent_i(p)) over densities p on nbins bins with p_lo <= p <= p_hi, sum p = 1.

    extent_i(p) = sum_j cov_ij p_j is the (normalised) warped extent of object i. The objective is concave; the
    multiplicative (EM-type) update p_j <- p_j * sum_i w_i cov_ij / extent_i, followed by projection onto the box
    constraints, increases it monotonically in the unconstrained case and converges in a few hundred steps.
    """
    C = _coverage(lo_n, hi_n, nbins)
    keep = C.sum(1) > 0
    C, w = C[keep], weight[keep] / weight[keep].sum()
    p = np.full(nbins, 1.0 / nbins)
    hist = []
    for _ in range(iters):
        ext = C @ p
        g = (w / np.maximum(ext, 1e-12)) @ C
        p = _project(p * g, p_lo, p_hi)
        hist.append(float(w @ np.log(np.maximum(C @ p, 1e-12))))
    p = _project(_smooth(p, smooth_bins), p_lo, p_hi)
    return p, hist


def kde_density(center_n, size_n, nbins, bandwidth=1.0):
    """Size-adaptive Gaussian KDE of the box centres (each box contributes a unit-mass kernel of std bandwidth*size)."""
    e = (np.arange(nbins) + 0.5) / nbins
    s = np.maximum(bandwidth * size_n, 0.5 / nbins)
    d = np.exp(-0.5 * ((e[None, :] - center_n[:, None]) / s[:, None]) ** 2) / s[:, None]
    return d.sum(0) / len(center_n)


def design_warps(objects, sizes, out_w, out_h, nbins_x=621, nbins_y=375, mag_max=1.0, mag_min_frac=0.5,
                 class_balanced=True, smooth=6.0):
    """Design the warps from training labels only.

    objects: list of (cls, x1, y1, x2, y2, W, H) in source pixels (training split).
    sizes  : typical source image size (W, H) used to express the magnification limits in pixels.
    mag_max: native-resolution cap (canvas px per source px; 1.0 = never enlarge beyond the sensor).
    mag_min_frac: floor as a fraction of the uniform (stretch) magnification.
    Returns dict name -> SepWarp.
    """
    o = np.asarray(objects, np.float64)
    cls, x1, y1, x2, y2, W, H = (o[:, k] for k in range(7))
    W0, H0 = sizes
    # class balance: every class carries the same total weight (mAP averages classes)
    if class_balanced:
        cnt = {c: (cls == c).sum() for c in np.unique(cls)}
        wt = np.array([1.0 / cnt[c] for c in cls])
    else:
        wt = np.ones(len(cls))
    # horizontal flips are a training augmentation -> the horizontal warp must be mirror-symmetric
    u1, u2 = x1 / W, x2 / W
    ulo, uhi = np.concatenate([u1, 1 - u2]), np.concatenate([u2, 1 - u1])
    wtx = np.concatenate([wt, wt]) / 2
    v1, v2 = y1 / H, y2 / H

    def limits(n, out, src):
        uni = 1.0 / n  # uniform density per bin; magnification of the uniform stretch = out / src
        m_uni = out / src
        return mag_min_frac * uni, min(mag_max / m_uni, 50.0) * uni, m_uni

    plx, phx, mux = limits(nbins_x, out_w, W0)
    ply, phy, muy = limits(nbins_y, out_h, H0)
    px, hx = optimal_density(ulo, uhi, wtx, nbins_x, plx, phx, smooth_bins=smooth)
    px = (px + px[::-1]) / 2
    py, hy = optimal_density(v1, v2, wt, nbins_y, ply, phy, smooth_bins=smooth)
    meta = dict(mag_uniform_x=mux, mag_uniform_y=muy, mag_max=mag_max, mag_min_frac=mag_min_frac, class_balanced=class_balanced,
                objective_x=hx[-1], objective_y=hy[-1], objective_x_start=hx[0], objective_y_start=hy[0])
    warps = dict(uniform=SepWarp(np.ones(nbins_x), np.ones(nbins_y), out_w, out_h, "uniform", dict(mag_uniform_x=mux, mag_uniform_y=muy)),
                 optimal=SepWarp(px, py, out_w, out_h, "optimal", meta),
                 optimal_y=SepWarp(np.ones(nbins_x), py, out_w, out_h, "optimal_y", meta))
    # FOVEA-style density prior, same magnification range as the optimal warp
    cxn, cyn = np.concatenate([(u1 + u2) / 2, 1 - (u1 + u2) / 2]), (v1 + v2) / 2
    kx = kde_density(cxn, np.concatenate([u2 - u1, u2 - u1]), nbins_x)
    ky = kde_density(cyn, v2 - v1, nbins_y)
    kpx = _project(kx, plx, phx)  # magnification proportional to the density, within the same limits
    kpx = (kpx + kpx[::-1]) / 2
    kpy = _project(ky, ply, phy)
    warps["kde"] = SepWarp(kpx, kpy, out_w, out_h, "kde", dict(meta, note="FOVEA-style size-adaptive KDE prior, range-matched"))
    return warps
