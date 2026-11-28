"""Small image toolbox (numpy only): bilinear sampling, rotation,
normalised cross-correlation and phase correlation.

Used by the world (to render camera frames) and by the drone (to align
frames).  Pure maths, no knowledge of either side.
"""
from __future__ import annotations

import numpy as np


def bilinear(img: np.ndarray, xs: np.ndarray, ys: np.ndarray, fill=np.nan) -> np.ndarray:
    """Sample ``img`` at float pixel coordinates (xs = column, ys = row)."""
    h, w = img.shape[:2]
    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    fx = (xs - x0).astype(np.float32)
    fy = (ys - y0).astype(np.float32)
    valid = (x0 >= 0) & (y0 >= 0) & (x0 < w - 1) & (y0 < h - 1)
    x0 = np.clip(x0, 0, w - 2)
    y0 = np.clip(y0, 0, h - 2)
    if img.ndim == 3:
        fx, fy, valid = fx[..., None], fy[..., None], valid[..., None]
    a = img[y0, x0]
    b = img[y0, x0 + 1]
    c = img[y0 + 1, x0]
    d = img[y0 + 1, x0 + 1]
    out = (a * (1 - fx) * (1 - fy) + b * fx * (1 - fy)
           + c * (1 - fx) * fy + d * fx * fy)
    return np.where(valid, out, fill).astype(np.float32)


def centered_grid(n: int):
    u = np.arange(n, dtype=np.float32) - (n - 1) / 2.0
    return np.meshgrid(u, u)  # (U columns, V rows)


def rotate_sample(img: np.ndarray, cx: float, cy: float, heading_deg: float,
                  n: int, scale: float = 1.0, fill=np.nan) -> np.ndarray:
    """Extract an n x n patch centred on (cx, cy) whose "up" points to
    ``heading_deg`` (clockwise from north/up).  heading 0 = north-up patch."""
    U, V = centered_grid(n)
    h = np.radians(heading_deg)
    c, s = np.cos(h), np.sin(h)
    xs = cx + (U * c - V * s) * scale
    ys = cy + (U * s + V * c) * scale
    return bilinear(img, xs, ys, fill)


def _box_sum(a: np.ndarray, kh: int, kw: int) -> np.ndarray:
    s = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return s[kh:, kw:] - s[:-kh, kw:] - s[kh:, :-kw] + s[:-kh, :-kw]


def ncc(window: np.ndarray, tmpl: np.ndarray) -> np.ndarray:
    """Normalised cross-correlation of ``tmpl`` over every valid position of
    ``window``.  Result shape (H-h+1, W-w+1), values in [-1, 1]."""
    th, tw = tmpl.shape
    t = tmpl - tmpl.mean()
    tn = np.sqrt((t * t).sum()) + 1e-9
    W = window.astype(np.float64)
    shape = W.shape
    F = np.fft.rfft2(W)
    T = np.fft.rfft2(t[::-1, ::-1], s=shape)
    corr = np.fft.irfft2(F * T, s=shape)[th - 1:, tw - 1:]
    s1 = _box_sum(W, th, tw)
    s2 = _box_sum(W * W, th, tw)
    var = np.maximum(s2 - s1 * s1 / (th * tw), 1e-9)
    return corr / (np.sqrt(var) * tn)


def subpixel_peak(surf: np.ndarray, i: int, j: int):
    """Parabolic refinement of an integer peak."""
    def para(m, c, p):
        d = m - 2 * c + p
        return 0.0 if abs(d) < 1e-12 else 0.5 * (m - p) / d
    di = dj = 0.0
    if 0 < i < surf.shape[0] - 1:
        di = para(surf[i - 1, j], surf[i, j], surf[i + 1, j])
    if 0 < j < surf.shape[1] - 1:
        dj = para(surf[i, j - 1], surf[i, j], surf[i, j + 1])
    return i + float(np.clip(di, -0.5, 0.5)), j + float(np.clip(dj, -0.5, 0.5))


def peak_and_ratio(surf: np.ndarray, excl: int = 4):
    """Best peak, its value, and the best value outside a small exclusion
    zone (used to reject ambiguous matches)."""
    k = int(np.argmax(surf))
    i, j = divmod(k, surf.shape[1])
    best = float(surf[i, j])
    m = surf.copy()
    m[max(0, i - excl):i + excl + 1, max(0, j - excl):j + excl + 1] = -np.inf
    second = float(m.max()) if np.isfinite(m).any() else -1.0
    return i, j, best, second


_HANN = {}


def _hann(n):
    if n not in _HANN:
        w = np.hanning(n)
        _HANN[n] = np.outer(w, w)
    return _HANN[n]


def phase_correlation(a: np.ndarray, b: np.ndarray, prior=None, radius=None):
    """Return (dx, dy, best, second) such that b(x) ~= a(x - d).
    With ``prior`` (expected d) and ``radius``, only peaks near the expected
    shift are considered (an IMU / motion prior, as in real visual odometry):
    it removes the aliases of repetitive textures such as plough lines."""
    n = a.shape[0]
    w = _hann(n)
    A = np.fft.fft2((a - a.mean()) * w)
    B = np.fft.fft2((b - b.mean()) * w)
    R = B * np.conj(A)
    R /= np.abs(R) + 1e-9
    r = np.real(np.fft.ifft2(R))
    r = np.fft.fftshift(r)
    if prior is not None:
        c = n // 2
        yy, xx = np.mgrid[0:n, 0:n]
        far = (xx - c - prior[0]) ** 2 + (yy - c - prior[1]) ** 2 > radius ** 2
        r = np.where(far, -1.0, r)
    i, j, best, second = peak_and_ratio(r, excl=3)
    fi, fj = subpixel_peak(r, i, j)
    c = n // 2
    return fj - c, fi - c, best, second
