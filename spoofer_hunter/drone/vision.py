"""Onboard vision: where am I, using only the camera and the stored map.

Three tools, from short-term to long-term:

1. Visual odometry: two successive frames, rotated north-up with the
   compass, are aligned by phase correlation -> displacement between photos.
   Chaining those displacements gives a route, but it drifts slowly.
2. Map matching: the current frame is searched in the Copernicus map around
   the predicted position (normalised cross-correlation) -> absolute fix.
3. Loop closure: when the drone comes back over a place it already
   photographed, the new frame is aligned with the old keyframe -> the route
   is closed and the accumulated drift is removed.

Every frame is also painted, at its estimated position, into a mosaic: the
drone's own up-to-date map of where it flew (it shows what the satellite map
did not, e.g. the spoofer's van).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..imaging import ncc, peak_and_ratio, phase_correlation, rotate_sample, subpixel_peak


@dataclass
class Keyframe:
    idx: int          # index in the route (pose list)
    t: float
    crop: np.ndarray


class VisualNav:
    def __init__(self, ref_map: np.ndarray, res: float, frame_px: int):
        self.map = ref_map
        self.res = res
        self.n = frame_px
        self.c = int(frame_px / math.sqrt(2)) // 2 * 2   # largest square inside the rotated frame
        self.prev = None
        self.keyframes: list[Keyframe] = []
        self.last_kf_xy = None
        # mosaic accumulators (same grid as the map)
        h, w = ref_map.shape
        self.mos_sum = np.zeros((h, w), np.float32)
        self.mos_w = np.zeros((h, w), np.float32)
        self.version = 0
        yy, xx = np.mgrid[0:frame_px, 0:frame_px] - (frame_px - 1) / 2
        r = np.sqrt(xx ** 2 + yy ** 2) / (frame_px / 2)
        self.feather = np.clip((1.0 - r) * 4, 0, 1).astype(np.float32)

    # ----------------------------------------------------------- frames
    def north_up(self, frame: np.ndarray, heading_deg: float) -> np.ndarray:
        """Rotate the body-frame image so that north is up.
        Body pixel (u, v) <- world offset rotated by -heading."""
        n = self.n
        ctr = (n - 1) / 2
        return rotate_sample(frame, ctr, ctr, -heading_deg, n, 1.0, fill=np.nan)

    def crop(self, nu: np.ndarray) -> np.ndarray:
        n, c = self.n, self.c
        o = (n - c) // 2
        return np.nan_to_num(nu[o:o + c, o:o + c], nan=0.5)

    # ----------------------------------------------------------- odometry
    def odometry(self, crop: np.ndarray, expected_motion=None, radius_m=12.0):
        """Displacement (m) since the previous frame, plus a quality score.
        ``expected_motion`` (m) comes from the previous velocity / command."""
        prev, self.prev = self.prev, crop
        if prev is None:
            return None
        if expected_motion is not None:
            prior = (-expected_motion[0] / self.res, -expected_motion[1] / self.res)
            rad = max(3.0, radius_m / self.res)
            dx, dy, best, second = phase_correlation(prev, crop, prior, rad)
            if best < 0.05 or best < 1.1 * second:
                return None
        else:
            dx, dy, best, second = phase_correlation(prev, crop)
            if best < 0.06 or best < 1.6 * second:
                return None
        # b(x) = a(x - d) with d = -(motion): the ground moves opposite to us
        return -dx * self.res, -dy * self.res, best

    # ----------------------------------------------------------- map matching
    def map_match(self, crop: np.ndarray, x: float, y: float, sigma_m: float):
        res = self.res
        c = self.c
        r = int(np.clip(3 * sigma_m / res + 6, 10, 240))
        px, py = x / res, y / res
        x0 = int(round(px - (c - 1) / 2)) - r
        y0 = int(round(py - (c - 1) / 2)) - r
        h, w = self.map.shape
        x1, y1 = min(w, x0 + c + 2 * r), min(h, y0 + c + 2 * r)
        x0, y0 = max(0, x0), max(0, y0)
        if x1 - x0 < c + 4 or y1 - y0 < c + 4:
            return None          # outside the map we carry
        win = self.map[y0:y1, x0:x1]
        surf = ncc(win, crop)
        i, j, best, second = peak_and_ratio(surf, excl=5)
        if best < 0.45 or best - second < 0.08:
            return {"ok": False, "score": best}
        fi, fj = subpixel_peak(surf, i, j)
        mx = (x0 + fj + (c - 1) / 2) * res
        my = (y0 + fi + (c - 1) / 2) * res
        return {"ok": True, "x": mx, "y": my, "score": best, "margin": best - second}

    # ----------------------------------------------------------- loop closure
    def maybe_keyframe(self, idx, t, x, y, crop):
        spacing = 0.35 * self.c * self.res
        if self.last_kf_xy is None or math.hypot(x - self.last_kf_xy[0], y - self.last_kf_xy[1]) > spacing:
            self.keyframes.append(Keyframe(idx, t, crop.copy()))
            self.last_kf_xy = (x, y)

    def loop_closure(self, crop, x, y, t, poses, min_age_s=60.0):
        """Find an old keyframe under us and measure our position from it."""
        best = None
        lim = 0.3 * self.c * self.res
        for kf in self.keyframes:
            if t - kf.t < min_age_s:
                continue
            kx, ky = poses[kf.idx]
            d = math.hypot(kx - x, ky - y)
            if d < lim and (best is None or d < best[0]):
                best = (d, kf)
        if best is None:
            return None
        kf = best[1]
        dx, dy, q, second = phase_correlation(kf.crop, crop)
        if q < 0.08 or q < 1.8 * second:
            return None
        kx, ky = poses[kf.idx]
        return {"x": kx - dx * self.res, "y": ky - dy * self.res, "kf_idx": kf.idx, "quality": q}

    # ----------------------------------------------------------- mosaic
    def paint(self, nu: np.ndarray, x: float, y: float):
        n = self.n
        px = int(round(x / self.res - (n - 1) / 2))
        py = int(round(y / self.res - (n - 1) / 2))
        h, w = self.mos_sum.shape
        x0, y0 = max(px, 0), max(py, 0)
        x1, y1 = min(px + n, w), min(py + n, h)
        if x1 <= x0 or y1 <= y0:
            return
        sub = nu[y0 - py:y1 - py, x0 - px:x1 - px]
        f = self.feather[y0 - py:y1 - py, x0 - px:x1 - px]
        ok = np.isfinite(sub)
        wgt = np.where(ok, f, 0)
        self.mos_sum[y0:y1, x0:x1] += np.where(ok, sub, 0) * wgt
        self.mos_w[y0:y1, x0:x1] += wgt
        self.version += 1

    def repaint(self, frames, poses):
        self.mos_sum[:] = 0
        self.mos_w[:] = 0
        for idx, nu in frames:
            self.paint(nu, *poses[idx])
