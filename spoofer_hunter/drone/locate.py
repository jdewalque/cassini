"""Onboard spoofer localisation.

Two independent estimators and their fusion:

* ``ClockRangeLocator`` uses only the GNSS receiver.  While spoofed, the
  receiver's clock bias equals the distance to the spoofer plus an unknown
  clock offset and drift (beta0 + beta1 * t), and its clock drift equals the
  range rate plus beta1.  The drone knows where it really is (vision), so the
  only unknowns are the spoofer position and the clock terms -> least
  squares.  Needs a curved path: on a straight line the problem is
  symmetric, which is why the planner flies arcs around the estimate.
* ``BearingLocator`` triangulates the SDR direction-of-arrival bearings.
* ``fuse`` combines them by information (inverse covariance) weighting.
"""
from __future__ import annotations

import math

import numpy as np


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def coverage_deg(xs, ys, s):
    """Angle (deg) spanned by the measurement points as seen from s. Small
    coverage = poor geometry: the estimate is not trustworthy yet."""
    a = np.degrees(np.arctan2(np.asarray(xs) - s[0], -(np.asarray(ys) - s[1]))) % 360
    a = np.sort(a)
    if a.size < 2:
        return 0.0
    gaps = np.diff(np.concatenate([a, [a[0] + 360]]))
    return float(360 - gaps.max())


class ClockRangeLocator:
    def __init__(self, sigma_bias=3.0, sigma_drift=0.25, dz=100.0):
        self.rows = []  # t, x, y, vx, vy, bias, drift, seg, pos_sigma
        self.sb = sigma_bias
        self.sd = sigma_drift
        self.dz = dz
        self.est = None

    def add(self, t, x, y, vx, vy, bias, drift, seg, pos_sigma):
        self.rows.append((t, x, y, vx, vy, bias, drift, seg, pos_sigma))

    @property
    def n(self):
        return len(self.rows)

    def _solve_from(self, s0, data, segs):
        t, x, y, vx, vy, b, dr, seg, ps = data
        nseg = len(segs)
        seg_i = np.searchsorted(segs, seg)
        tm = np.array([t[seg_i == k].mean() for k in range(nseg)])
        tl = t - tm[seg_i]
        # unknowns: sx, sy, then per segment (b0, b1, b2)
        p = np.zeros(2 + 3 * nseg)
        p[:2] = s0
        for k in range(nseg):
            m = seg_i == k
            r0 = np.sqrt((x[m] - s0[0]) ** 2 + (y[m] - s0[1]) ** 2 + self.dz ** 2)
            p[2 + 3 * k] = np.mean(b[m] - r0)
            p[3 + 3 * k] = np.mean(dr[m])
        wb = 1.0 / np.sqrt(self.sb ** 2 + ps ** 2)
        wd = 1.0 / self.sd
        N = len(t)
        for it in range(25):
            dx, dy = x - p[0], y - p[1]
            r = np.sqrt(dx * dx + dy * dy + self.dz ** 2)
            b0 = p[2 + 3 * seg_i]
            b1 = p[3 + 3 * seg_i]
            b2 = p[4 + 3 * seg_i]
            rdot = (dx * vx + dy * vy) / r
            res_b = (b - (r + b0 + b1 * tl + b2 * tl * tl)) * wb
            res_d = (dr - (rdot + b1 + 2 * b2 * tl)) * wd
            J = np.zeros((2 * N, len(p)))
            J[:N, 0] = -dx / r * wb
            J[:N, 1] = -dy / r * wb
            # d rdot / d sx = -vx/r + (dx*vx+dy*vy) dx / r^3
            J[N:, 0] = (-vx / r + (dx * vx + dy * vy) * dx / r ** 3) * wd
            J[N:, 1] = (-vy / r + (dx * vx + dy * vy) * dy / r ** 3) * wd
            rows = np.arange(N)
            J[rows, 2 + 3 * seg_i] = wb
            J[rows, 3 + 3 * seg_i] = tl * wb
            J[rows, 4 + 3 * seg_i] = tl * tl * wb
            J[N + rows, 3 + 3 * seg_i] = wd
            J[N + rows, 4 + 3 * seg_i] = 2 * tl * wd
            res = np.concatenate([res_b, res_d])
            # Huber-like robust weights
            a = np.abs(res)
            hw = np.where(a > 3, 3 / np.maximum(a, 1e-9), 1.0)
            Jw = J * hw[:, None]
            lam = 1e-6 * np.eye(len(p))
            try:
                step = np.linalg.solve(Jw.T @ Jw + lam, Jw.T @ (res * hw))
            except np.linalg.LinAlgError:
                return None
            p += step
            if np.hypot(step[0], step[1]) < 1e-3:
                break
        dx, dy = x - p[0], y - p[1]
        r = np.sqrt(dx * dx + dy * dy + self.dz ** 2)
        cost = float((res ** 2).sum())
        dof = max(1, 2 * N - len(p))
        try:
            cov = np.linalg.inv(J.T @ J + lam)[:2, :2] * max(1.0, cost / dof)
        except np.linalg.LinAlgError:
            return None
        return p[:2].copy(), cov, cost

    def solve(self, guesses):
        if self.n < 25:
            return None
        data = [np.array(c, float) for c in zip(*self.rows)]
        segs = np.unique(data[7])
        # discard segments too short to estimate their own clock
        keep = np.isin(data[7], [s for s in segs if (data[7] == s).sum() >= 15])
        if keep.sum() < 25:
            return None
        data = [d[keep] for d in data]
        segs = np.unique(data[7])
        best = None
        for g in guesses:
            out = self._solve_from(np.array(g, float), data, segs)
            if out is not None and (best is None or out[2] < best[2]):
                best = out
        if best is None or not np.all(np.isfinite(best[1])):
            return None
        if coverage_deg(data[1], data[2], best[0]) < 8.0:
            return None
        # floor: drone position error and clock random walk do not average out
        ps = float(np.median(data[8]))
        cov = best[1] + np.eye(2) * (ps ** 2 + 2.0 ** 2)
        # systematic floor across the line of sight: about 1 deg of residual
        # heading / velocity bias does not average out over the circles
        los = best[0] - np.array([data[1].mean(), data[2].mean()])
        D = float(np.hypot(*los))
        if D > 1:
            n = np.array([los[1], -los[0]]) / D
            cov = cov + np.outer(n, n) * (D * math.radians(1.0)) ** 2
        self.est = (best[0], cov)
        return self.est


class BearingLocator:
    def __init__(self, sigma_deg=6.0):
        self.rows = []  # x, y, bearing_world_deg, sigma_deg
        self.sig = sigma_deg
        self.est = None

    def add(self, x, y, b, sigma=None):
        self.rows.append((x, y, b, sigma or self.sig))

    @property
    def n(self):
        return len(self.rows)

    def spread_deg(self):
        if self.est is None or self.n < 2:
            return 0.0
        a = np.array([math.degrees(math.atan2(r[0] - self.est[0][0], -(r[1] - self.est[0][1])))
                      for r in self.rows])
        a = np.sort(a % 360)
        gaps = np.diff(np.concatenate([a, [a[0] + 360]]))
        return float(360 - gaps.max())

    def solve(self):
        if self.n < 8:
            return None
        R = np.array(self.rows)
        x, y, b = R[:, 0], R[:, 1], np.radians(R[:, 2])
        # triangulation needs a baseline: bearings from (almost) one point
        # only give a direction, not a position
        if np.hypot(np.ptp(x), np.ptp(y)) < 60.0:
            return None
        # pseudo-linear first guess: n . s = n . p, n perpendicular to bearing
        n = np.stack([np.cos(b), np.sin(b)], 1)
        rhs = n[:, 0] * x + n[:, 1] * y
        try:
            s, *_ = np.linalg.lstsq(n, rhs, rcond=None)
        except np.linalg.LinAlgError:
            return None
        sig = np.radians(R[:, 3])
        for _ in range(20):
            dx, dy = s[0] - x, s[1] - y
            d2 = np.maximum(dx * dx + dy * dy, 1.0)
            pred = np.arctan2(dx, -dy)
            res = np.radians(_wrap(np.degrees(b - pred))) / sig
            a = np.abs(res)
            w = np.where(a > 2.5, 2.5 / np.maximum(a, 1e-9), 1.0)
            # gradient of atan2(dx, -dy) w.r.t. the spoofer position
            J = np.stack([-dy / d2, dx / d2], 1) / sig[:, None]
            Jw = J * w[:, None]
            try:
                step = np.linalg.solve(Jw.T @ Jw + 1e-9 * np.eye(2), Jw.T @ (res * w))
            except np.linalg.LinAlgError:
                return None
            s = s + step
            if np.hypot(*step) < 1e-3:
                break
        dx, dy = s[0] - x, s[1] - y
        d2 = np.maximum(dx * dx + dy * dy, 1.0)
        J = np.stack([-dy / d2, dx / d2], 1) / sig[:, None]
        res = np.radians(_wrap(np.degrees(b - np.arctan2(dx, -dy)))) / sig
        chi = float(np.mean(np.minimum(res ** 2, 9)))
        try:
            cov = np.linalg.inv(J.T @ J + 1e-9 * np.eye(2)) * max(1.0, chi)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(s)):
            return None
        # a solution sitting on our own track is the classic degenerate case
        # of bearings taken along a straight line: reject it
        if np.sqrt(d2.min()) < 80.0 or coverage_deg(x, y, s) < 15.0:
            return None
        # most bearings must actually point at the solution (else a false
        # intersection, e.g. behind the drone)
        if np.mean(np.abs(res) < 3) < 0.7:
            return None
        # systematic floor: compass bias (~2 deg) does not average out
        dmean = float(np.mean(np.sqrt(d2)))
        cov = cov + np.eye(2) * (dmean * math.radians(2.0)) ** 2
        self.est = (s, cov)
        return self.est


def fuse(a, b):
    """Information-weighted fusion of two (mean, cov) estimates."""
    if a is None:
        return b
    if b is None:
        return a
    Ia, Ib = np.linalg.inv(a[1]), np.linalg.inv(b[1])
    d = a[0] - b[0]
    C = np.linalg.inv(Ia + Ib)
    mean = C @ (Ia @ a[0] + Ib @ b[0])
    # if they disagree, at least one is wrong: say so through the uncertainty
    # instead of trusting whichever looks sharper
    m = float(d @ np.linalg.inv(a[1] + b[1]) @ d)
    if m > 12:
        C = C + np.outer(d, d) / 4
    return mean, C


def ellipse(cov, k=2.4477):
    """95 % ellipse: semi-axes (m) and orientation (deg, from x axis)."""
    w, v = np.linalg.eigh(cov)
    w = np.maximum(w, 1e-9)
    ang = math.degrees(math.atan2(v[1, 1], v[0, 1]))
    return float(k * math.sqrt(w[1])), float(k * math.sqrt(w[0])), ang
