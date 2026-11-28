"""Connects the world and the drone, keeps history, scores the result."""
from __future__ import annotations

import io
import math
import os
import threading
import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .drone.brain import Drone, DroneConfig
from .drone.locate import ellipse
from .world.spoofer import SpooferConfig
from .world.terrain import MapError, Terrain, load_map, synthetic_terrain
from .world.world import World, WorldConfig

MAPS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "maps")

_TERRAIN_CACHE: dict = {}


def get_terrain(map_id: str) -> Terrain:
    if map_id not in _TERRAIN_CACHE:
        if map_id == "synthetic":
            _TERRAIN_CACHE[map_id] = synthetic_terrain()
        else:
            _TERRAIN_CACHE[map_id] = load_map(os.path.join(MAPS_DIR, map_id))
    return _TERRAIN_CACHE[map_id]


@dataclass
class Scenario:
    map_id: str = "synthetic"
    home: tuple | None = None          # metres; None = default for the map
    spoofer: tuple | None = None
    capture_radius_m: float | None = None
    use_map_matching: bool = True
    naive_gps: bool = False
    confirm_pass: bool = True
    seed: int = 1


def scale_for(res: float) -> float:
    """Synthetic map is 2 m/px. On coarser maps everything scales up."""
    return max(1.0, res / 2.0)


class Simulation:
    DT = 1.0

    def __init__(self, sc: Scenario):
        self.sc = sc
        self.terrain = get_terrain(sc.map_id)
        T = self.terrain
        W, H = T.size_m
        k = scale_for(T.res)
        self.home = tuple(sc.home) if sc.home else (0.22 * W, 0.78 * H)
        self.spoofer_xy = tuple(sc.spoofer) if sc.spoofer else (0.72 * W, 0.33 * H)
        cap = sc.capture_radius_m or 900.0 * k
        sp = SpooferConfig(*self.spoofer_xy, capture_radius_m=cap,
                           drag_speed_mps=2.5 * k, drag_heading_deg=230.0)
        self.world = World(T, WorldConfig(home=self.home, spoofer=sp, seed=sc.seed,
                                          wind_mps=(2.5 * k ** 0.5, -1.0 * k ** 0.5)))
        dcfg = DroneConfig(res=T.res, cruise_alt=120.0 * k ** 0.6,
                           cruise_speed=12.0 * k ** 0.6, standoff_m=150.0 * k,
                           target_m=20.0 * k, use_map_matching=sc.use_map_matching,
                           naive_gps=sc.naive_gps, confirm_pass=sc.confirm_pass)
        # the drone gets the reference map and its home, nothing else
        self.drone = Drone(self.world.reference, self.home, dcfg)
        self.k = k
        self.hist = {"t": [], "true": [], "gnss": [], "err_pos": [], "err_spoof": [], "err_gnss": []}
        self.lock = threading.Lock()
        self.done = False
        self.last_frame = None

    def step(self):
        if self.done:
            return
        w, d = self.world, self.drone
        s = w.sense()
        tx, ty = w.x, w.y          # truth at the time of the measurement
        cmd = d.step(s, self.DT)
        w.apply(cmd, self.DT)
        with self.lock:
            h = self.hist
            h["t"].append(s.t)
            h["true"].append((tx, ty))
            h["gnss"].append((s.gnss.x, s.gnss.y) if s.gnss else None)
            h["err_pos"].append(math.hypot(d.kf.x[0] - tx, d.kf.x[1] - ty))
            h["err_gnss"].append(math.hypot(s.gnss.x - tx, s.gnss.y - ty) if s.gnss else None)
            h["err_spoof"].append(math.hypot(d.est[0][0] - self.spoofer_xy[0], d.est[0][1] - self.spoofer_xy[1])
                                  if d.est is not None else None)
            self.last_frame = s.frame
        if d.phase == "DONE" or w.t > 3600 or w.battery <= 0:
            self.done = True

    def run_headless(self, max_steps=5000):
        for _ in range(max_steps):
            self.step()
            if self.done:
                break
        return self.summary()

    def summary(self):
        d, w = self.drone, self.world
        out = {"time_s": w.t, "phase": d.phase,
               "landing_error_m": math.hypot(w.x - self.home[0], w.y - self.home[1]),
               "max_nav_error_m": max(self.hist["err_pos"]) if self.hist["err_pos"] else None,
               "mean_nav_error_m": float(np.mean(self.hist["err_pos"])) if self.hist["err_pos"] else None,
               "loop_closures": len(d.loops)}
        if d.est is not None:
            a, b, _ = ellipse(d.est[1])
            out["spoofer_error_m"] = math.hypot(d.est[0][0] - self.spoofer_xy[0], d.est[0][1] - self.spoofer_xy[1])
            out["spoofer_ellipse_95_m"] = (round(a, 1), round(b, 1))
        for name, e in (("gnss_only", d.est_gnss), ("radio_only", d.est_radio)):
            if e is not None:
                out[f"{name}_error_m"] = math.hypot(e[0][0] - self.spoofer_xy[0], e[0][1] - self.spoofer_xy[1])
        return out

    # ------------------------------------------------------------- dashboard
    def snapshot(self, since_event=0):
        d, w, T = self.drone, self.world, self.terrain

        def ell(e):
            if e is None:
                return None
            a, b, ang = ellipse(e[1])
            return {"x": float(e[0][0]), "y": float(e[0][1]), "a": a, "b": b, "ang": ang}

        with self.lock:
            h = self.hist
            step = max(1, len(h["t"]) // 1500)
            snap = {
                "t": w.t,
                "done": self.done,
                "map": {"id": self.sc.map_id, "name": T.name, "res": T.res,
                        "w": T.size_m[0], "h": T.size_m[1], "geo": T.geo, "notes": T.notes},
                "scenario": {"home": self.home, "spoofer": self.spoofer_xy,
                             "capture_radius": w.cfg.spoofer.capture_radius_m,
                             "use_map_matching": self.sc.use_map_matching,
                             "naive_gps": self.sc.naive_gps, "confirm_pass": self.sc.confirm_pass},
                "truth": {"x": w.x, "y": w.y, "alt": w.alt, "heading": w.heading,
                          "captured": w.gnss.captured,
                          "route": h["true"][::step] + h["true"][-1:]},
                "gnss_trail": [g for g in h["gnss"][-240::2] if g is not None],
                "drone": {
                    "x": float(d.kf.x[0]), "y": float(d.kf.x[1]), "sigma": d.kf.sigma,
                    "phase": d.phase, "battery": max(0.0, w.battery),
                    "route": [p for p in d.poses[::step]] + d.poses[-1:],
                    "spoofed": d.spoofed, "gnss": d.gnss_xy, "gnss_err": d.gnss_err,
                    "bearing": d.last_bearing_world, "rssi": d.last_rssi,
                    "match": {k: (float(v) if isinstance(v, (float, np.floating)) else v)
                              for k, v in d.match.items()},
                    "vo_ok": d.vo_ok,
                    "loops": [(d.poses[a], d.poses[b]) for a, b in d.loops if a < len(d.poses)][-60:],
                    "n_loops": len(d.loops),
                    "keyframes": len(d.vision.keyframes),
                    "frames": len(d.frames),
                    "clock_samples": d.clock.n, "bearings": d.bear.n,
                    "est": ell(d.est), "est_gnss": ell(d.est_gnss), "est_radio": ell(d.est_radio),
                    "orbit": ({"x": float(d.orbit_c[0]), "y": float(d.orbit_c[1]), "r": d.orbit_r}
                              if d.orbit_c is not None and d.phase == "LOCATE" else None),
                    "has_confirm": d.confirm_photo is not None,
                    "mosaic_version": d.vision.version,
                    "cmd_note": d.last_cmd.note,
                },
                "events": d.events[since_event:],
                "n_events": len(d.events),
                "chart": {"t": h["t"][::step], "err_pos": h["err_pos"][::step],
                          "err_spoof": h["err_spoof"][::step], "err_gnss": h["err_gnss"][::step]},
            }
        return snap

    def map_png(self):
        return _png(Image.fromarray(self.terrain.rgb))

    def mosaic_png(self):
        v = self.drone.vision
        wgt = v.mos_w
        img = np.where(wgt > 1e-3, v.mos_sum / np.maximum(wgt, 1e-3), 0)
        a = np.clip(wgt * 2.5, 0, 1)
        rgba = np.zeros(img.shape + (4,), np.uint8)
        g = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        rgba[..., 0] = g
        rgba[..., 1] = g
        rgba[..., 2] = g
        rgba[..., 3] = (a * 255).astype(np.uint8)
        return _png(Image.fromarray(rgba, "RGBA"))

    def frame_png(self):
        f = self.last_frame
        if f is None:
            f = np.full((96, 96), 0.5, np.float32)
        im = Image.fromarray((np.clip(f, 0, 1) * 255).astype(np.uint8)).resize((192, 192), Image.NEAREST)
        return _png(im)

    def confirm_png(self):
        f = self.drone.confirm_photo
        if f is None:
            return None
        im = Image.fromarray((np.clip(f, 0, 1) * 255).astype(np.uint8)).resize((192, 192), Image.NEAREST)
        return _png(im)


def _png(im):
    b = io.BytesIO()
    im.save(b, "PNG", compress_level=1)
    return b.getvalue()
