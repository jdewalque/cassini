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
            _TERRAIN_CACHE[map_id] = synthetic_terrain(size_px=2400)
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
    confirm_pass: bool = False
    seed: int = 1
    min_distance_m: float = 500.0
    use_radio: bool = True             # False: drone without SDR (GNSS clock only)      # never closer than this to the spoofer ESTIMATE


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
        self.home = tuple(sc.home) if sc.home else (0.25 * W, 0.80 * H)
        self.spoofer_xy = tuple(sc.spoofer) if sc.spoofer else (0.68 * W, 0.33 * H)
        cap = sc.capture_radius_m or 3500.0 * k
        sp = SpooferConfig(*self.spoofer_xy, capture_radius_m=cap,
                           drag_speed_mps=2.5 * k, drag_heading_deg=230.0)
        self.world = World(T, WorldConfig(home=self.home, spoofer=sp, seed=sc.seed,
                                          wind_mps=(2.5 * k ** 0.5, -1.0 * k ** 0.5)))
        dcfg = DroneConfig(res=T.res, cruise_alt=120.0 * k ** 0.6,
                           cruise_speed=12.0 * k ** 0.6, standoff_m=150.0 * k,
                           target_m=50.0 * k, max_locate_s=600.0 * k ** 0.4, use_map_matching=sc.use_map_matching,
                           naive_gps=sc.naive_gps, confirm_pass=sc.confirm_pass,
                           safety_m=float(sc.min_distance_m), use_radio=sc.use_radio)
        # the drone gets the reference map and its home, nothing else
        self.drone = Drone(self.world.reference, self.home, dcfg)
        self.k = k
        self.hist = {"t": [], "true": [], "gnss": [], "err_pos": [], "err_spoof": [], "err_gnss": []}
        self.lock = threading.Lock()
        self.done = False
        self.last_frame = None
        self.closest_m = float("inf")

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
            self.closest_m = min(self.closest_m, math.hypot(tx - self.spoofer_xy[0], ty - self.spoofer_xy[1]))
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
        if self.hist["true"]:
            tr = np.asarray(self.hist["true"])
            out["closest_approach_m"] = float(np.min(np.hypot(tr[:, 0] - self.spoofer_xy[0],
                                                              tr[:, 1] - self.spoofer_xy[1])))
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
                             "naive_gps": self.sc.naive_gps, "confirm_pass": self.sc.confirm_pass,
                             "min_distance_m": self.sc.min_distance_m,
                             "use_radio": self.sc.use_radio},
                "truth": {"x": w.x, "y": w.y, "alt": w.alt, "heading": w.heading,
                          "closest_m": (self.closest_m if self.closest_m < 1e9 else None),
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
                    "circles": [self._circle_json(c) for c in d.circles],
                    "cur_circle": (self._circle_json(d.cur) if d.phase == "LOCATE" and d.mode == "circle" else None),
                    "hop_to": (list(map(float, d.hop_to)) if d.phase == "LOCATE" and d.mode == "hop"
                               and d.hop_to is not None else None),
                    "report": d.report,
                    "safety": d.cfg.safety_m,
                    "narration": self._narration(),
                    "mosaic_version": d.vision.version,
                    "cmd_note": d.last_cmd.note,
                },
                "events": d.events[since_event:],
                "n_events": len(d.events),
                "chart": {"t": h["t"][::step], "err_pos": h["err_pos"][::step],
                          "err_spoof": h["err_spoof"][::step], "err_gnss": h["err_gnss"][::step]},
            }
        return snap

    def _circle_json(self, c):
        d = self.drone
        return {"n": c["n"], "x": float(c["c"][0]), "y": float(c["c"][1]), "r": c["r"],
                "clock": c["clock"]["b"] if c.get("clock") else None,
                "sdr": c["sdr"]["b"] if c.get("sdr") else None,
                "best": d._best_bearing(c) if (c.get("clock") or c.get("sdr")) else None}

    def _narration(self):
        """Plain-language caption of what the drone is doing (FR and EN)."""
        d = self.drone
        if self.sc.naive_gps:
            if d.phase in ("TAKEOFF",):
                return {"fr": "COMPARAISON : un drone ordinaire qui croit son GPS. Même mission, même leurreur.",
                        "en": "COMPARISON: an ordinary drone that trusts its GPS. Same mission, same spoofer."}
            return {"fr": "Drone ordinaire : il croit être sur la ligne bleue, car il suit son GPS leurré. "
                          "En réalité (pointillés blancs) il est emmené ailleurs : ses mesures et sa carte "
                          "sont fausses, il ne trouve ni le leurreur ni sa maison.",
                    "en": "Ordinary drone: it believes it is on the blue line because it follows its spoofed GPS. "
                          "In reality (white dashes) it is dragged elsewhere: its measurements and map are wrong, "
                          "it finds neither the spoofer nor home."}
        n = len(d.circles)
        if d.phase == "TAKEOFF":
            return {"fr": "Étapes 1-2 du rapport. Carte Copernicus en mémoire, décollage, navigation par l'image. "
                          "Le drone ne sait PAS où est le leurreur." + (" Étape 3 : leurrage détecté (GNSS ≠ image)."
                                                                       if d.spoofed else ""),
                    "en": "Report steps 1-2. Copernicus map on board, take-off, navigation by image. "
                          "The drone does NOT know where the spoofer is." + (" Step 3: spoofing detected (GNSS ≠ image)."
                                                                            if d.spoofed else "")}
        if d.phase == "LOCATE" and d.mode == "circle":
            step = "4" if d.cur["n"] == 1 else ("5" if d.cur["n"] == 2 else "6")
            return {"fr": f"Étape {step}. Cercle de mesure n°{d.cur['n']} (110 m de rayon, 1 min). La dérive d'horloge GNSS "
                          "oscille au rythme du tour : sa phase donne la DIRECTION du leurreur. La radio confirme.",
                    "en": f"Step {step}. Measurement circle #{d.cur['n']} (110 m radius, 1 min). The GNSS clock drift "
                          "oscillates once per lap: its phase gives the DIRECTION of the spoofer. The radio confirms."}
        if d.phase == "LOCATE":
            if n == 1:
                return {"fr": "Étape 5. Une direction ne suffit pas : déplacement de 1 à 2 km perpendiculairement "
                              "pour mesurer sous un autre angle.",
                        "en": "Step 5. One direction is not enough: moving 1-2 km perpendicular to it "
                              "to measure from another angle."}
            return {"fr": f"Étape 6. Les directions se croisent : position + ellipse (vert). Ellipse > 50 m, donc "
                          f"cercle n°{n + 1} plus près, mais à plus de 500 m de l'estimation (cercle jaune).",
                    "en": f"Step 6. The directions cross: position + ellipse (green). Ellipse > 50 m, so circle "
                          f"#{n + 1} closer, but more than 500 m from the estimate (yellow ring)."}
        if d.phase in ("RETURN", "LAND"):
            return {"fr": "Étape 7. Retour à la maison par l'image (toujours sans GPS) et rapport automatique "
                          "pour les autorités (panneau à droite).",
                    "en": "Step 7. Return home by image (still without GPS) and automatic report "
                          "for the authorities (right panel)."}
        if d.phase == "CONFIRM":
            return {"fr": "Option : survol de l'estimation pour photographier le leurreur.",
                    "en": "Option: overflight of the estimate to photograph the spoofer."}
        if d.phase == "DONE":
            if d.est is not None:
                a, b, _ = ellipse(d.est[1])
                return {"fr": f"Terminé. Leurreur estimé avec une ellipse de confiance à 95 % de {a:.0f} x {b:.0f} m. "
                              "Erreur réelle affichée à droite.",
                        "en": f"Done. Spoofer estimated with a 95 % confidence ellipse of {a:.0f} x {b:.0f} m. "
                              "True error shown on the right."}
            return {"fr": "Terminé, sans estimation.", "en": "Done, no estimate."}
        return {"fr": "", "en": ""}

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
