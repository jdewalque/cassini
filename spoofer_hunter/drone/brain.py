"""The onboard software, in one loop: sense -> estimate -> decide -> command.

It only sees ``interface.Sensors`` and the reference map it was loaded with
before take-off.  It never sees the true position of the drone or of the
spoofer (the simulator keeps those to score it).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..interface import Command, Sensors
from .locate import BearingLocator, ClockRangeLocator, ellipse, fuse
from .vision import VisualNav


@dataclass
class DroneConfig:
    res: float                       # map metres per pixel
    frame_px: int = 96
    cruise_alt: float = 120.0
    cruise_speed: float = 12.0
    standoff_m: float = 150.0        # never orbit closer than this
    target_m: float = 20.0           # stop when the 95 % ellipse is smaller
    max_locate_s: float = 600.0
    use_map_matching: bool = True
    naive_gps: bool = False          # an ordinary drone that trusts GNSS
    confirm_pass: bool = True        # overfly the estimate to photograph it
    assumed_eirp_dbm: float = 10.0


class Kalman2D:
    def __init__(self, x, y, sigma):
        self.x = np.array([x, y], float)
        self.P = np.eye(2) * sigma ** 2

    def predict(self, dx, dy, sigma):
        self.x += (dx, dy)
        self.P += np.eye(2) * sigma ** 2

    def update(self, z, sigma, gate=None):
        R = np.eye(2) * sigma ** 2
        S = self.P + R
        v = np.asarray(z, float) - self.x
        m2 = float(v @ np.linalg.solve(S, v))
        if gate is not None and m2 > gate ** 2:
            return False, m2
        K = self.P @ np.linalg.inv(S)
        self.x = self.x + K @ v
        self.P = (np.eye(2) - K) @ self.P
        return True, m2

    @property
    def sigma(self):
        return float(math.sqrt(max(np.trace(self.P) / 2, 0)))


class Drone:
    PHASES = ("TAKEOFF", "SEARCH", "LOCATE", "CONFIRM", "RETURN", "LAND", "DONE")

    def __init__(self, ref_map: np.ndarray, home_xy, cfg: DroneConfig):
        self.cfg = cfg
        h, w = ref_map.shape
        self.map_size = (w * cfg.res, h * cfg.res)
        self.home = np.array(home_xy, float)
        self.vision = VisualNav(ref_map, cfg.res, cfg.frame_px)
        self.kf = Kalman2D(*home_xy, sigma=2.0)
        self.phase = "TAKEOFF"
        self.t = 0.0
        self.poses = []                 # estimated route, one pose per frame
        self.frames = []                # (pose idx, north-up frame) for the mosaic
        self.anchor_idx = 0
        self.events = []
        self.loops = []                 # (idx_now, idx_old) for display
        self.vel = np.zeros(2)
        self.last_cmd = Command(0.0, 0.0, cfg.cruise_alt)
        # spoofing
        self.spoofed = False
        self.bad = 0
        self.good = 0
        self.seg = 0
        self.prev_bias = None
        self.gnss_xy = None
        self.gnss_err = 0.0
        self.detect_xy = None
        self.clock = ClockRangeLocator(dz=cfg.cruise_alt)
        self.bear = BearingLocator()
        self.recent_bearings = []
        self.est = None
        self.est_gnss = None
        self.est_radio = None
        self.last_solve = -1e9
        self._first_logged = False
        self.rejected = 0
        self.wind = np.zeros(2)
        # route planning
        self.orbit_c = None
        self.orbit_r = None
        self.orbit_dir = 1
        self.orbit_turned = 0.0
        self.prev_orbit_ang = None
        self.orbits_done = 0
        self.locate_t0 = None
        self.confirm_photo = None
        self.match = {"ok": False, "score": 0.0}
        self.vo_ok = False
        self.last_rssi = None
        self.last_bearing_world = None

    # ------------------------------------------------------------------ log
    def log(self, msg, kind="info"):
        self.events.append({"t": round(self.t, 1), "msg": msg, "kind": kind})

    # ------------------------------------------------------------------ main
    def step(self, s: Sensors, dt: float) -> Command:
        self.t = s.t
        cfg = self.cfg
        flying = s.altitude_m > 3.0
        nu = self.vision.north_up(s.frame, s.heading_deg)
        crop = self.vision.crop(nu)

        # ---- 1. visual odometry (prediction)
        # motion prior: commanded air velocity + estimated wind (like an IMU)
        hc = math.radians(s.heading_deg)
        prior = (s.airspeed_mps * np.array([math.sin(hc), -math.cos(hc)]) + self.wind) * dt
        vo = self.vision.odometry(crop, prior, radius_m=max(8.0, 4 * cfg.res)) if flying else None
        if vo is not None:
            dx, dy, q = vo
            dist = math.hypot(dx, dy)
            self.kf.predict(dx, dy, 0.3 * cfg.res + 0.05 * dist)
            self.vel = np.array([dx, dy]) / dt
            self.vo_ok = True
            # wind = ground velocity (camera) - air velocity (what we commanded)
            if flying:
                h = math.radians(s.heading_deg)
                air = s.airspeed_mps * np.array([math.sin(h), -math.cos(h)])
                self.wind = 0.95 * self.wind + 0.05 * (self.vel - air)
        else:
            if flying:
                h = math.radians(self.last_cmd.heading_deg)
                v = s.airspeed_mps
                self.kf.predict(v * math.sin(h) * dt, -v * math.cos(h) * dt, 4.0 + 0.3 * v * dt)
            self.vo_ok = False

        # ---- 2. map matching (absolute fix)
        self.match = {"ok": False, "score": 0.0}
        if flying and cfg.use_map_matching and not cfg.naive_gps:
            m = self.vision.map_match(crop, *self.kf.x, max(self.kf.sigma, cfg.res))
            if m:
                self.match = m
                if m["ok"]:
                    acc, _ = self.kf.update((m["x"], m["y"]), 0.7 * cfg.res, gate=5.0)
                    self.match["accepted"] = acc
                    # several strong matches in a row that the filter rejects:
                    # the filter is the one that is wrong (odometry slipped)
                    if not acc and m["score"] > 0.75:
                        self.rejected += 1
                        if self.rejected >= 3:
                            jump = math.hypot(m["x"] - self.kf.x[0], m["y"] - self.kf.x[1])
                            self.kf.x = np.array([m["x"], m["y"]])
                            self.kf.P = np.eye(2) * (1.5 * cfg.res) ** 2
                            self.rejected = 0
                            self.log(f"Odometry had slipped: re-anchored on the map ({jump:.0f} m jump)", "loop")
                    elif acc:
                        self.rejected = 0

        # ---- 3. loop closure against old keyframes
        idx = len(self.poses)
        if flying and not cfg.naive_gps:
            poses_arr = self.poses
            lc = self.vision.loop_closure(crop, *self.kf.x, self.t, poses_arr) if poses_arr else None
            if lc is not None:
                before = self.kf.x.copy()
                acc, _ = self.kf.update((lc["x"], lc["y"]), 1.0 * cfg.res, gate=6.0)
                if acc:
                    corr = self.kf.x - before
                    self.loops.append((idx, lc["kf_idx"]))
                    if np.hypot(*corr) > 0.5 * cfg.res:
                        self._spread_correction(corr, lc["kf_idx"], idx)
                        self.log(f"Loop closure: back over a place seen {self.t - self._t_of(lc['kf_idx']):.0f} s ago, "
                                 f"route corrected by {np.hypot(*corr):.1f} m", "loop")

        # ---- 4. GNSS: trust it only while it agrees with the camera
        self._gnss(s, dt)

        # ---- 5. record route, keyframes, mosaic
        self.poses.append(tuple(self.kf.x))
        if flying:
            self.frames.append((idx, nu.astype(np.float16)))
            self.vision.paint(nu, *self.kf.x)
            if not cfg.naive_gps:
                self.vision.maybe_keyframe(idx, self.t, *self.kf.x, crop)

        # ---- 6. radio direction finding
        r = s.radio
        self.last_rssi = r.rssi_dbm if r.detected else None
        if r.detected and flying:
            bw = (s.heading_deg + r.bearing_rel_deg) % 360
            self.last_bearing_world = bw
            self.bear.add(*self.kf.x, bw)
            self.recent_bearings = (self.recent_bearings + [bw])[-12:]
        else:
            self.last_bearing_world = None

        # ---- 7. localisation (every 4 s)
        # the estimate is frozen once the drone leaves the search area: data
        # taken while flying straight home adds little and risks bias
        if self.t - self.last_solve >= 4.0 and flying and self.phase in ("TAKEOFF", "SEARCH", "LOCATE"):
            self.last_solve = self.t
            self._solve()

        # ---- 8. decide (the plan is a ground velocity; correct it for wind)
        cmd = self._plan(s, dt)
        cmd = self._geofence(cmd)
        if flying and not cmd.land or (cmd.land and s.altitude_m > 0.8):
            h = math.radians(cmd.heading_deg)
            g = cmd.speed_mps * np.array([math.sin(h), -math.cos(h)])
            a = g - self.wind
            sp = float(np.hypot(*a))
            if sp > 0.3:
                cmd.heading_deg = math.degrees(math.atan2(a[0], -a[1])) % 360
            else:
                cmd.heading_deg = self.last_cmd.heading_deg
            cmd.speed_mps = min(sp, cfg.cruise_speed * 1.4)
        self.last_cmd = cmd
        return cmd

    def _geofence(self, cmd):
        """Stay over the map we carry: outside it, no map matching."""
        W, H = self.map_size
        m = self.cfg.frame_px * self.cfg.res * 0.9
        x, y = self.kf.x
        push = np.array([max(0, m - x) - max(0, x - (W - m)), max(0, m - y) - max(0, y - (H - m))])
        if np.hypot(*push) < 1e-6 or cmd.land:
            return cmd
        h = math.radians(cmd.heading_deg)
        v = np.array([math.sin(h), -math.cos(h)]) + 3 * push / m
        cmd.heading_deg = math.degrees(math.atan2(v[0], -v[1])) % 360
        cmd.note = (cmd.note + " + geofence").strip(" +")
        return cmd

    def _t_of(self, idx):
        for i, kf in enumerate(self.vision.keyframes):
            if kf.idx == idx:
                return kf.t
        return self.t

    def _spread_correction(self, corr, old_idx, now_idx):
        """Pose-graph in its simplest form: the error appeared gradually since
        the old keyframe, so spread the correction linearly along the route."""
        start = max(old_idx, self.anchor_idx)
        n = now_idx - start
        if n <= 0:
            return
        for i in range(start + 1, now_idx):
            f = (i - start) / n
            px, py = self.poses[i]
            self.poses[i] = (px + corr[0] * f, py + corr[1] * f)
        self.anchor_idx = now_idx
        self.vision.repaint(self.frames, self.poses + [tuple(self.kf.x)])

    # ------------------------------------------------------------------ GNSS
    def _gnss(self, s: Sensors, dt):
        g = s.gnss
        if g is None:
            return
        cfg = self.cfg
        self.gnss_xy = (g.x, g.y)
        if cfg.naive_gps:
            self.kf.update((g.x, g.y), 2.5)
            return
        diff = math.hypot(g.x - self.kf.x[0], g.y - self.kf.x[1])
        self.gnss_err = diff
        thresh = max(30.0, 4 * math.hypot(self.kf.sigma, 3.0))
        flat_cn0 = len(g.cn0_dbhz) >= 4 and float(np.std(g.cn0_dbhz)) < 1.5
        if diff > thresh:
            self.bad += 1
            self.good = 0
        else:
            self.good += 1
            self.bad = 0
        if not self.spoofed and self.bad >= 3:
            self.spoofed = True
            self.seg += 1
            self.detect_xy = tuple(self.kf.x)
            self.log(f"SPOOFING DETECTED: GNSS says {diff:.0f} m away from where the camera says we are"
                     + (" (and all satellites have the same signal strength)" if flat_cn0 else ""), "alert")
        elif self.spoofed and self.good >= 5:
            self.spoofed = False
            self.log("GNSS agrees with the camera again (out of the spoofer's reach)", "info")
        if not self.spoofed and self.good >= 2 and s.altitude_m > 3:
            self.kf.update((g.x, g.y), 3.0, gate=4.0)
        # clock bias jumps = the receiver switched between real and fake sky
        if self.prev_bias is not None:
            pred = self.prev_bias[0] + self.prev_bias[1] * dt
            if abs(g.clock_bias_m - pred) > 60.0:
                self.seg += 1
        self.prev_bias = (g.clock_bias_m, g.clock_drift_mps)
        if self.spoofed and self.phase in ("SEARCH", "LOCATE"):
            self.clock.add(self.t, *self.kf.x, *self.vel, g.clock_bias_m, g.clock_drift_mps,
                           self.seg, self.kf.sigma)

    # ------------------------------------------------------------------ locate
    def _solve(self):
        guesses = []
        if self.est is not None:
            guesses.append(self.est[0])
        if self.est_radio is not None:
            guesses.append(self.est_radio[0])
        if self.orbit_c is not None:
            guesses.append(self.orbit_c)
        if self.clock.n:
            c = np.array([[r[1], r[2]] for r in self.clock.rows]).mean(0)
            for a in range(0, 360, 45):
                for d in (300.0, 900.0):
                    d *= max(1.0, self.cfg.res / 2.0)
                    guesses.append(c + d * np.array([math.sin(math.radians(a)), -math.cos(math.radians(a))]))
        rad = self.bear.solve()
        if rad is not None and np.trace(rad[1]) < 1e8:
            self.est_radio = rad
        gn = self.clock.solve(guesses) if guesses else None
        if gn is not None and np.trace(gn[1]) < 1e8:
            self.est_gnss = gn
        prev = self.est
        self.est = fuse(self.est_gnss, self.est_radio)
        if self.est is not None and not self._first_logged:
            a, b, _ = ellipse(self.est[1])
            if a > 400 * max(1.0, self.cfg.res / 2):
                return
            self._first_logged = True
            self.log(f"First spoofer position estimate (95 % ellipse {a:.0f} x {b:.0f} m)", "estimate")

    # ------------------------------------------------------------------ plan
    def _heading_to(self, target):
        d = np.asarray(target) - self.kf.x
        return math.degrees(math.atan2(d[0], -d[1])) % 360, float(np.hypot(*d))

    def _plan(self, s: Sensors, dt) -> Command:
        cfg = self.cfg
        alt = cfg.cruise_alt
        V = cfg.cruise_speed
        pos = self.kf.x
        home_h, home_d = self._heading_to(self.home)

        if self.phase == "TAKEOFF":
            if s.altitude_m > 0.9 * alt:
                self.phase = "SEARCH"
                self.log("Airborne. Navigating by camera + map, listening for GNSS on the SDR", "phase")
            return Command(self.last_cmd.heading_deg, 0.0, alt)

        # battery reserve: always keep enough to fly home
        reserve = home_d / V / 1800 * 100 + 12
        if self.phase in ("SEARCH", "LOCATE", "CONFIRM") and s.battery_pct < reserve:
            self.phase = "RETURN"
            self.log("Battery reserve reached, flying home", "phase")

        if self.phase == "SEARCH":
            if self.spoofed or (self.est is not None and self.clock.n > 20):
                self._start_locate()
            elif len(self.recent_bearings) >= 5:
                b = np.radians(self.recent_bearings)
                mean = math.degrees(math.atan2(np.sin(b).mean(), np.cos(b).mean())) % 360
                if self.last_rssi is not None and self.last_rssi > -60 and self.t > 60:
                    self._start_locate()
                return Command(mean, V, alt, note="flying up the SDR bearing")
            else:
                # no signal yet: expanding square around home
                leg = int(self.t // 40)
                return Command((leg * 90) % 360, V, alt, note="search pattern")

        if self.phase == "LOCATE":
            return self._locate(s)

        if self.phase == "CONFIRM":
            h, d = self._heading_to(self.est[0])
            if d < max(8.0, 2 * cfg.res):
                nu = self.vision.north_up(s.frame, s.heading_deg)
                self.confirm_photo = np.nan_to_num(nu, nan=0.0)
                self.phase = "RETURN"
                self.log("Confirmation photo taken over the estimated spoofer position. Flying home", "phase")
            return Command(h, min(V, 0.5 * d + 2), alt, note="confirmation pass")

        if self.phase == "RETURN":
            if home_d < max(6.0, 1.5 * cfg.res):
                self.phase = "LAND"
                self.log("Over home, landing", "phase")
            return Command(home_h, min(V, 0.4 * home_d + 1), alt, note="return to home")

        if self.phase == "LAND":
            spd = min(2.0, 0.3 * home_d)
            if s.altitude_m < 0.8:
                self.phase = "DONE"
                self.log(f"Landed. Estimated distance to home pad {home_d:.1f} m", "phase")
            return Command(home_h, spd, 0.0, land=True)

        return Command(self.last_cmd.heading_deg, 0.0, 0.0, land=True)

    def _start_locate(self):
        cfg = self.cfg
        self.phase = "LOCATE"
        self.locate_t0 = self.t
        if self.est is not None:
            c = self.est[0]
        else:
            b = math.radians(np.median(self.recent_bearings) if self.recent_bearings else 0.0)
            rssi = self.last_rssi if self.last_rssi is not None else -90.0
            d = 10 ** ((cfg.assumed_eirp_dbm - 36.4 - rssi) / 20)
            d = float(np.clip(d, 300, 3000)) * max(1.0, cfg.res / 2)
            c = self.kf.x + d * np.array([math.sin(b), -math.cos(b)])
        self.orbit_c = np.array(c, float)
        dist = float(np.hypot(*(self.kf.x - self.orbit_c)))
        self.orbit_r = float(np.clip(0.6 * dist, 2.5 * cfg.standoff_m, 3.5 * cfg.standoff_m))
        self.orbit_turned = 0.0
        self.prev_orbit_ang = None
        self.log(f"Starting adaptive orbit, radius {self.orbit_r:.0f} m around the provisional estimate", "phase")

    def _locate(self, s) -> Command:
        cfg = self.cfg
        V = cfg.cruise_speed
        # re-centre on the latest estimate when it is sharp enough
        if self.est is not None:
            a, b, _ = ellipse(self.est[1])
            if a < 0.6 * self.orbit_r:
                self.orbit_c = 0.85 * self.orbit_c + 0.15 * self.est[0]
            done = (a < cfg.target_m and self.clock.n > 90 and self.bear.spread_deg() > 200)
            if done or self.t - self.locate_t0 > cfg.max_locate_s:
                why = "uncertainty target reached" if done else "time limit"
                self.log(f"Spoofer located ({why}): 95 % ellipse {a:.0f} x {b:.0f} m", "estimate")
                self.phase = "CONFIRM" if cfg.confirm_pass else "RETURN"
                return Command(self.last_cmd.heading_deg, V, cfg.cruise_alt)
        rel = self.kf.x - self.orbit_c
        r = float(np.hypot(*rel))
        ang = math.atan2(rel[0], -rel[1])
        if self.prev_orbit_ang is not None:
            d = (ang - self.prev_orbit_ang + math.pi) % (2 * math.pi) - math.pi
            self.orbit_turned += abs(d)
        self.prev_orbit_ang = ang
        if self.orbit_turned > 2 * math.pi:
            # one full turn done: tighten the orbit (better geometry, stronger
            # curvature of the range) as long as we stay outside the standoff
            self.orbits_done += 1
            self.orbit_turned = 0.0
            new_r = max(cfg.standoff_m * 1.2, 0.7 * self.orbit_r)
            if new_r < self.orbit_r - 1:
                self.log(f"Orbit {self.orbits_done} complete, tightening to {new_r:.0f} m", "phase")
            self.orbit_r = new_r
        # tangent + radial correction (vector field guidance)
        radial = np.array([math.sin(ang), -math.cos(ang)])
        tangent = self.orbit_dir * np.array([-radial[1], radial[0]])
        k = float(np.clip((r - self.orbit_r) / (0.3 * self.orbit_r), -1.5, 1.5))
        v = tangent - k * radial
        h = math.degrees(math.atan2(v[0], -v[1])) % 360
        return Command(h, V, cfg.cruise_alt, note=f"orbit r={self.orbit_r:.0f} m")
