"""The onboard software, in one loop: sense -> estimate -> decide -> command.

It only sees ``interface.Sensors`` and the reference map it was loaded with
before take-off.  It never sees the true position of the drone or of the
spoofer (the simulator keeps those to score it).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from ..interface import Command, RadioReading, Sensors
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
    confirm_pass: bool = False       # overfly the estimate to photograph it (off: never approach)
    circle_radius_m: float = 110.0   # report: 100-120 m circles (~60 s at 12 m/s)
    hop_m: float = 1500.0            # report: second circle 1-2 km across the first bearing
    safety_m: float = 500.0          # report: never closer than 500 m to the estimate (whole
                                     # circle included); adjustable from the dashboard
    max_circles: int = 4
    use_radio: bool = True           # False: no SDR on board, GNSS clock only             # report: 2 circles, a 3rd only if the ellipse is > 50 m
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
        self.circles = []
        self.cur = None
        self.mode = None
        self.hop_to = None
        self.sdr_on_circle = []
        self.rssi_log = []
        self.report = None
        self.compass_bias = 0.0
        self.last_fake = None
        self.cb_hist = []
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
        if not self.cfg.use_radio:
            s = replace(s, radio=RadioReading(False, -200.0, 0.0))   # no SDR fitted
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
        vo_raw = None
        if vo is not None:
            dx, dy, q = vo
            vo_raw = (dx, dy)
            # undo the compass bias learned against the map (it rotates every
            # odometry step and would bias the spoofer bearing by the same angle)
            cb = math.radians(self.compass_bias)
            dx, dy = dx * math.cos(cb) - dy * math.sin(cb), dx * math.sin(cb) + dy * math.cos(cb)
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

        # ---- 2b. learn the compass bias: odometry path vs map-fix path
        fix = (self.match["x"], self.match["y"]) if self.match.get("accepted") else None
        self.cb_hist = (self.cb_hist + [(vo_raw, fix)])[-40:]
        if len(self.cb_hist) == 40 and int(self.t) % 5 == 0:
            i0 = next((i for i, h in enumerate(self.cb_hist) if h[1] is not None), None)
            i1 = next((i for i in range(39, -1, -1) if self.cb_hist[i][1] is not None), None)
            if i0 is not None and i1 is not None and i1 - i0 > 25 and all(h[0] for h in self.cb_hist[i0 + 1:i1 + 1]):
                A = np.sum([h[0] for h in self.cb_hist[i0 + 1:i1 + 1]], axis=0)
                B = np.array(self.cb_hist[i1][1]) - np.array(self.cb_hist[i0][1])
                if np.hypot(*A) > 150 and np.hypot(*B) > 150:
                    ang = math.degrees(math.atan2(A[0] * B[1] - A[1] * B[0], A @ B))
                    if abs(ang) < 10:
                        self.compass_bias += 0.3 * (ang - self.compass_bias)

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
            # the drone knows the signal level, so it knows how much to trust
            # this bearing (weak signal = noisy direction finding)
            sig_b = min(35.0, 6.0 * 10 ** (max(0.0, -118.0 - r.rssi_dbm) / 20))
            if sig_b <= 20.0:                  # too weak: direction is mostly multipath
                self.bear.add(*self.kf.x, bw, sig_b)
            self.recent_bearings = (self.recent_bearings + [bw])[-12:]
            self.rssi_log = (self.rssi_log + [(*self.kf.x, r.rssi_dbm)])[-600:]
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
        cmd = self._keep_away(cmd)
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

    def _keep_away(self, cmd):
        """Never fly closer than safety_m to the current spoofer estimate:
        the inward part of the commanded direction is removed (the drone slides
        along the safety ring instead). Only the ESTIMATE is known on board, so
        the true closest approach is safety_m minus the estimate error. If home
        itself is inside the ring, the drone is allowed back in to land."""
        # the estimate is only trusted once two circles have crossed their
        # bearings (report step 6); before that the drone cannot know
        if (self.est is None or cmd.land or len(self.circles) < 2
                or self.phase not in ("LOCATE", "RETURN", "CONFIRM")):
            return cmd
        S = self.cfg.safety_m
        est = self.est[0]
        if self.phase in ("RETURN", "CONFIRM") and np.hypot(*(self.home - est)) < S:
            return cmd
        d = self.kf.x - est
        r = float(np.hypot(*d))
        margin = 10.0
        if r > S + margin or r < 1e-6:
            return cmd
        u = d / r
        h = math.radians(cmd.heading_deg)
        v = np.array([math.sin(h), -math.cos(h)])
        inward = float(v @ u)
        if inward >= 0 and r >= S:
            return cmd
        # keep the tangential part, push out harder the deeper we are
        t = v - min(inward, 0.0) * u
        push = max(0.0, (S + margin - r) / margin)
        v = t + push * u
        if np.hypot(*v) < 1e-6:
            v = np.array([-u[1], u[0]])
        cmd.heading_deg = math.degrees(math.atan2(v[0], -v[1])) % 360
        self.closest_est = min(getattr(self, "closest_est", 1e18), r)
        cmd.note = (cmd.note + " + keep-away").strip(" +")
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
        thresh = max(50.0, 4 * math.hypot(self.kf.sigma, 3.0))   # report: 50 m alarm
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
        if self.spoofed:
            self.last_fake = (g.x, g.y)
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
    def _route_heading(self, target):
        """Heading towards target, going AROUND the minimum-distance ring
        when the straight line would cross it (instead of flying into the
        ring and letting the keep-away guard push back, which made the drone
        stall and zig-zag at the edge)."""
        h, dist = self._heading_to(target)
        if (self.est is None or len(self.circles) < 2
                or self.phase not in ("LOCATE", "RETURN", "CONFIRM")):
            return h, dist
        est = self.est[0]
        S2 = self.cfg.safety_m + 20.0
        if self.phase != "LOCATE" and np.hypot(*(self.home - est)) < self.cfg.safety_m:
            return h, dist
        p = self.kf.x - est
        t = np.asarray(target, float) - est
        rt = float(np.hypot(*t))
        if rt < S2 and rt > 1:
            t = t / rt * S2 * 1.01
        # closest point of the segment p -> t to the estimate
        seg = t - p
        L2 = float(seg @ seg)
        u = 0.0 if L2 < 1e-9 else float(np.clip(-(p @ seg) / L2, 0.0, 1.0))
        if float(np.hypot(*(p + u * seg))) > S2:
            return h, dist
        rp = float(np.hypot(*p))
        sign = 1.0 if (p[0] * t[1] - p[1] * t[0]) >= 0 else -1.0
        rot = lambda v, a: np.array([v[0] * math.cos(a) - v[1] * math.sin(a),
                                     v[0] * math.sin(a) + v[1] * math.cos(a)])
        ph = p / max(rp, 1e-6)
        if rp > S2:
            a = math.asin(min(1.0, S2 / rp))
            v = rot(-ph, -sign * a)            # tangent line, going round on the target side
        else:
            v = rot(ph, sign * math.pi / 2)    # on the ring: follow it
            if rp < self.cfg.safety_m + 10:
                v = v + 0.3 * ph
        return math.degrees(math.atan2(v[0], -v[1])) % 360, dist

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
                self._start_locate()
            return Command(self.last_cmd.heading_deg, 0.0, alt)

        # battery reserve: always keep enough to fly home
        reserve = home_d / V / 1800 * 100 + 12
        if self.phase in ("LOCATE", "CONFIRM") and s.battery_pct < reserve:
            self.phase = "RETURN"
            self.log("Battery reserve reached, flying home", "phase")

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
            rh, _ = self._route_heading(self.home)
            return Command(rh, min(V, 0.4 * home_d + 1), alt, note="return to home")

        if self.phase == "LAND":
            spd = min(2.0, 0.3 * home_d)
            if s.altitude_m < 0.8:
                self.phase = "DONE"
                self.log(f"Landed. Estimated distance to home pad {home_d:.1f} m", "phase")
            return Command(home_h, spd, 0.0, land=True)

        return Command(self.last_cmd.heading_deg, 0.0, 0.0, land=True)

    # ------------------------------------------------------------------
    # LOCATE: "circle and hop".  The drone does NOT know where the spoofer
    # is.  It flies a small circle (25 m radius) wherever it happens to be:
    # on a circle the range to the spoofer goes up and down once per lap, in
    # phase with the direction of the spoofer, so the GNSS clock drift gives
    # a bearing (and the SDR gives another).  Then it hops a few hundred
    # metres sideways and circles again: two bearings cross -> position.
    # Each next circle is placed where it shrinks the uncertainty most.
    # ------------------------------------------------------------------
    def _start_locate(self):
        self.phase = "LOCATE"
        self.locate_t0 = self.t
        self.circles = []
        self._begin_circle()
        self.log("Airborne. I do not know where the spoofer is: measurement circle 1 here", "phase")

    def _begin_circle(self):
        cfg = self.cfg
        k = max(1.0, cfg.res / 2)
        R = cfg.circle_radius_m * k
        h = math.radians(self.last_cmd.heading_deg)
        right = np.array([math.cos(h), math.sin(h)])     # 90 deg clockwise of the heading
        centre = self.kf.x + R * right
        if self.est is not None and len(self.circles) >= 2:
            # the drone is on the circle, not at its centre: put the centre on
            # the far side from the estimate so the WHOLE circle stays outside
            # the minimum distance (the drone starts on its nearest point)
            d = self.kf.x - self.est[0]
            r = float(np.hypot(*d))
            if r > 1:
                centre = self.kf.x + R * d / r
        self.mode = "circle"
        self.cur = {"n": len(self.circles) + 1, "c": centre, "r": R,
                    "t0": self.t, "turned": 0.0, "prev_ang": None,
                    "clock": None, "sdr": None, "seg": self.seg}
        self.sdr_on_circle = []

    def _keep_circle_out(self, c):
        """The estimate moves a little after each solve: if the circle now
        cuts into the minimum distance, slide its centre straight outwards
        (the orbit controller then follows the new circle smoothly) instead of
        letting the keep-away guard fight the orbit."""
        if self.est is None or len(self.circles) < 2:
            return
        need = self.cfg.safety_m + c["r"] + 25.0
        d = c["c"] - self.est[0]
        r = float(np.hypot(*d))
        if 1 < r < need:
            c["c"] = self.est[0] + d / r * need

    def _finish_circle(self):
        c = self.cur
        # bearing from the GNSS clock drift: drift = beta1 + beta2 t - v . u
        rows = [r for r in self.clock.rows if r[0] >= c["t0"] and r[7] == c["seg"]]
        if len(rows) >= 12:
            R = np.array(rows)
            t = R[:, 0] - R[:, 0].mean()
            A = np.stack([np.ones_like(t), t, -R[:, 3], -R[:, 4]], 1)
            sol, *_ = np.linalg.lstsq(A, R[:, 6], rcond=None)
            u = sol[2:]
            res = R[:, 6] - A @ sol
            n_u = float(np.hypot(*u))
            if 0.3 < n_u < 1.5:
                cov = np.linalg.inv(A.T @ A)[2:, 2:] * max(np.var(res), 0.05 ** 2)
                sig = math.degrees(math.sqrt(np.trace(cov)) / n_u)
                c["clock"] = {"b": math.degrees(math.atan2(u[0], -u[1])) % 360, "sigma": max(sig, 1.0)}
        if len(self.sdr_on_circle) >= 8:
            b = np.radians(self.sdr_on_circle)
            # robust circular mean: drop the 20 % farthest from the first mean
            m = math.atan2(np.sin(b).mean(), np.cos(b).mean())
            d = np.abs((b - m + math.pi) % (2 * math.pi) - math.pi)
            keep = d <= np.percentile(d, 80)
            m = math.atan2(np.sin(b[keep]).mean(), np.cos(b[keep]).mean())
            c["sdr"] = {"b": math.degrees(m) % 360, "sigma": 6.0 / math.sqrt(keep.sum()) + 2.0}
        self.circles.append(c)
        parts = []
        if c["clock"]:
            parts.append(f"GNSS clock says {c['clock']['b']:.0f} deg (+/- {c['clock']['sigma']:.0f})")
        if c["sdr"]:
            parts.append(f"radio says {c['sdr']['b']:.0f} deg")
        self.log(f"Circle {c['n']} done: spoofer direction " + (", ".join(parts) or "not measured"), "estimate")

    def _best_bearing(self, c):
        if c["clock"] and c["sdr"]:
            w1, w2 = 1 / c["clock"]["sigma"] ** 2, 1 / c["sdr"]["sigma"] ** 2
            d = ((c["sdr"]["b"] - c["clock"]["b"] + 540) % 360) - 180
            return (c["clock"]["b"] + d * w2 / (w1 + w2)) % 360
        if c["clock"]:
            return c["clock"]["b"]
        if c["sdr"]:
            return c["sdr"]["b"]
        return None

    def _next_hop(self):
        """Where to fly the next circle (pipeline of the project report):
        circle 2: 1-2 km perpendicular to the first bearing, so that the two
        bearings cross at a good angle; circle 3 (only if the ellipse is still
        > 50 m): closer to the estimate but never within 500 m of it, on the
        side that crosses the previous lines of sight best."""
        cfg = self.cfg
        k = max(1.0, cfg.res / 2)
        W, H = self.map_size
        m = cfg.frame_px * cfg.res + cfg.circle_radius_m * k
        inside = lambda q: m < q[0] < W - m and m < q[1] < H - m
        pos = self.kf.x
        R = cfg.circle_radius_m * k     # the whole circle stays outside the ring
        if len(self.circles) == 1 or self.est is None:
            b = self._best_bearing(self.circles[-1])
            if b is None and self.recent_bearings:
                b = float(np.median(self.recent_bearings))
            if b is None:
                # nothing heard yet (spoofer more than ~4x its capture radius
                # away): search pattern, a new direction for each circle
                b = (90.0 * len(self.circles)) % 360
                self.log("Spoofer not heard here (no capture, no radio signal): moving on to listen elsewhere",
                         "alert")
                a = math.radians(b)
                q = pos + cfg.hop_m * k * np.array([math.sin(a), -math.cos(a)])
                self._searching = True
                return q if inside(q) else self.home.copy()
            self._searching = False
            best = None
            for hop in (cfg.hop_m * k, 0.75 * cfg.hop_m * k, 0.5 * cfg.hop_m * k):
                for side in (90.0, -90.0, 60.0, -60.0):   # perpendicular first
                    a = math.radians(b + side)
                    q = pos + hop * np.array([math.sin(a), -math.cos(a)])
                    if inside(q):
                        best = q
                        break
                if best is not None:
                    break
            return best
        est, P = self.est
        I0 = np.linalg.inv(P)
        best, best_score = None, -1e18
        # q is where the drone joins the circle, its nearest point to the
        # estimate; the centre goes R further out (see _begin_circle)
        for rr in (cfg.safety_m + 30, 1.4 * cfg.safety_m + 30):
            for a in np.radians(np.arange(0, 360, 15)):
                q = est + rr * np.array([math.sin(a), -math.cos(a)])
                if not inside(q) or any(np.hypot(*(q - c["c"])) < 400 * k for c in self.circles):
                    continue
                d = q - est
                r = float(np.hypot(*d))
                nvec = np.array([d[1], -d[0]]) / r
                I = I0 + np.outer(nvec, nvec) / (math.radians(0.5) * r) ** 2
                score = float(np.linalg.slogdet(I)[1]) - 0.002 * float(np.hypot(*(q - pos))) / k
                if score > best_score:
                    best, best_score = q, score
        return best

    def _make_report(self):
        """Automatic report for the authorities (step 7 of the pipeline)."""
        if self.est is None:
            self.report = {"result": "no position fix"}
            return
        a, b, ang = ellipse(self.est[1])
        x, y = map(float, self.est[0])
        dist = float(np.hypot(*(self.est[0] - self.home)))
        eirp = None
        if self.rssi_log:
            # free-space link budget at L1, using our true positions (image)
            vals = [r + 20 * math.log10(max(math.hypot(px - x, py - y), 1.0)) + 36.4
                    for (px, py, r) in self.rssi_log]
            eirp = float(np.median(vals))
        self.report = {
            "attack": ("spoofing (coherent fake GNSS sky from one antenna)" if self.seg > 0
                       else "L1 emitter heard by radio; our receiver was never captured"),
            "x_m": round(x, 1), "y_m": round(y, 1),
            "distance_from_home_m": round(dist),
            "ellipse95_m": [round(a, 1), round(b, 1)], "ellipse_angle_deg": round(ang, 1),
            "circles": len(self.circles),
            "fake_position_broadcast": ([round(v) for v in self.last_fake] if self.last_fake else None),
            "estimated_eirp_dbm": (round(eirp, 1) if eirp is not None else None),
            "mission_time_s": round(self.t),
        }

    def _locate(self, s) -> Command:
        cfg = self.cfg
        V = cfg.cruise_speed
        if self.mode == "hop":
            a, b = (ellipse(self.est[1])[:2] if self.est is not None else (float("inf"), float("inf")))
            k = max(1.0, cfg.res / 2)
            done = a < cfg.target_m and len(self.circles) >= 2
            out = len(self.circles) >= cfg.max_circles or self.hop_to is None
            # the time budget is checked when a circle ends (see below), never
            # in the middle of a hop; this is only a hard safety cap
            late = self.t - self.locate_t0 > 1.5 * cfg.max_locate_s
            if done or out or late:
                self._make_report()
                self.phase = "RETURN"
                if self.est is not None and a > 6 * cfg.target_m:
                    # too vague to be called a location: report a direction/zone only
                    self.log(f"Spoofer only vaguely located (ellipse {a:.0f} x {b:.0f} m): signal too weak "
                             "where I flew. Reporting a search zone, flying home", "alert")
                    self.report["result"] = "search zone only (weak signal)"
                elif self.est is None:
                    self.log("No position fix after the measurement circles. Flying home", "alert")
                else:
                    why = ("ellipse under 50 m" if done else
                           f"maximum of {cfg.max_circles} circles" if len(self.circles) >= cfg.max_circles else
                           "time budget for the search used up" if getattr(self, "_out_of_time", False) or late
                           else "no more useful circle")
                    self.log(f"Spoofer located after {len(self.circles)} circles ({why}): about "
                             f"{self.report['distance_from_home_m']} m from home, 95 % ellipse "
                             f"{a:.0f} x {b:.0f} m. Report ready, flying home", "estimate")
                return Command(self.last_cmd.heading_deg, V, cfg.cruise_alt)

        if self.mode == "circle":
            c = self.cur
            self._keep_circle_out(c)
            if s.radio.detected and self.last_bearing_world is not None:
                self.sdr_on_circle.append(self.last_bearing_world)
            rel = self.kf.x - c["c"]
            ang = math.atan2(rel[0], -rel[1])
            if c["prev_ang"] is not None:
                c["turned"] += abs((ang - c["prev_ang"] + math.pi) % (2 * math.pi) - math.pi)
            c["prev_ang"] = ang
            if c["turned"] > 2.1 * math.pi:
                self._finish_circle()
                self.mode = "hop"
                self.hop_to = self._next_hop()
                if self.hop_to is not None and len(self.circles) < cfg.max_circles:
                    # only start the next circle if there is time to fly there
                    # AND finish it: never turn back half-way
                    need = (float(np.hypot(*(self.hop_to - self.kf.x))) / cfg.cruise_speed
                            + 2.2 * math.pi * self.cur["r"] / cfg.cruise_speed)
                    if self.t - self.locate_t0 + need > cfg.max_locate_s:
                        self._out_of_time = True
                        self.hop_to = None
                if self.hop_to is not None and len(self.circles) < cfg.max_circles:
                    d = float(np.hypot(*(self.hop_to - self.kf.x)))
                    what = ("to listen elsewhere" if getattr(self, "_searching", False) and self.est is None
                            else "perpendicular to the measured direction" if self.est is None or len(self.circles) == 1
                            else f"closer, but more than {cfg.safety_m:.0f} m from the estimate")
                    self.log(f"Moving {d:.0f} m {what} for circle {len(self.circles) + 1}", "phase")
                return Command(self.last_cmd.heading_deg, cfg.cruise_speed * 0.6, cfg.cruise_alt)
            else:
                r = float(np.hypot(*rel))
                radial = np.array([math.sin(ang), -math.cos(ang)])
                tangent = np.array([-radial[1], radial[0]])
                kk = float(np.clip((r - c["r"]) / (0.5 * c["r"]), -1.2, 1.2))
                v = tangent - kk * radial
                h = math.degrees(math.atan2(v[0], -v[1])) % 360
                k = max(1.0, cfg.res / 2)
                return Command(h, cfg.cruise_speed, cfg.cruise_alt, note=f"measurement circle {c['n']}")

        if self.hop_to is None:
            return Command(self.last_cmd.heading_deg, V * 0.5, cfg.cruise_alt)
        if self.est is not None and len(self.circles) >= 2:
            # the estimate keeps moving during the hop: if the planned point
            # has ended up inside the minimum distance, slide it back out
            # (otherwise the drone loiters at the edge, unable to reach it)
            e = self.est[0]
            dv = self.hop_to - e
            rr = float(np.hypot(*dv))
            if 1 < rr < cfg.safety_m + 30:
                self.hop_to = e + dv / rr * (cfg.safety_m + 30)
        h, d = self._route_heading(self.hop_to)
        if d < max(15.0, 2 * cfg.res):
            self._begin_circle()
        return Command(h, V, cfg.cruise_alt, note=f"moving to circle {len(self.circles) + 1}")
