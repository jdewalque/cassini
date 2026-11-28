"""The simulated world: true terrain (map + things the map does not show),
true drone physics with wind, camera, compass, GNSS receiver and SDR."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ..imaging import rotate_sample
from ..interface import Command, Sensors
from .spoofer import GnssReceiverModel, SdrModel, SpooferConfig
from .terrain import Terrain


def draw_house(img: Image.Image, cx, cy, res):
    """Home base: a house with a landing pad.  Drawn in metres -> pixels."""
    d = ImageDraw.Draw(img)
    s = 1.0 / res
    w, h = max(3, 16 * s), max(3, 11 * s)
    d.rectangle([cx - w - 10 * s, cy - h / 2, cx - 10 * s, cy + h / 2], fill=235)          # roof
    d.line([cx - w - 10 * s, cy, cx - 10 * s, cy], fill=150, width=max(1, int(s)))          # ridge
    d.rectangle([cx - 10 * s, cy - h / 2 + 1, cx - 9 * s, cy + h / 2 + 1], fill=30)         # shadow
    r = max(2, 6 * s)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=200, outline=40, width=max(1, int(s)))  # pad
    if r > 4:
        d.line([cx - r / 2.5, cy - r / 2, cx - r / 2.5, cy + r / 2], fill=40, width=1)
        d.line([cx + r / 2.5, cy - r / 2, cx + r / 2.5, cy + r / 2], fill=40, width=1)
        d.line([cx - r / 2.5, cy, cx + r / 2.5, cy], fill=40, width=1)


def draw_spoofer(img: Image.Image, cx, cy, res):
    """The spoofer site: a white van, an antenna mast and its shadow."""
    d = ImageDraw.Draw(img)
    s = 1.0 / res
    vw, vh = max(2, 6 * s), max(2, 2.6 * s)
    d.rectangle([cx - vw / 2 + s, cy - vh / 2 + s, cx + vw / 2 + s, cy + vh / 2 + s], fill=20)
    d.rectangle([cx - vw / 2, cy - vh / 2, cx + vw / 2, cy + vh / 2], fill=250)
    d.line([cx + vw / 2 + 2 * s, cy, cx + vw / 2 + 2 * s + 9 * s, cy + 6 * s], fill=15, width=max(1, int(s)))
    d.ellipse([cx + vw / 2, cy - s, cx + vw / 2 + 2 * s, cy + s], fill=255)


@dataclass
class WorldConfig:
    home: tuple
    spoofer: SpooferConfig
    wind_mps: tuple = (2.5, -1.0)
    compass_bias_deg: float = 1.5
    endurance_s: float = 1800.0
    frame_px: int = 96
    seed: int = 1


class World:
    def __init__(self, terrain: Terrain, cfg: WorldConfig):
        self.terrain = terrain
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        res = terrain.res
        # onboard reference map = terrain + the home house (it exists on the map)
        base = Image.fromarray((terrain.gray * 255).astype(np.uint8))
        draw_house(base, cfg.home[0] / res, cfg.home[1] / res, res)
        self.reference = np.asarray(base, np.float32) / 255.0
        # the real ground today: reference + things the map never saw
        # (the spoofer van, parked cars), different light, sensor noise later
        today = base.copy()
        draw_spoofer(today, cfg.spoofer.x / res, cfg.spoofer.y / res, res)
        dr = ImageDraw.Draw(today)
        h, w = terrain.gray.shape
        for _ in range(60):
            x, y = self.rng.uniform(0, w), self.rng.uniform(0, h)
            dr.rectangle([x, y, x + max(1, 4.5 / res), y + max(1, 2 / res)],
                         fill=int(self.rng.choice([30, 240, 200])))
        today = today.filter(ImageFilter.GaussianBlur(0.4))
        g = np.asarray(today, np.float32) / 255.0
        self.truth_ground = np.clip(0.9 * g + 0.06, 0, 1).astype(np.float32)
        # true state
        self.t = 0.0
        self.x, self.y = cfg.home
        self.alt = 0.0
        self.heading = self.rng.uniform(0, 360)
        self.speed = 0.0
        self.vx = self.vy = 0.0
        self.battery = 100.0
        self.landed = True
        self.gnss = GnssReceiverModel(cfg.spoofer, self.rng)
        self.sdr = SdrModel(cfg.spoofer, self.rng)
        self.last_frame = None

    # --------------------------------------------------------------- physics
    def apply(self, cmd: Command, dt: float):
        # heading control uses the (biased) compass, so the true heading is off
        target = cmd.heading_deg - self.cfg.compass_bias_deg
        err = (target - self.heading + 540) % 360 - 180
        self.heading = (self.heading + float(np.clip(err, -25 * dt, 25 * dt))) % 360
        dv = cmd.speed_mps - self.speed
        self.speed += float(np.clip(dv, -3 * dt, 3 * dt))
        da = cmd.altitude_m - self.alt
        self.alt += float(np.clip(da, -6 * dt, 6 * dt))
        flying = self.alt > 2.0
        h = math.radians(self.heading)
        gust = self.rng.normal(0, 0.4, 2)
        wx, wy = (np.array(self.cfg.wind_mps) + gust) if flying else (0.0, 0.0)
        sp = self.speed if flying else 0.0
        self.vx = sp * math.sin(h) + wx
        self.vy = -sp * math.cos(h) + wy
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.landed = not flying
        # battery: hover + cruise power
        self.battery -= dt / self.cfg.endurance_s * 100 * (1.0 if flying else 0.02)
        self.t += dt

    # --------------------------------------------------------------- sensors
    def camera(self) -> np.ndarray:
        res = self.terrain.res
        n = self.cfg.frame_px
        f = rotate_sample(self.truth_ground, self.x / res, self.y / res, self.heading, n, 1.0, fill=0.5)
        f = f * self.rng.uniform(0.92, 1.08) + self.rng.normal(0, 0.025, f.shape)
        return np.clip(f, 0, 1).astype(np.float32)

    def sense(self) -> Sensors:
        r = self.rng
        frame = self.camera()
        self.last_frame = frame
        gnss = self.gnss.step(self.t, 1.0, self.x, self.y, self.alt, self.vx, self.vy)
        radio = self.sdr.step(self.x, self.y, self.alt, self.heading)
        return Sensors(
            t=self.t,
            frame=frame,
            heading_deg=(self.heading + self.cfg.compass_bias_deg + r.normal(0, 1.0)) % 360,
            altitude_m=self.alt + r.normal(0, 0.5),
            airspeed_mps=self.speed,
            battery_pct=max(0.0, self.battery),
            gnss=gnss,
            radio=radio,
        )
