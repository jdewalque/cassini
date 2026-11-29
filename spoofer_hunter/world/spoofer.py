"""The fake spoofer and what the drone's sensors see of it.

Physical model (same as the earlier study in project files,
satellites-leurres/simulation_leurrage.py):

* The spoofer is a GNSS simulator behind ONE antenna.  Every fake satellite
  signal leaves that antenna, so every pseudorange the drone measures carries
  the same extra term |drone - spoofer|.  The receiver cannot tell it from its
  own clock error: its *clock bias* output = distance to spoofer + clock.
* Likewise the receiver's *clock drift* output = rate of change of that
  distance + the oscillator frequency error.
* Inside the capture radius the receiver locks on the fake signals and its
  position is dragged away slowly (the classic "drag-off" attack).
* The SDR sees the L1 carrier power (RSSI) and its direction of arrival.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..interface import GnssReading, RadioReading


@dataclass
class SpooferConfig:
    x: float
    y: float
    capture_radius_m: float = 900.0
    antenna_height_m: float = 4.0
    eirp_dbm: float | None = None     # EIRP on L1; None = just enough to capture at capture_radius_m
    drag_speed_mps: float = 2.5       # how fast the fake position walks away
    drag_heading_deg: float = 230.0
    max_drag_m: float = 4000.0


    def __post_init__(self):
        # report section 5: the fake signal must arrive ~8 dB above the real
        # GPS (-128.5 dBm), i.e. about -120 dBm, to capture a receiver. The
        # power and the capture radius are therefore the same thing.
        if self.eirp_dbm is None:
            self.eirp_dbm = -120.0 + 20 * math.log10(self.capture_radius_m) + 36.4


class GnssReceiverModel:
    """Raw-measurement GNSS receiver on the drone, as seen from the world."""

    def __init__(self, spoofer: SpooferConfig, rng: np.random.Generator,
                 clock_freq_mps: float = 85.0, freq_random_walk: float = 0.02):
        self.sp = spoofer
        self.rng = rng
        self.clock_phase = rng.uniform(-5e4, 5e4)  # c * clock offset (m)
        self.clock_freq = clock_freq_mps            # c * frequency error (m/s), TCXO ~0.3 ppm
        self.q = freq_random_walk                   # m/s per sqrt(s)
        self.captured = False
        self.anchor = None
        self.t_cap = 0.0
        self.seg_offset = 0.0
        self.prev_range = None

    def range_to_spoofer(self, x, y, alt):
        dz = alt - self.sp.antenna_height_m
        return math.sqrt((x - self.sp.x) ** 2 + (y - self.sp.y) ** 2 + dz * dz)

    def step(self, t, dt, x, y, alt, vx, vy) -> GnssReading:
        r = self.rng
        self.clock_freq += r.normal(0, self.q * math.sqrt(dt))
        self.clock_phase += self.clock_freq * dt
        d = self.range_to_spoofer(x, y, alt)
        # hysteresis so the lock does not flicker at the edge
        if not self.captured and d < self.sp.capture_radius_m:
            self.captured = True
            self.anchor = (x, y)
            self.t_cap = t
            self.seg_offset = r.uniform(-3e5, 3e5)   # spoofer's own time offset
        elif self.captured and d > self.sp.capture_radius_m * 1.08:
            self.captured = False
        if self.captured:
            walked = min(self.sp.drag_speed_mps * (t - self.t_cap), self.sp.max_drag_m)
            h = math.radians(self.sp.drag_heading_deg)
            fx = self.anchor[0] + walked * math.sin(h) + r.normal(0, 1.2)
            fy = self.anchor[1] - walked * math.cos(h) + r.normal(0, 1.2)
            dx, dy, dz = x - self.sp.x, y - self.sp.y, alt - self.sp.antenna_height_m
            d_dot = (dx * vx + dy * vy) / max(d, 1.0)
            bias = d + self.clock_phase + self.seg_offset + r.normal(0, 0.6)
            drift = d_dot + self.clock_freq + r.normal(0, 0.06)
            n = 10
            cn0 = list(np.round(47.5 + r.normal(0, 0.4, n), 1))  # suspiciously flat
            return GnssReading(fx, fy, bias, drift, cn0, n)
        # authentic sky
        n = int(r.integers(8, 13))
        cn0 = list(np.round(r.uniform(33, 49, n), 1))
        return GnssReading(x + r.normal(0, 1.8), y + r.normal(0, 1.8),
                           self.clock_phase + r.normal(0, 0.6),
                           self.clock_freq + r.normal(0, 0.06), cn0, n)


class SdrModel:
    """Direction-finding SDR (5-element array) listening on GPS L1."""

    def __init__(self, spoofer: SpooferConfig, rng: np.random.Generator,
                 bearing_sigma_deg: float = 6.0, outlier_prob: float = 0.08,
                 sensitivity_dbm: float = -132.0):
        # -132 dBm: the SDR correlates with the C/A codes (report section 5,
        # +33 dB of processing gain over -108 dBm of noise, ~10 dB margin).
        # That is 12 dB below the capture level: the drone can HEAR the
        # spoofer up to about 4x the radius where it gets captured.
        self.sp = spoofer
        self.rng = rng
        self.sig = bearing_sigma_deg
        self.p_out = outlier_prob
        self.sens = sensitivity_dbm

    def step(self, x, y, alt, heading_true_deg) -> RadioReading:
        r = self.rng
        dz = alt - self.sp.antenna_height_m
        d = math.sqrt((x - self.sp.x) ** 2 + (y - self.sp.y) ** 2 + dz * dz)
        # free-space loss at 1575.42 MHz: 20log10(d) + 36.4 dB
        rssi = self.sp.eirp_dbm - (20 * math.log10(max(d, 1.0)) + 36.4) + r.normal(0, 4.0)
        if rssi < self.sens:
            return RadioReading(False, rssi, 0.0)
        true_b = math.degrees(math.atan2(self.sp.x - x, -(self.sp.y - y)))
        # weaker signal -> noisier bearing and more multipath outliers
        weak = max(0.0, -118.0 - rssi)                     # dB below a comfortable level
        sig = min(35.0, self.sig * 10 ** (weak / 20))
        p_out = min(0.35, self.p_out * 10 ** (weak / 20))
        if r.random() < p_out:               # multipath reflection
            b = true_b + r.uniform(-90, 90)
        else:
            b = true_b + r.normal(0, sig)
        rel = (b - heading_true_deg + 540) % 360 - 180
        return RadioReading(True, rssi, rel)
