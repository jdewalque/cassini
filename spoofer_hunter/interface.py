"""The only data that crosses the boundary between the world and the drone.

Coordinates: local metric frame of the map, x = east (m), y = south (m),
origin at the top-left corner of the map image.  Headings and bearings are
degrees clockwise from north.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class GnssReading:
    """What a raw-measurement receiver (u-blox F9P/X20P class) reports."""
    x: float                 # position the receiver computed (m)
    y: float
    clock_bias_m: float      # receiver clock bias, times c (m)
    clock_drift_mps: float   # receiver clock drift, times c (m/s)
    cn0_dbhz: list           # C/N0 per tracked satellite
    n_sats: int


@dataclass
class RadioReading:
    """What a direction-finding SDR (KrakenSDR class) reports on GPS L1."""
    detected: bool
    rssi_dbm: float
    bearing_rel_deg: float   # direction of arrival relative to the drone nose


@dataclass
class Sensors:
    t: float
    frame: np.ndarray        # downward camera image, body frame, float32 0..1
    heading_deg: float       # magnetometer (noisy, biased)
    altitude_m: float        # barometer
    airspeed_mps: float
    battery_pct: float
    gnss: Optional[GnssReading]
    radio: RadioReading


@dataclass
class Command:
    heading_deg: float
    speed_mps: float
    altitude_m: float
    land: bool = False
    note: str = ""
