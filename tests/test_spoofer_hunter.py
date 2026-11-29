import ast
import math
import os

import numpy as np

from spoofer_hunter.drone.locate import BearingLocator, ClockRangeLocator
from spoofer_hunter.drone.vision import VisualNav
from spoofer_hunter.imaging import rotate_sample
from spoofer_hunter.sim import Scenario, Simulation
from spoofer_hunter.world.terrain import synthetic_terrain

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_drone_code_never_imports_the_world():
    """The onboard software must only see sensors, never the simulator."""
    folder = os.path.join(ROOT, "spoofer_hunter", "drone")
    for f in os.listdir(folder):
        if f.endswith(".py"):
            tree = ast.parse(open(os.path.join(folder, f)).read())
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    assert "world" not in (node.module or ""), f
                    assert "sim" != (node.module or ""), f


def test_odometry_and_map_matching():
    T = synthetic_terrain(size_px=800, seed=2)
    v = VisualNav(T.gray, T.res, 96)
    rng = np.random.default_rng(0)
    x, y, h = 800.0, 700.0, 37.0
    f1 = rotate_sample(T.gray, x / T.res, y / T.res, h, 96)
    f2 = rotate_sample(T.gray, (x + 9) / T.res, (y - 5) / T.res, h, 96)
    v.odometry(v.crop(v.north_up(f1, h)))
    dx, dy, _ = v.odometry(v.crop(v.north_up(f2, h)), (8.0, -4.0))
    assert abs(dx - 9) < 2 and abs(dy + 5) < 2
    m = v.map_match(v.crop(v.north_up(f2, h)), x + 30, y + 20, 20.0)
    assert m["ok"] and math.hypot(m["x"] - (x + 9), m["y"] - (y - 5)) < 3


def test_clock_and_bearing_localisation_on_a_circle():
    rng = np.random.default_rng(1)
    s = np.array([400.0, -250.0])
    clock = ClockRangeLocator(dz=100.0)
    bear = BearingLocator()
    for k in range(200):
        a = k / 200 * 2 * math.pi
        p = np.array([300 * math.cos(a), 300 * math.sin(a)])
        v = 12 * np.array([-math.sin(a), math.cos(a)])
        d = p - s
        r = math.sqrt(d @ d + 100 ** 2)
        clock.add(k, *p, *v, r + 5e4 + 80 * k + rng.normal(0, 1), (d @ v) / r + 80 + rng.normal(0, 0.05), 1, 1.0)
        b = math.degrees(math.atan2(s[0] - p[0], -(s[1] - p[1]))) + rng.normal(0, 5)
        bear.add(*p, b)
    est, _ = clock.solve([(0.0, 0.0), (500.0, 500.0)])
    assert np.hypot(*(est - s)) < 10
    est, _ = bear.solve()
    assert np.hypot(*(est - s)) < 20


def test_full_mission():
    sim = Simulation(Scenario(seed=1))
    out = sim.run_headless()
    assert out["phase"] == "DONE"
    assert out["spoofer_error_m"] < 150     # spoofer ~3 km away, never approached within 500 m
    assert out["landing_error_m"] < 10
    assert out["mean_nav_error_m"] < 10
