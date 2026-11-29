"""Command line.

    python -m spoofer_hunter                 # live dashboard on http://localhost:8000
    python -m spoofer_hunter --headless      # run one mission in the terminal
    python -m spoofer_hunter --headless --home 600 2300 --spoofer 2100 900
    python -m spoofer_hunter --headless --map my_sentinel2.tif
"""
import argparse
import json

from .sim import Scenario, Simulation
from .world.terrain import MapError


def main():
    p = argparse.ArgumentParser(prog="spoofer_hunter", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--headless", action="store_true", help="no dashboard, print the result")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--map", default="synthetic", help="'synthetic' or a file name inside maps/")
    p.add_argument("--home", type=float, nargs=2, metavar=("X", "Y"), help="metres from the top-left corner")
    p.add_argument("--spoofer", type=float, nargs=2, metavar=("X", "Y"))
    p.add_argument("--capture-radius", type=float)
    p.add_argument("--no-map-matching", action="store_true", help="odometry + loop closure only")
    p.add_argument("--naive-gps", action="store_true", help="an ordinary drone that trusts GNSS")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--no-radio", action="store_true", help="drone without SDR: GNSS clock only")
    p.add_argument("--min-distance", type=float, default=500.0,
                   help="never fly closer than this (m) to the spoofer estimate")
    a = p.parse_args()
    if not a.headless:
        from .server import serve
        serve(a.port, not a.no_browser)
        return
    sc = Scenario(map_id=a.map, home=tuple(a.home) if a.home else None,
                  spoofer=tuple(a.spoofer) if a.spoofer else None,
                  capture_radius_m=a.capture_radius, use_map_matching=not a.no_map_matching,
                  naive_gps=a.naive_gps, seed=a.seed, min_distance_m=a.min_distance,
                  use_radio=not a.no_radio)
    try:
        sim = Simulation(sc)
    except MapError as e:
        raise SystemExit(f"Map error: {e}")
    res = sim.run_headless()
    for e in sim.drone.events:
        print(f"[{e['t']:6.0f} s] {e['msg']}")
    print(json.dumps(res, indent=2, default=lambda x: round(float(x), 1)))


if __name__ == "__main__":
    main()
