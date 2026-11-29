"""Local web server: runs the simulation in a background thread and serves
the live dashboard at http://localhost:8000 (standard library only)."""
from __future__ import annotations

import json
import os
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .sim import MAPS_DIR, Scenario, Simulation
from .world.terrain import MapError, list_maps

DASH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard")


class Runner:
    def __init__(self):
        self.lock = threading.Lock()
        self.sim = None
        self.running = False
        self.speed = 10.0
        self.error = None
        self.scenario = Scenario()
        self.cache = {}
        self.load(self.scenario)
        threading.Thread(target=self._loop, daemon=True).start()

    def load(self, sc: Scenario):
        try:
            sim = Simulation(sc)
        except MapError as e:
            self.error = str(e)
            return False
        except Exception as e:  # noqa
            traceback.print_exc()
            self.error = f"could not build the scenario: {e}"
            return False
        with self.lock:
            self.sim = sim
            self.scenario = sc
            self.running = False
            self.error = None
            self.cache = {}
        return True

    def _loop(self):
        budget = 0.0
        last = time.time()
        while True:
            now = time.time()
            dt = now - last
            last = now
            with self.lock:
                sim, run, spd = self.sim, self.running, self.speed
            if run and sim and not sim.done:
                budget += dt * spd / sim.DT
                n = 0
                t0 = time.time()
                while budget >= 1 and time.time() - t0 < 0.15:
                    sim.step()
                    budget -= 1
                    n += 1
                    if sim.done:
                        break
                budget = min(budget, 3)
            else:
                budget = 0
            time.sleep(0.02)

    def png(self, kind):
        sim = self.sim
        if kind == "map":
            key = ("map", id(sim.terrain), id(sim))
            if key not in self.cache:
                self.cache[key] = sim.map_png()
            return self.cache[key]
        if kind == "mosaic":
            v = sim.drone.vision.version
            key = ("mosaic", id(sim))
            c = self.cache.get(key)
            if c is None or c[0] != v:
                c = (v, sim.mosaic_png())
                self.cache[key] = c
            return c[1]
        if kind == "frame":
            return sim.frame_png()
        if kind == "confirm":
            return sim.confirm_png()
        return None


RUNNER: Runner | None = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        R = RUNNER
        try:
            if u.path in ("/", "/index.html"):
                return self._file("index.html", "text/html; charset=utf-8")
            if u.path in ("/app.js", "/style.css"):
                return self._file(u.path[1:], "text/javascript" if u.path.endswith("js") else "text/css")
            if u.path == "/api/maps":
                return self._send(200, list_maps(MAPS_DIR))
            if u.path == "/api/state":
                since = int(q.get("since", ["0"])[0])
                snap = R.sim.snapshot(since)
                snap.update({"running": R.running, "speed": R.speed, "error": R.error})
                return self._send(200, snap)
            if u.path.startswith("/api/") and u.path.endswith(".png"):
                data = R.png(u.path[5:-4])
                if data is None:
                    return self._send(404, {"error": "not available"})
                return self._send(200, data, "image/png")
        except Exception as e:  # noqa
            traceback.print_exc()
            return self._send(500, {"error": str(e)})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length", 0))
        try:
            data = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return self._send(400, {"error": "bad json"})
        R = RUNNER
        if u.path == "/api/scenario":
            cur = R.scenario
            map_id = data.get("map_id", cur.map_id)
            same_map = map_id == cur.map_id
            sc = Scenario(
                map_id=map_id,
                home=tuple(data["home"]) if data.get("home") else (cur.home if same_map else None),
                spoofer=tuple(data["spoofer"]) if data.get("spoofer") else (cur.spoofer if same_map else None),
                capture_radius_m=float(data["capture_radius_m"]) if data.get("capture_radius_m") else
                (cur.capture_radius_m if same_map else None),
                use_map_matching=bool(data.get("use_map_matching", cur.use_map_matching)),
                naive_gps=bool(data.get("naive_gps", cur.naive_gps)),
                confirm_pass=bool(data.get("confirm_pass", cur.confirm_pass)),
                use_radio=bool(data.get("use_radio", cur.use_radio)),
                seed=int(data.get("seed", cur.seed)),
                min_distance_m=float(max(150.0, min(5000.0, float(data.get("min_distance_m",
                                                                            cur.min_distance_m))))),
            )
            ok = R.load(sc)
            return self._send(200 if ok else 400, {"ok": ok, "error": R.error})
        if u.path == "/api/control":
            a = data.get("action")
            with R.lock:
                if "speed" in data:
                    R.speed = float(max(0.25, min(200, data["speed"])))
                if a == "start":
                    R.running = True
                elif a == "pause":
                    R.running = False
            if a == "step":
                R.sim.step()
            if a == "reset":
                R.load(R.scenario)
            return self._send(200, {"ok": True, "running": R.running, "speed": R.speed})
        self._send(404, {"error": "not found"})

    def _file(self, name, ctype):
        with open(os.path.join(DASH, name), "rb") as f:
            self._send(200, f.read(), ctype)


def serve(port=8000, open_browser=True):
    global RUNNER
    print("Building the map and the scenario...")
    RUNNER = Runner()
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://localhost:{port}"
    print(f"Dashboard: {url}   (Ctrl+C to stop)")
    if open_browser:
        try:
            import webbrowser
            webbrowser.open(url)
        except Exception:  # noqa
            pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("bye")
