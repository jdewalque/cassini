# Spoofer Hunter: drone simulation

A runnable simulation of the "GNSS spoofer hunter" drone (CASSINI hackathon).
Your computer plays the drone: the onboard software runs on it, fed by a fake
world (map, spoofer, radio signals), and a live dashboard shows what happens.

The drone:

1. takes off from home with a georeferenced Copernicus map stored on board;
2. knows where it is by **matching its downward camera to that map** (no GPS needed);
3. chains its photos into a route (**visual odometry**), recognises places it
   already flew over (**loop closure**) and paints every photo into a
   **mosaic** over the map, which shows things the satellite map never saw
   (the spoofer's van, cars);
4. notices that the GNSS position disagrees with the camera, which means **spoofing detected**;
5. locates the spoofer with two independent methods:
   - **GNSS clock**: all fake signals leave one antenna, so the receiver's clock
     bias equals the distance to the spoofer plus a clock offset and drift.
     Knowing its true position from the camera, the drone solves for the
     spoofer position;
   - **SDR direction finding**: bearings to the L1 signal, triangulated;
6. flies an **adaptive orbit** around the latest estimate, re-centring it and
   tightening the radius after each lap, until the 95 % ellipse is below 20 m;
7. optionally overflies the estimate to take a **confirmation photo**, flies
   home on vision only and lands on its pad.

![Dashboard at the end of a mission](docs/demo-3-done.png)

Demo video (48 s): [docs/demo-simulation.mp4](docs/demo-simulation.mp4). Home and
spoofer are placed by clicking, a mission runs at x25, then the same scenario
with an ordinary GPS-trusting drone.

| Zoom on the mosaic: the spoofer's van appears in the drone's photos, not on the map | Ordinary drone trusting GPS: dragged away, its mosaic falls apart |
|---|---|
| ![](docs/demo-4-mosaic-zoom.png) | ![](docs/demo-5-naive-gps.png) |

## Run it

Needs Python 3.10+ with `numpy` and `Pillow` (`tifffile` only to read
float or multi-band GeoTIFFs).

```bash
git clone https://github.com/jdewalque/cassini && cd cassini
pip install -r requirements.txt
python -m spoofer_hunter            # opens http://localhost:8000
```

In the dashboard:

* **Place home** / **Place spoofer**, then click on the map. The scenario resets.
* **Spoofer reach** sets the radius inside which the receiver gets captured.
* **Start**, with speed x1 to x60 (a mission lasts 7 to 12 simulated minutes).
* Scroll to zoom, drag to pan, double-click to fit.
* Tick **Ordinary drone that trusts its GPS** to compare with a normal drone: it
  is dragged hundreds of metres away and its mosaic falls apart.
* Untick **Map matching** to see odometry + loop closure alone (it drifts by
  tens of metres; loop closures pull it back).

Without the dashboard:

```bash
python -m spoofer_hunter --headless --home 600 2300 --spoofer 2100 900
python -m spoofer_hunter --headless --naive-gps
python -m pytest -q tests
```

## Using a real Sentinel-2 map

Put a GeoTIFF (EPSG:4326 or UTM) or a PNG/JPG in `maps/` and choose it in the
**Map** menu. A PNG without georeference uses a sidecar `name.json`
containing `{"resolution_m": 10}`. On a 10 m map, distances, speed and
altitude scale up (fixed-wing class: about 300 m altitude, 25 m/s).

The two files sent on 28 Nov 2026 (`maps/S2_L2A_True_color.tiff`,
`maps/S2_L2A_B08_Raw.tiff`, Turin west, 7.49 to 7.71 °E, 45.03 to 45.15 °N) **contain
only zeros**: the georeference is fine but the pixels are empty, so the
dashboard shows an error. To re-export them from the Copernicus Browser:
pick a date where the image is visible on screen with low cloud cover, then
Download, Analytical, format TIFF (8 or 16 bit), resolution HIGH, layer True color
(and B08). Drop the new files in `maps/` with the same names.

## Code layout

```
spoofer_hunter/
  interface.py      the ONLY data crossing the world/drone boundary (Sensors, Command)
  imaging.py        bilinear sampling, rotation, NCC, phase correlation (numpy)
  world/            the fake universe (the drone never imports it)
    terrain.py      synthetic grey countryside, GeoTIFF/PNG loader
    spoofer.py      spoofer, GNSS receiver under spoofing (drag-off), SDR model
    world.py        true physics with wind, camera, compass, battery
  drone/            the onboard software (what would run on a Jetson)
    vision.py       odometry, map matching, loop closure, mosaic
    locate.py       GNSS clock localisation, bearing triangulation, fusion
    brain.py        Kalman filter, spoofing detection, mission state machine,
                    adaptive orbit, wind compensation, geofence
  sim.py            connects world + drone, scores against the hidden truth
  server.py         local web server (standard library)
  dashboard/        index.html, app.js, style.css
tests/              unit tests + full mission test
```

A test checks that `drone/` never imports `world/`: the onboard code only sees
camera frames, compass, barometer, GNSS receiver output and SDR output.

## Results (synthetic map, 14 random home/spoofer placements)

| | |
|---|---|
| Missions completed and landed | 14 / 14, 6 to 9 simulated minutes |
| Spoofer position error | median 8 m, worst 16 m (95 % ellipse about 19 x 10 m) |
| Drone position error (camera + map) | about 1 m on average, 17 m worst moment |
| Landing error on the home pad | under 1.5 m |
| Same drone without map matching | about 28 m average drift, spoofer at about 31 m |
| Ordinary drone that trusts GPS | hundreds of metres off (up to 2.5 km), spoofer wrong by 100 m to 1 km |

These numbers are **optimistic**. The camera and the map come from the same
image (only light, noise and a few new objects differ), the ground is flat,
there is no GNSS multipath and the SDR bearings have independent errors. A real
drone matching against Sentinel-2 (10 m pixels) would need a coarser
altitude or a high-resolution orthophoto, a learned matcher (LoFTR,
LightGlue) for seasons and shadows, and real clock and antenna data.
