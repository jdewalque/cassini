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
5. **never flies towards the spoofer** (it does not know where it is). It
   stays within 800 m of home and flies **small measurement circles (25 m
   radius)**. On a circle the distance to the spoofer goes up and down once
   per lap, so the GNSS clock drift reveals the **direction** of the spoofer
   (all fake signals leave one antenna). The SDR measures the same direction
   by radio;
6. after each circle it moves a few hundred metres, still near home, to the
   spot where a new direction will best cross the previous ones; the
   directions cross, which gives a position with a **95 % confidence ellipse**;
7. when the ellipse is small enough (or after 8 circles) it flies home on
   vision only and lands on its pad.

An optional overflight of the estimate (to photograph the spoofer) exists in
the dashboard; it is off by default because it means approaching the spoofer.

![Dashboard at the end of a mission](docs/demo-3-done.png)

Demo video (92 s, captions in French): [docs/demo-simulation.mp4](docs/demo-simulation.mp4).
Part 1: home and spoofer are placed by clicking, then the mission runs at x10
with a caption for each step. Part 2 is a comparison: the same scenario with
an ordinary drone that trusts its GPS.

| During the survey: circles 1 to 3 and their directions | Ordinary drone trusting GPS: dragged 3.6 km away |
|---|---|
| ![](docs/demo-2-survey.png) | ![](docs/demo-5-naive-gps.png) |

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
* **Spoofer reach** sets the radius inside which the receiver gets captured (default 2.5 km, so home is inside it).
* **Start**, with speed x1 to x60 (a mission lasts 7 to 12 simulated minutes).
* Scroll to zoom, drag to pan, double-click to fit.
* Tick **Ordinary drone that trusts its GPS** to compare with a normal drone: it
  is dragged hundreds of metres away and its mosaic falls apart.
* The caption at the top left explains each step (FR / EN menu).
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

## Results (synthetic map, 14 random placements, spoofer 1 to 2 km from home)

| | |
|---|---|
| Missions completed and landed | 14 / 14, 4 to 11 simulated minutes |
| Spoofer position error | median 26 m (about 2 % of the distance), worst 110 m |
| Confidence ellipse | about 60 x 12 m, long along the line of sight; contains the truth in 12 of 14 runs |
| Drone position error (camera + map) | about 1 m on average, 20 m worst moment |
| Landing error on the home pad | about 2 m at most |
| Ordinary drone that trusts GPS | dragged kilometres away, no estimate, does not get home |

From near home the **direction** is very precise (1 to 3 degrees per circle)
but the **distance** is less so, because all circles are seen from almost the same
angle: hence the long, thin ellipse. A wider survey area, or a second drone or
ground station a few km away, would shrink it.

These numbers are **optimistic**. The camera and the map come from the same
image (only light, noise and a few new objects differ), the ground is flat,
there is no GNSS multipath and the SDR bearings have independent errors. A real
drone matching against Sentinel-2 (10 m pixels) would need a coarser
altitude or a high-resolution orthophoto, a learned matcher (LoFTR,
LightGlue) for seasons and shadows, and real clock and antenna data.
