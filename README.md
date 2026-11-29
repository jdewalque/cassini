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
4. notices that the GNSS position disagrees with the camera by more than
   50 m (and that all satellites have the same C/N0): **spoofing detected**;
5. follows the 7-step pipeline of the project report *Chasseur de leurres
   GNSS* (it does not know where the spoofer is):
   - **circle 1** (110 m radius, about 1 min): on a circle the distance to the
     spoofer goes up and down once per lap, so the receiver's clock drift
     oscillates and its phase gives the **direction** of the spoofer (linear
     least squares with an affine clock drift, report section 2). The SDR
     measures the same direction by radio;
   - **circle 2**, 1.5 km perpendicular to that direction: the two
     directions cross, giving a first position;
   - **refinement**: Gauss-Newton on all clock bias and drift data plus the SDR
     bearings, with a 95 % ellipse (section 3). If the ellipse is over 50 m, a
     3rd (and at most a 4th) circle closer to the estimate, but **never within
     500 m** of it;
6. flies home on vision only, lands on its pad and writes the **report for
   the authorities** (position, ellipse, type of attack, fake position
   broadcast, estimated transmit power, time).

**Minimum distance to the spoofer** (dashboard slider, `--min-distance` on the
command line, default 500 m as in the report): once two circles have crossed
their bearings, the drone never flies closer than this to its *estimate*: the
3rd/4th circles are placed so that the whole circle stays outside (the drone
joins the circle at its point nearest to the estimate and the centre lies
further out; if the estimate moves during the circle, the circle slides
outwards with it), and a
keep-away guard makes it slide along the ring instead of crossing it (also on
the way home, unless home itself is inside the ring). The "Closest to spoofer"
box shows how close it really came. Measured on 5 placements:

| Setting | Real closest approach |
|---|---|
| 300 m | 298 to 358 m |
| 500 m | 461 to 533 m |
| 1000 m | 950 to 1128 m |
| 2000 m | 1861 to 2641 m |

It can go a little below the setting because it only knows the estimate
(error 20 to 90 m). Before the 2nd circle it does not know where the spoofer
is, so circles 1 and 2 are not limited: if home or the 2nd circle is close to
the spoofer, so is the drone. Spoofer error stays 17 to 89 m for all settings;
a large distance gives a smaller angle between circles, so slightly larger ellipses.
(Before this setting the 3rd circle was centred 500 m from the estimate, so the
drone actually came within about 300 m.)

**Without the radio** (untick *Radio direction finder (SDR) on board*, or
`--no-radio`): the drone uses only the clock of its GNSS receiver. Inside the
spoofed zone this is enough: on 12 runs the error is 21 m median (73 m worst)
against 35 m (105 m) with the radio, because the SDR bearings (6 degrees noise,
multipath) add little to the clock (about 1 degree per circle). On the 17 km
Sentinel-2 map: 13 m without radio, 10 m with. But if home is outside the
spoofed zone, the drone without radio hears nothing and reports no position
fix: the radio is what lets it find the zone from outside.

An optional overflight of the estimate (to photograph the spoofer) exists in
the dashboard; it is off by default because it means approaching the spoofer.

![Dashboard at the end of a mission](docs/demo-3-done.png)

Demo video (captions in French, one per pipeline step): [docs/demo-simulation.mp4](docs/demo-simulation.mp4).
Part 1: home and spoofer are placed by clicking, then the mission runs at x10
with a caption for each step of the report. Part 2 is a comparison: the same scenario with
an ordinary drone that trusts its GPS.

| During the mission: measurement circles and their directions | Ordinary drone trusting GPS: dragged away |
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
* **Spoofer reach** sets the radius inside which the receiver gets captured (default 3.5 km, so home is inside it).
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

## Starting outside the spoofed zone

The spoofer's power and its capture radius are tied together (report section
5): to capture a receiver the fake signal must arrive at about -120 dBm, so
`EIRP = -120 dBm + free-space loss(capture radius)` (about -24 dBm for 1 km).
The SDR correlates with the C/A codes and hears the signal down to about
-132 dBm, i.e. **up to about 4 times the capture radius**, with a bearing that
gets noisier as the signal weakens (6 degrees when strong, up to 20 degrees, weaker
bearings are ignored). So:

* start inside the zone: GNSS clock + radio from circle 1;
* start outside but within about 4x the radius: radio bearings only, the
  drone triangulates, flies closer (never within 500 m), gets captured and
  then uses the GNSS clock too (example: 1 km radius, 3 km away: 40 m error);
* start farther: nothing is heard, the drone moves 1.5 km in a new direction
  per circle to listen, and reports "no position fix" or only a vague
  "search zone" if the few bearings it got are too weak.

In practice the launch point would come from public reports of the
affected area (GPSJam, pilots' reports, ADS-B), which already locate a
spoofer to within 20 to 40 km.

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

## Results (synthetic 4.8 km map, 14 random placements, spoofer 2 to 3.4 km from home)

| | |
|---|---|
| Missions completed and landed | 14 / 14, 12 to 16 simulated minutes |
| Spoofer position error | median 34 m (about 1.2 % of the distance), worst 89 m |
| 95 % ellipse | about 75 x 30 m; contains the truth in 11 of 14 runs |
| Direction per circle (GNSS clock) | typically 0.5 to 2 degrees |
| Drone position error (camera + map) | about 1 m on average, 22 m worst moment |
| Landing error on the home pad | under 3 m |
| Ordinary drone that trusts GPS | dragged kilometres away, no estimate, does not get home |

The report's own simulation (13 m at 3 km, 0.35 degree per circle) assumed a
perfect drone velocity. Here the velocity comes from the camera, frame to
frame, and the compass has a 1.5 degree bias (learned and removed against the
map, but not perfectly): about 1 degree per circle remains, i.e. 30 to 50 m at
3 km. Better velocity (IMU fusion, 10 Hz) and an OCXO clock are the levers.

Differences with the report that remain: 1 Hz measurements instead of 10 Hz,
no carrier phase, no Galileo OSNMA or GNSS-vs-image velocity check, simple
image correlation instead of SuperPoint + LightGlue, no DEM.

These numbers are **optimistic**. The camera and the map come from the same
image (only light, noise and a few new objects differ), the ground is flat,
there is no GNSS multipath and the SDR bearings have independent errors. A real
drone matching against Sentinel-2 (10 m pixels) would need a coarser
altitude or a high-resolution orthophoto, a learned matcher (LoFTR,
LightGlue) for seasons and shadows, and real clock and antenna data.
