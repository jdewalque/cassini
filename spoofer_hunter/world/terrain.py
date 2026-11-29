"""Maps: a synthetic grey countryside, or a real Sentinel-2 GeoTIFF/PNG.

A ``Terrain`` holds the *reference map* the drone carries on board
(``gray``, what it matches against) and a display image (``rgb``).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


class MapError(Exception):
    pass


@dataclass
class Terrain:
    name: str
    gray: np.ndarray            # float32 HxW in 0..1, onboard reference map
    rgb: np.ndarray             # uint8 HxWx3 for display
    res: float                  # metres per pixel (square)
    geo: Optional[dict] = None  # lon0, lat0, dlon, dlat per pixel (if georeferenced)
    notes: list = field(default_factory=list)

    @property
    def size_m(self):
        h, w = self.gray.shape
        return w * self.res, h * self.res

    def lonlat(self, x, y):
        if not self.geo:
            return None
        g = self.geo
        return (g["lon0"] + (x / self.res) * g["dlon"],
                g["lat0"] + (y / self.res) * g["dlat"])


# ----------------------------------------------------------------- synthetic
def _value_noise(rng, h, w, cell):
    gh, gw = h // cell + 2, w // cell + 2
    g = (rng.random((gh, gw)) * 255).astype(np.uint8)
    im = Image.fromarray(g).resize((gw * cell, gh * cell), Image.BICUBIC)
    return np.asarray(im, np.float32)[:h, :w] / 255.0


def synthetic_terrain(size_px: int = 1500, res: float = 2.0, seed: int = 4) -> Terrain:
    """Grey countryside: fields with plough lines, woods, a river, roads and
    villages.  Rich enough in texture for image matching, like real land."""
    rng = np.random.default_rng(seed)
    H = W = size_px
    # --- fields: Voronoi cells computed on a coarse grid
    k = 4
    h4, w4 = H // k, W // k
    n_fields = int(size_px * size_px / 9000)
    sx = rng.uniform(0, w4, n_fields)
    sy = rng.uniform(0, h4, n_fields)
    yy, xx = np.mgrid[0:h4, 0:w4].astype(np.float32)
    lab = np.zeros((h4, w4), np.int32)
    best = np.full((h4, w4), np.inf, np.float32)
    for i in range(n_fields):
        d = (xx - sx[i]) ** 2 + (yy - sy[i]) ** 2
        m = d < best
        best[m] = d[m]
        lab[m] = i
    lab = np.asarray(Image.fromarray(lab.astype(np.int32)).resize((W, H), Image.NEAREST))
    tone = rng.uniform(0.32, 0.72, n_fields).astype(np.float32)
    ang = rng.uniform(0, np.pi, n_fields).astype(np.float32)
    period = rng.uniform(5, 14, n_fields).astype(np.float32)
    amp = rng.uniform(0.01, 0.06, n_fields).astype(np.float32)
    forest = rng.random(n_fields) < 0.14
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    phase = (X * np.cos(ang)[lab] + Y * np.sin(ang)[lab]) / period[lab]
    img = tone[lab] + amp[lab] * np.sin(2 * np.pi * phase)
    del phase
    fine = _value_noise(rng, H, W, 3) - 0.5
    mid = _value_noise(rng, H, W, 25) - 0.5
    big = _value_noise(rng, H, W, 180) - 0.5
    fmask = forest[lab]
    img = np.where(fmask, 0.22 + 0.25 * fine + 0.1 * mid, img + 0.05 * fine + 0.06 * mid)
    img += 0.10 * big
    # field edges (hedges / tracks)
    edge = np.zeros((H, W), bool)
    edge[1:, :] |= lab[1:, :] != lab[:-1, :]
    edge[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    img[edge] = img[edge] * 0.75
    pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    dr = ImageDraw.Draw(pil)

    def wander(n_pts, step, start, heading, turn):
        pts = [start]
        h = heading
        for _ in range(n_pts):
            h += rng.normal(0, turn)
            x, y = pts[-1]
            pts.append((x + step * math.cos(h), y + step * math.sin(h)))
        return pts

    # river
    river = wander(60, size_px / 40, (-20, rng.uniform(0.3, 0.7) * H), rng.normal(0, 0.2), 0.25)
    dr.line(river, fill=40, width=max(6, int(16 / res * 2)), joint="curve")
    # roads
    for _ in range(7):
        side = rng.integers(4)
        if side == 0:
            st, hd = (rng.uniform(0, W), -10), math.pi / 2
        elif side == 1:
            st, hd = (-10, rng.uniform(0, H)), 0.0
        elif side == 2:
            st, hd = (rng.uniform(0, W), H + 10), -math.pi / 2
        else:
            st, hd = (W + 10, rng.uniform(0, H)), math.pi
        road = wander(40, size_px / 25, st, hd + rng.normal(0, 0.3), 0.12)
        dr.line(road, fill=int(rng.uniform(175, 215)), width=max(3, int(8 / res)), joint="curve")
    # villages
    for _ in range(9):
        cx, cy = rng.uniform(0.05, 0.95, 2) * [W, H]
        for _ in range(rng.integers(15, 45)):
            bx, by = cx + rng.normal(0, 30), cy + rng.normal(0, 30)
            bw, bh = rng.uniform(4, 11), rng.uniform(4, 9)
            dr.rectangle([bx, by, bx + bw, by + bh], fill=int(rng.choice([230, 120, 200, 90])))
            dr.rectangle([bx + bw, by + 1, bx + bw + 2, by + bh + 2], fill=35)  # shadow
    pil = pil.filter(ImageFilter.GaussianBlur(0.6))
    gray = np.asarray(pil, np.float32) / 255.0
    rgb = np.repeat((gray * 255).astype(np.uint8)[..., None], 3, axis=2)
    return Terrain("Synthetic grey map", gray, rgb, res)


# ----------------------------------------------------------------- real maps
def _stretch(a: np.ndarray) -> np.ndarray:
    v = a[np.isfinite(a)]
    v = v[v != 0]
    if v.size < 100:
        raise MapError("image contains only zeros / no-data")
    lo, hi = np.percentile(v, [1, 99])
    if hi - lo < 1e-9:
        raise MapError("image is flat (a single value everywhere)")
    out = (a - lo) / (hi - lo)
    out[~np.isfinite(out)] = 0
    return np.clip(out, 0, 1).astype(np.float32)


def _read_any(path):
    tags = {}
    try:
        import tifffile  # optional, handles float / multi-band GeoTIFFs best
        if path.lower().endswith((".tif", ".tiff")):
            with tifffile.TiffFile(path) as tf:
                p = tf.pages[0]
                for code in (33550, 33922, 34735):
                    t = p.tags.get(code)
                    if t is not None:
                        tags[code] = t.value
                return p.asarray().astype(np.float32), tags
    except ImportError:
        pass
    im = Image.open(path)
    try:
        for code in (33550, 33922, 34735):
            if code in im.tag_v2:
                tags[code] = im.tag_v2[code]
    except AttributeError:
        pass
    if im.mode not in ("F", "L", "RGB", "I", "I;16"):
        im = im.convert("RGB")
    return np.asarray(im).astype(np.float32), tags


def load_map(path: str, target_res: Optional[float] = None) -> Terrain:
    """Load a Sentinel-2 export (GeoTIFF in EPSG:4326 or UTM) or a plain
    PNG/JPG with a sidecar ``<name>.json`` giving ``{"resolution_m": 10}``."""
    arr, tags = _read_any(path)
    if arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[2] not in (3, 4):
        arr = np.moveaxis(arr, 0, 2)
    notes = []
    if arr.ndim == 3:
        bands = arr[..., :3]
        try:
            rgbf = np.stack([_stretch(bands[..., i]) for i in range(3)], axis=2)
        except MapError as e:
            raise MapError(f"{os.path.basename(path)}: {e}. The Copernicus Browser export "
                           "is empty: re-export a date where the image is visible.")
        gray = rgbf.mean(axis=2)
    else:
        try:
            gray = _stretch(arr)
        except MapError as e:
            raise MapError(f"{os.path.basename(path)}: {e}. The Copernicus Browser export "
                           "is empty: re-export a date where the image is visible.")
        rgbf = np.repeat(gray[..., None], 3, axis=2)

    h, w = gray.shape
    geo = None
    res_x = res_y = None
    if 33550 in tags and 33922 in tags:
        sx, sy = float(tags[33550][0]), float(tags[33550][1])
        tp = tags[33922]
        X0, Y0 = float(tp[3]), float(tp[4])
        if abs(sx) < 1.0:  # degrees (EPSG:4326)
            lat_c = Y0 - sy * h / 2
            res_x = sx * 111_320 * math.cos(math.radians(lat_c))
            res_y = sy * 110_574
            geo = {"lon0": X0, "lat0": Y0, "dlon": sx, "dlat": -sy}
        else:              # projected metres (UTM)
            res_x, res_y = sx, sy
            notes.append("projected CRS: lat/lon display disabled")
    else:
        side = os.path.splitext(path)[0] + ".json"
        r = 10.0
        if os.path.exists(side):
            with open(side) as f:
                r = float(json.load(f).get("resolution_m", 10.0))
        else:
            notes.append("no georeference found, assuming 10 m/pixel")
        res_x = res_y = r
    res = target_res or max(res_x, res_y)
    nw, nh = int(round(w * res_x / res)), int(round(h * res_y / res))
    if (nw, nh) != (w, h):
        gray = np.asarray(Image.fromarray(gray).resize((nw, nh), Image.BILINEAR), np.float32)
        rgbf = np.stack([np.asarray(Image.fromarray(rgbf[..., i]).resize((nw, nh), Image.BILINEAR))
                         for i in range(3)], axis=2)
        if geo:
            geo["dlon"] *= w / nw
            geo["dlat"] *= h / nh
        notes.append(f"resampled to square {res:.1f} m pixels")
    rgb = (np.clip(rgbf, 0, 1) * 255).astype(np.uint8)
    return Terrain(os.path.basename(path), gray.astype(np.float32), rgb, float(res), geo, notes)


def list_maps(folder: str):
    out = [{"id": "synthetic", "label": "Synthetic grey map (4.8 km, 2 m/px)"}]
    if os.path.isdir(folder):
        for f in sorted(os.listdir(folder)):
            if f.lower().endswith((".tif", ".tiff", ".png", ".jpg", ".jpeg")):
                out.append({"id": f, "label": f})
    return out
