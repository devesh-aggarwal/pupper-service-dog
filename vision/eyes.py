#!/usr/bin/env python3
"""Pupper's eyes for blind mode: an object detector and depth, so find can look for things and walk
up to them without bumping into anything, and Gemma for things the detector can't name (keys, a
wallet). Runs beside the robot server, on the Pi (robot/start.sh starts it).

    python3 vision/eyes.py                                        # beside the robot server (localhost:8000)
    python3 vision/eyes.py --image photo.jpg                      # one image: print the depth summary and exit
    python3 vision/eyes.py --image photo.jpg --look "what is on the floor?"   # ... and ask Gemma
    python3 vision/eyes.py --no-gemma                             # detector and depth only: nothing leaves the Pi

What it does while the robot needs eyes (a motion running or queued, follow mode on, a search started in
the last 10 s, the debug page open), once every 5 s while it is idle, and nothing at all while another eyes
service is posting. Three loops, each on its own thread, so the slow depth model never holds up the fast
detector (``Eyes``):

  1. fetches the raw fisheye frame from the robot server (GET /camera/raw: the lens model is measured on it)
     and undistorts it once per frame, as the server does for Gemini (``undistort``: Lab 5's flat view, the
     middle 180 x 180 degrees; no model sees the fisheye itself), ``--detect-hz`` times a second (default 5),
  2. runs a monocular depth model on the newest frame, at most ``--hz`` times a second, and posts a
     free-space summary to POST /vision/freespace: for five vertical strips of the lower half of the
     frame, how close the nearest surface is. lab/vision.py turns that into "blocked" and stops
     find's walking. This is class-agnostic: a chair leg, a cable, a shoe all count. The model
     (``--depth-on``): SC-Depth v3 on the Hailo-8 (``HailoDepth``, ~10 frames a second, shared with the
     detector) when the chip and its HEF are there, else Depth Anything V2 Small on the CPU (about one
     frame a second on the Pi: at walking pace that is a metre between looks).
     With the segmenter (``Surface``, SegFormer-B0 on Cityscapes), each strip also says how much of the
     ground ahead is grass: ``grass_near_frac`` for the ground 0.3-1 m ahead of the feet, ``grass_frac``
     for 1-3 m (and sidewalk_frac / road_frac). Navigation never walks onto grass (lab/nav_agent.py); every
     other surface is fine. Grass is a pixel the segmenter calls terrain or vegetation **and** that is green:
     Cityscapes' "terrain" is grass and soil alike, and campus has dirt and decomposed-granite paths. The
     segmenter has its own loop (``--surface-hz``), so it never slows the depth posts; each post carries
     its latest answer when that is at most SURFACE_REUSE_S older than the depth frame,
  3. runs the COCO object detector on every frame step 1 fetches (the Hailo-8: ~12 ms) and posts its boxes to
     POST /vision/detections,
  4. asks the robot what find's walk-up wants (GET /vision/wanted) and, when there is something, asks
     Gemma where it is in the frame and posts the box to POST /vision/target (about once a second),
  5. answers POST /exists {"name"} on its own port (``--port``, default 8100) with whether a thing is
     in the frame right now: the detector's word for a thing with a class, else Gemma's yes or no
     (find asks at every stop). POST /look {"question"} answers a question about the frame; blind mode
     doesn't use it. ``--describe-every N`` also posts a scene description every N s while idle; off
     by default, since nothing on the robot reads it.

Gemma is a vision model asked through Google's API with the Gemini key (gemini-3.5-flash-lite by
default; ``--no-gemma`` turns it off). Depth needs the ONNX file (see
fetch_depth_model() or --depth-model), the segmenter its own (--fetch-surface-model, about 15 MB).
Without the depth model this still does 3-5; without Gemma it still does 1-2; without the segmenter
the strips carry no grass numbers, and navigation's grass rule stays out of the way.

Install:  python3 -m pip install -r vision/requirements.txt
"""

from __future__ import annotations

import argparse
import atexit
import base64
import io
import json
import logging
import os
import signal
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

log = logging.getLogger("eyes")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lab"))
import fisheye_geom  # noqa: E402  Lab 5's calibrated lens: pixel -> latitude/longitude, the row of a base
sys.path.append(str(HERE.parent / "robot"))
import fisheye_converter  # noqa: E402  the robot server's undistortion (needs opencv), so every model sees what Gemini sees

DEFAULT_DEPTH_MODEL = HERE / "models" / "depth_anything_v2_small.onnx"
# Depth Anything V2 Small, exported to ONNX by the onnx-community project (relative depth, ~99 MB fp32;
# the quantized file, ~25 MB, is 'onnx/model_quantized.onnx' in the same repo and works too).
DEPTH_MODEL_URL = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx"
DEPTH_INPUT = 252  # pixels, a multiple of 14 (the model's patch); 518 is the model's native size, 4x slower.
# A laptop does 252 in 40 ms. The Pi 5 with the robot stack running needs 168 (--depth-size): 252 took
# 1.9 s there, 168 about 0.8 s, and the floor rule only needs the row profile.
DETECT_PX = 320  # the detector runs on a copy this big: 280 -> 210 ms on the loaded Pi, same boxes

STRIPS = ["left", "center-left", "center", "center-right", "right"]
STRIP_EDGES_DEG = [-45.0, -15.0, 15.0, 45.0]  # the strips' borders, as bearings: centre = within 15 degrees of straight on
OUTER_DEG = 80.0  # the left and right strips stop here: the disc's rim shows the robot's own legs and body
HFOV_DEG = 180.0  # the undistorted view's square (undistort): bearing is linear in the column
LOWER_BAND = 0.5  # the lower half of the frame is where the floor and low obstacles are
PINK_RATIO = 1.2  # a frame whose red mean is this much above its green mean gets the software white balance
BLUE_RATIO = 1.25  # ... or whose blue mean is this much above it (the lens fitted on 2026-12-02 left blue at 2-3x green)
NEAR_RATIO = 0.75  # relative mode: a row counts as "near" when its closeness is this fraction of the bottom row's
ROW_PERCENTILE = 90  # per row and strip, the closeness of the nearer things in it (a thin chair leg still counts)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ============================================================ the fisheye's image circle
def find_circle(image) -> tuple[float, float, float]:
    """Pupper's fisheye draws a bright disc in the middle of a black frame; the 180 degrees span the
    disc's diameter. Returns (cx, cy, r) as fractions of the width (cy of the height), found from
    where the bright pixels are. A frame with no black border gives (0.5, 0.5, 0.5)."""
    from PIL import Image

    g = np.asarray(image.convert("L").resize((128, 96), Image.BILINEAR), dtype=np.float32)
    bright = g > 24.0
    cols = np.where(bright.mean(axis=0) > 0.08)[0]
    rows = np.where(bright.mean(axis=1) > 0.08)[0]
    if len(cols) < 8 or len(rows) < 8:
        return 0.5, 0.5, 0.5
    x0, x1 = cols[0] / 128.0, (cols[-1] + 1) / 128.0
    y0, y1 = rows[0] / 96.0, (rows[-1] + 1) / 96.0
    r = (x1 - x0) / 2.0  # as a fraction of the width (the disc is clipped top and bottom in some frames)
    if r > 0.47:
        return 0.5, 0.5, 0.5
    return round(float(x0 + x1) / 2.0, 3), round(float(y0 + y1) / 2.0, 3), round(float(r), 3)


def white_balance(image, circle: tuple[float, float, float] | None = None):
    """Take a lens's colour cast off a frame: the old lens left it pink (its UV layer put the camera's auto white
    balance out of range: Lab 5 fixed it at the source with fixed gains, see README), the one fitted on 2026-12-02
    leaves it deep blue (blue 2-3x green), and the segmenter then saw neither sidewalk nor road, so navigation's
    grass rule had nothing to go on. Gray-world on the ground: scale each channel so the lower half of the disc
    averages neutral (the upper half is often sky, which really is blue). Only a red or blue cast is corrected; a
    frame that is mostly green is left as it is (a lawn is green, and the grass check needs that)."""
    from PIL import Image

    thumb = np.asarray(image.convert("RGB").resize((96, 72), Image.BILINEAR), dtype=np.float32)  # the check is cheap
    h, w, _ = thumb.shape
    yy, xx = np.mgrid[0:h, 0:w]
    if circle is not None and circle[2] < 0.5:
        inside = ((xx - circle[0] * w) / (circle[2] * w)) ** 2 + ((yy - circle[1] * h) / (circle[2] * w)) ** 2 <= 0.9
        ground = inside & (yy >= circle[1] * h)
    else:
        inside = np.ones((h, w), dtype=bool)
        ground = yy >= h // 2
    if ground.sum() < 50:
        ground = inside
    means = thumb[ground].reshape(-1, 3).mean(axis=0) + 1e-3
    if means[0] < PINK_RATIO * means[1] and means[2] < BLUE_RATIO * means[1]:  # no red or blue cast: leave it alone
        return image
    gains = np.clip(means.mean() / means, 0.25, 4.0)
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    return Image.fromarray(np.clip(arr * gains, 0, 255).astype(np.uint8))


# ============================================================ the undistorted view every model sees
# The server's undistortion (robot/server.py undistort_jpeg, Lab 5's): the equirectangular view Gemini is sent,
# 700 x 572 px for 220 x 180 degrees, where every row is an elevation and every column a bearing, all across. The
# models see its middle 180 x 180 degrees, a square, so the strips and the floor rule below read it exactly. On the
# fisheye itself a row is an elevation only in the middle: off to the sides the rows bend, and a table 60 degrees to
# the left read 0.5 m away (2026-12-02).
SQUARE_X0 = int(round((fisheye_geom.IMAGE_WIDTH - 1) * (0.5 - 90.0 / fisheye_geom.H_FOV_DEG)))  # 64: 90 degrees left


def lens_for(size: tuple[int, int]):
    """Lab 5's calibrated lens (robot/camera_params.yaml; the same numbers as lab/fisheye_geom.py) for a frame this big."""
    sx, sy = size[0] / fisheye_geom.FRAME_W, size[1] / fisheye_geom.FRAME_H
    return fisheye_converter.DoubleSphereModel(cx=fisheye_geom.CX * sx, cy=fisheye_geom.CY * sy, fx=fisheye_geom.FX * sx,
                                               fy=fisheye_geom.FY * sy, xi=fisheye_geom.XI, alpha=fisheye_geom.ALPHA,
                                               width=size[0], height=size[1])


def undistort(image):
    """A raw fisheye frame -> (the middle 180 x 180 degrees of Lab 5's undistorted view, as a PIL image; the lens)."""
    from PIL import Image

    lens = lens_for(image.size)
    view = fisheye_converter.fisheye_to_equirectangular(np.asarray(image.convert("RGB")), lens, fisheye_geom.IMAGE_WIDTH,
                                                        fisheye_geom.IMAGE_HEIGHT, fisheye_geom.H_FOV_DEG)
    return Image.fromarray(view[:, SQUARE_X0:SQUARE_X0 + fisheye_geom.IMAGE_HEIGHT]), lens


def box_to_frame(box: list[float], lens, size: tuple[int, int]) -> list[float]:
    """A box in the view's fractions -> the raw frame's (the robot's lens code, lab/fisheye_geom.py, reads those),
    through the lens: its centre lands on the box's centre (its bearing) and its bottom edge's centre on the box's
    bottom row (Lab 5's distance sensor), both exactly; its width is the outline's."""
    x, y, w, h = box
    t = np.linspace(0.0, 1.0, 9)
    s = np.linspace(-40.0, 40.0, 161) / 180.0  # along the bottom row, around the centre's bearing
    xs = np.concatenate([x + w * t, x + w * t, np.full(9, x), np.full(9, x + w), [x + w / 2], x + w / 2 + s])
    ys = np.concatenate([np.full(9, y), np.full(9, y + h), y + h * t, y + h * t, [y + h / 2], np.full(161, y + h)])
    lon, lat = np.radians((xs - 0.5) * 180.0), np.radians((ys - 0.5) * 180.0)
    u, v, _ = lens.project(np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon))
    u, v = u / size[0], v / size[1]
    uc, vc = float(u[36]), float(v[36])
    vb = float(v[37:][np.argmin(np.abs(u[37:] - uc))])  # the bottom row, straight below the centre in the raw frame
    bw, top = float(u[:36].max() - u[:36].min()), 2 * vc - vb
    return [round(uc - bw / 2, 3), round(top, 3), round(bw, 3), round(vb - top, 3)]


def circle_mask(n: int) -> np.ndarray:
    """Which pixels of an n x n crop are inside the disc (the corners are the black border)."""
    yy, xx = np.mgrid[0:n, 0:n]
    c = (n - 1) / 2.0
    return (xx - c) ** 2 + (yy - c) ** 2 <= (0.98 * n / 2.0) ** 2


# ============================================================ depth -> free space
def strip_edges(width: int, hfov_deg: float = HFOV_DEG) -> list[int]:
    """Pixel columns where the strips begin and end, from the bearings in STRIP_EDGES_DEG."""
    degs = [-OUTER_DEG, *STRIP_EDGES_DEG, OUTER_DEG]
    return [int(round(width * (0.5 + d / hfov_deg))) for d in degs]


# Rows of the disc crop searched: from the horizon down to 45 degrees below it. Lower than that the floor
# itself flattens in closeness (the ray to the floor at elevation e is height / sin(e), which changes
# little past 45 degrees) and would pass as a surface; a thing whose base is lower than 45 degrees is
# closer than the camera's height and shows as a run that reaches the band's bottom.
BAND_TOP, BAND_BOTTOM = 0.50, 0.75
FLAT_RATIO = 0.88  # a row whose closeness is at least this fraction of the row RUN_STEP below it is part of a vertical surface
RUN_STEP = 0.06  # of the crop height (about 11 degrees of elevation)
MIN_RUN = 0.02  # of the crop height: shorter flat runs are noise
FAR_FRACTION = 0.1  # rows whose closeness (above the map's floor value) is under this fraction of the band's max are "far", never a surface
CAM_HEIGHT_STANDING_M = 0.22  # the ground bands' camera height (the grass rule was tuned with it; measured: fisheye_geom.CAM_HEIGHT_M); the robot sends the one for its state
CAM_HEIGHT_LYING_M = 0.12


def nearest_surface_deg(rows: np.ndarray, offset: float = 0.0) -> float | None:
    """The elevation (degrees below the horizon) of the base of the nearest vertical surface in one
    strip, from its per-row closeness profile (row 0 = top of the disc crop, row n-1 = bottom).

    On an empty floor the closeness falls steadily going up the image (the floor recedes). Something
    standing on the floor is a run of rows with about the same closeness (a vertical surface) sitting
    on that curve; its base is where the run ends and the floor's fall resumes. The base's elevation
    gives its distance: floor at elevation e is cam_height / tan(e) away, whatever the depth model's
    scale, which is why this needs no metric depth and no per-frame calibration."""
    n = len(rows)
    r = rows.copy() - offset  # the depth model's relative scale has an offset: take it off, so far things read ~0
    bad = np.isnan(r)
    if bad.all():
        return None
    r[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), r[~bad])
    k = max(3, int(round(n * 0.02)))  # smooth over about 2 % of the height
    r = np.convolve(r, np.ones(k) / k, mode="same")
    step = max(2, int(round(n * RUN_STEP)))
    top, bottom = int(n * BAND_TOP), int(n * BAND_BOTTOM)
    far = FAR_FRACTION * max(float(np.max(r[top:bottom])), 1e-6)
    min_run = max(2, int(round(n * MIN_RUN)))
    base_row = None  # of the LOWEST run: the nearest surface (a far wall above a near chair leg must not hide the leg)
    run = 0
    for y in range(top, bottom - step):  # from the horizon down
        below = r[y + step]
        flat = r[y] > far and r[y] >= FLAT_RATIO * below
        if flat:
            run += 1
        else:
            if run >= min_run:
                base_row = y - 1 + step  # the run was measured against rows `step` below: the base is there
            run = 0
    if run >= min_run:  # a surface that reaches the bottom of the band: closer than the camera is high
        base_row = bottom - 1
    if base_row is None:
        return None
    return (base_row / n - 0.5) * 180.0  # the undistorted view: the row is the elevation, in every column


def row_percentile(col: np.ndarray, pct: float, min_valid: int) -> np.ndarray:
    """The pct-th percentile of each row's valid (non-NaN) values; NaN for rows with fewer than
    min_valid of them. np.sort puts NaN last, so the k-th sorted value of each row is its
    percentile over the valid values alone: ten times faster than np.nanpercentile."""
    n_valid = np.sum(~np.isnan(col), axis=1)
    srt = np.sort(col, axis=1)
    k = np.clip(np.round(pct / 100.0 * (n_valid - 1)).astype(int), 0, col.shape[1] - 1)
    out = srt[np.arange(col.shape[0]), k]
    out[n_valid < min_valid] = np.nan
    return out


def freespace_from_closeness(closeness: np.ndarray, metric_depth: np.ndarray | None = None,
                             hfov_deg: float = HFOV_DEG, mask: np.ndarray | None = None,
                             cam_height_m: float = CAM_HEIGHT_STANDING_M) -> list[dict]:
    """Summarize a closeness map (bigger = closer; any scale) of the undistorted view (undistort) into the five
    strips: for each, base_deg (the elevation of the nearest vertical surface's base, or None: floor only), its
    Lab 5 row (nearness) and closest_m (its distance along the floor). ``mask``: which pixels are real (None: all).
    A metric depth map, when there is one, is not needed."""
    h, w = closeness.shape
    valid = np.ones_like(closeness, dtype=bool) if mask is None else mask
    cl = np.where(valid, closeness, np.nan)
    offset = float(np.nanpercentile(cl, 2))  # the farthest things in view: the model's zero
    edges = strip_edges(w, hfov_deg)
    out = []
    for name, x0, x1 in zip(STRIPS, edges[:-1], edges[1:]):
        col = cl[:, x0:x1]
        rows = row_percentile(col, ROW_PERCENTILE, max(3, (x1 - x0) // 4))  # one number per row: its nearer things
        deg = nearest_surface_deg(rows, offset) if np.sum(~np.isnan(rows)) >= 8 else None
        st = {"name": name, "base_deg": None if deg is None else round(deg, 1), "closest_m": None, "nearness": None}
        if deg is not None:
            # Lab 5's distance sensor: the view's rows are Lab 5's rows (both span the 180 degrees, top to bottom)
            n = deg / 180.0 + 0.5
            st["nearness"] = round(n, 3)
            # metres from that row and the camera's measured horizon (the view's middle row is not the horizon)
            up = fisheye_geom.CAM_HEIGHT_M if cam_height_m >= CAM_HEIGHT_STANDING_M else cam_height_m  # standing: as measured
            st["closest_m"] = round(min(9.99, fisheye_geom.floor_m(n, up)), 2)
        out.append(st)
    return out


class Depth:
    """Depth Anything V2 (relative) through onnxruntime. metric=True if the file is a metric model."""

    def __init__(self, model: Path, metric: bool = False, threads: int = 4, size: int = DEPTH_INPUT):
        import onnxruntime as ort  # here: the rest of the file works without it

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.metric = metric
        self.size = size - size % 14  # the model wants a multiple of its 14 px patch

    def closeness(self, image) -> tuple[np.ndarray, np.ndarray | None]:
        """(closeness map, metric depth map or None) at DEPTH_INPUT resolution."""
        from PIL import Image

        im = image.convert("RGB").resize((self.size, self.size), Image.BILINEAR)
        x = (np.asarray(im, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        x = x.transpose(2, 0, 1)[None]
        y = self.session.run(None, {self.input_name: x})[0]
        y = np.squeeze(y).astype(np.float32)
        if self.metric:  # metres: closeness is 1/depth
            depth = np.maximum(y, 0.05)
            return 1.0 / depth, depth
        return np.maximum(y, 0.0), None  # relative inverse depth: bigger = closer


def ellipse_mask(h: int, w: int) -> np.ndarray:
    """circle_mask for a map that isn't square (the disc crop squeezed to a model's h x w input)."""
    yy, xx = np.mgrid[0:h, 0:w]
    return ((xx - (w - 1) / 2.0) / (0.98 * w / 2.0)) ** 2 + ((yy - (h - 1) / 2.0) / (0.98 * h / 2.0)) ** 2 <= 1.0


# SC-Depth v3 compiled for the Hailo-8 (Hailo's model zoo, NYU depth): ~10 frames a second on the chip, where
# Depth Anything takes about a second on the Pi's CPU. Its output is a disparity (bigger = closer), which is
# all freespace_from_closeness needs (it reads where a vertical surface's base meets the floor, not metres).
# Not usable on Pupper yet (checked 2026-12-02 on saved field frames): Pupper's chip is a Hailo-8L, so the Hailo-8 build
# wouldn't load ("Invalid HEF"); the 8L build loads, but on the 220-degree fisheye outdoors (at night) both zoo depth
# models (SC-Depth v3, FastDepth: trained on NYU indoor scenes through a normal lens) give a nearly flat map (FastDepth
# put the floor at the feet 1.35 m away and the horizon 1.57 m), which the floor-base rule reads as a wall every way.
# robot/start.sh uses Depth Anything on the CPU; --depth-on hailo is for trying other models.
HAILO_DEPTH_HEFS = [HERE / "models" / "scdepthv3_h8l.hef", Path("/usr/share/hailo-models/scdepthv3_h8l.hef"),
                    HERE / "models" / "scdepthv3.hef", Path("/usr/share/hailo-models/scdepthv3_h8.hef")]
HAILO_DEPTH_URL = "https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v{version}/{arch}/scdepthv3.hef"


class HailoDepth:
    """SC-Depth v3 on the Hailo-8, through hailort.service (shared with the detector and the robot stack's own
    person detector, like HailoDetector). Same answers as Depth: (closeness map, None)."""

    metric = False

    def __init__(self, hef: Path):
        from hailo_platform import FormatType, HailoSchedulingAlgorithm, VDevice

        if not Path(hef).exists():
            raise FileNotFoundError(f"no HEF at {hef}")
        params = VDevice.create_params()
        params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
        params.multi_process_service = True
        params.group_id = "SHARED"
        self.device = VDevice(params)
        self.model = self.device.create_infer_model(str(hef))
        self.model.input().set_format_type(FormatType.UINT8)
        self.model.output().set_format_type(FormatType.FLOAT32)
        self.h, self.w = self.model.input().shape[0], self.model.input().shape[1]
        self.size = self.w
        self._ctx = self.model.configure()
        self.configured = self._ctx.__enter__()
        self.out_name = self.model.output().name
        self.out = np.empty(self.model.output().shape, dtype=np.float32)
        self.lock = threading.Lock()
        self.closed = False
        atexit.register(self.close)  # as HailoDetector: leaving without letting go crashed hailort.service

    def close(self) -> None:
        with self.lock:
            if self.closed:
                return
            self.closed = True
            try:
                self._ctx.__exit__(None, None, None)
                self.device.release()
            except Exception as e:
                log.warning("closing the Hailo depth model: %s", e)

    def closeness(self, image) -> tuple[np.ndarray, None]:
        from PIL import Image

        x = np.array(image.convert("RGB").resize((self.w, self.h), Image.BILINEAR), dtype=np.uint8)
        with self.lock:
            if self.closed:
                raise RuntimeError("the Hailo depth model is closed")
            b = self.configured.create_bindings(output_buffers={self.out_name: self.out})
            b.input().set_buffer(x)
            self.configured.run([b], 5000)
            y = np.squeeze(np.array(b.output().get_buffer(), dtype=np.float32))
        if y.min() < 0.0 or y.max() > 1.0:  # the raw logits: the model's own sigmoid makes the disparity
            y = 1.0 / (1.0 + np.exp(-y))
        return y, None


def hailo_depth_hef() -> Path | None:
    return next((p for p in HAILO_DEPTH_HEFS if p.exists()), None)


def hailo_arch() -> str:
    """The Hailo chip's architecture for the model zoo's folders: 'hailo8l' (Pupper's) or 'hailo8'."""
    import subprocess

    try:
        out = subprocess.run(["hailortcli", "fw-control", "identify"], capture_output=True, timeout=10).stdout
        return "hailo8l" if b"HAILO8L" in out else "hailo8"
    except (OSError, subprocess.SubprocessError):
        return "hailo8l"


def fetch_hailo_depth_model(version: str, path: Path | None = None) -> Path:
    """Download SC-Depth v3 for this chip (Hailo-8L: scdepthv3_h8l.hef) from Hailo's model zoo; version: the zoo's
    for the installed HailoRT (HailoRT 4.20 -> 2.14.0). A Hailo-8 build doesn't load on a Hailo-8L."""
    arch = hailo_arch()
    path = path or (HAILO_DEPTH_HEFS[0] if arch == "hailo8l" else HAILO_DEPTH_HEFS[2])
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = HAILO_DEPTH_URL.format(version=version, arch=arch)
    print(f"downloading {url} -> {path} ...", file=sys.stderr)
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(path)
    return path


def make_depth(choice: str, model: Path, *, metric: bool, threads: int, size: int):
    """The depth model: SC-Depth v3 on the Hailo-8 ('auto' or 'hailo'), else Depth Anything on the CPU
    ('auto' or 'cpu'). None when neither works, with the reason in the log."""
    if choice in ("auto", "hailo"):
        hef = hailo_depth_hef()
        try:
            if hef is None:
                raise FileNotFoundError("no scdepthv3 HEF (run with --fetch-hailo-depth-model)")
            d = HailoDepth(hef)
            log.info("depth model: SC-Depth v3 on the Hailo-8 (%s, %dx%d)", hef.name, d.w, d.h)
            return d
        except Exception as e:
            log.warning("Hailo depth unavailable (%s)%s", e, "; using Depth Anything on the CPU" if choice == "auto" else "")
            if choice == "hailo":
                return None
    if not model.exists():
        log.warning("no depth model at %s: run with --fetch-depth-model (about 99 MB); depth is off", model)
        return None
    d = Depth(model, metric=metric, threads=threads, size=size)
    log.info("depth model %s (%s, %d px, CPU)", model.name, "metric" if metric else "relative", d.size)
    return d


# ============================================================ the segmenter (navigation's grass rule)
DEFAULT_SURFACE_MODEL = HERE / "models" / "segformer_b0_cityscapes.onnx"
# SegFormer-B0 fine-tuned on Cityscapes (NVIDIA), exported to ONNX by Xenova (~15 MB). Cityscapes keeps road,
# sidewalk and terrain (grass, dirt) apart, which is the split the rule needs. 256 px on a laptop: ~15 ms.
SURFACE_MODEL_URL = ("https://huggingface.co/Xenova/segformer-b0-finetuned-cityscapes-512-1024/resolve/main/"
                     "onnx/model.onnx")
SURFACE_INPUT = 256
ROAD, SIDEWALK, VEGETATION, TERRAIN = 0, 1, 8, 9  # Cityscapes' train ids
# Things standing on the ground (person, rider, car ... bicycle, pole, traffic light and sign): they hide
# the ground, so they are left out of a strip's count (obstacles are the depth sense's and the detector's job).
SURFACE_OBJECTS = [5, 6, 7, 11, 12, 13, 14, 15, 16, 17, 18]
GROUND_NEAR_M, GROUND_FAR_M = 0.5, 3.0  # the ground sidewalk_frac / road_frac are judged on
GRASS_FEET_M = (0.3, 1.0)  # grass_near_frac: the ground the next step or two lands on
GRASS_AHEAD_M = (1.0, 3.0)  # grass_frac: the ground a couple of seconds ahead at a walk
MIN_GROUND_SEEN = 0.2  # a strip whose band is less than this much ground (a crowd in the way) posts no surface
# Green, for "is this terrain grass or a dirt path": green the brightest channel (above red, well above blue),
# with some colour in it (not grey concrete in shade) and not black. Dry brown grass won't count.
GREEN_OVER_BLUE = 1.08
GREEN_MIN_SAT = 0.12
GREEN_MIN_VALUE = 0.08


class Surface:
    """SegFormer-B0 (Cityscapes) through onnxruntime: a label for every pixel of the disc crop."""

    def __init__(self, model: Path, threads: int = 4, size: int = SURFACE_INPUT):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.size = size

    def labels(self, image) -> np.ndarray:
        """Cityscapes train ids, an n x n map of the crop (n = the model's output: a quarter of size)."""
        from PIL import Image

        im = image.convert("RGB").resize((self.size, self.size), Image.BILINEAR)
        x = ((np.asarray(im, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None]
        logits = self.session.run(None, {self.input_name: x.astype(np.float32)})[0]
        return np.argmax(logits[0], axis=0).astype(np.int16)


def ground_rows(n: int, cam_height_m: float, near_m: float = GROUND_NEAR_M, far_m: float = GROUND_FAR_M) -> tuple[int, int]:
    """The rows of an n-row disc crop where the ground near_m .. far_m ahead is, for a level camera
    cam_height_m up: ground d away is atan(h / d) below the horizon, and on the equidistant fisheye
    elevation is linear in the row (the same model as nearest_surface_deg)."""
    def row(d: float) -> int:
        return int(round(n * (0.5 + np.degrees(np.arctan2(cam_height_m, d)) / 180.0)))

    top, bottom = row(far_m), row(near_m)
    return top, max(bottom, top + 1)


def green_mask(rgb: np.ndarray) -> np.ndarray:
    """Which pixels of an (n, w, 3) uint8 image are green (grass, not soil, gravel or concrete)."""
    x = rgb.astype(np.float32) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx, mn = x.max(axis=-1), x.min(axis=-1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    return (g >= r) & (g >= GREEN_OVER_BLUE * b) & (sat >= GREEN_MIN_SAT) & (mx >= GREEN_MIN_VALUE)


def surface_strips(labels: np.ndarray, mask: np.ndarray | None = None, hfov_deg: float = HFOV_DEG,
                   cam_height_m: float = CAM_HEIGHT_STANDING_M, rgb: np.ndarray | None = None) -> dict[str, dict]:
    """For each strip: sidewalk_frac and road_frac, the shares of its ground band labelled so (things
    standing on it left out), and grass_near_frac / grass_frac, the share of the ground 0.3-1 m / 1-3 m
    ahead that is grass. rgb: the crop at the labels' size, for the green check (without it, terrain
    counts as grass). A strip that sees too little ground has no entry (or lacks that band's number)."""
    n, w = labels.shape
    valid = np.ones_like(labels, dtype=bool) if mask is None else mask
    if valid.shape != labels.shape:  # the mask was made for another size: scale it
        yy = (np.arange(n) * valid.shape[0] // n)[:, None]
        xx = (np.arange(w) * valid.shape[1] // w)[None, :]
        valid = valid[yy, xx]
    if rgb is not None and rgb.shape[:2] == labels.shape:
        grass = np.isin(labels, (VEGETATION, TERRAIN)) & green_mask(rgb)
    else:
        grass = labels == TERRAIN
    bands = {"sidewalk": ground_rows(n, cam_height_m), "grass_near_frac": ground_rows(n, cam_height_m, *GRASS_FEET_M),
             "grass_frac": ground_rows(n, cam_height_m, *GRASS_AHEAD_M)}
    out = {}
    for name, x0, x1 in zip(STRIPS, (e := strip_edges(w, hfov_deg))[:-1], e[1:]):
        st = {}
        for key, (top, bottom) in bands.items():
            v = valid[top:bottom, x0:x1]
            lab = labels[top:bottom, x0:x1][v]
            ground = ~np.isin(lab, SURFACE_OBJECTS)
            if lab.size == 0 or ground.sum() < MIN_GROUND_SEEN * lab.size:
                continue
            if key == "sidewalk":
                g = lab[ground]
                st["sidewalk_frac"] = round(float(np.mean(g == SIDEWALK)), 2)
                st["road_frac"] = round(float(np.mean(g == ROAD)), 2)
            else:
                st[key] = round(float(np.mean(grass[top:bottom, x0:x1][v][ground])), 2)
        if st:
            out[name] = st
    return out


def fetch_surface_model(path: Path = DEFAULT_SURFACE_MODEL, url: str = SURFACE_MODEL_URL) -> Path:
    """Download the sidewalk segmenter once (about 15 MB) into vision/models/."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url} -> {path} ...", file=sys.stderr)
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(path)
    return path


# ============================================================ the COCO detector (MediaPipe)
DEFAULT_DETECTOR_MODEL = HERE / "models" / "efficientdet_lite0.tflite"
# The same 80-class EfficientDet-Lite0 the web app runs in the browser (services/objectDetector.ts).
DETECTOR_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite"
# What people call things -> the detector's class names (the rest is matched by name).
COCO_SYNONYMS = {
    "phone": "cell phone", "mobile": "cell phone", "mug": "cup", "glass": "cup", "water bottle": "bottle",
    "ball": "sports ball", "computer": "laptop", "bag": "backpack", "purse": "handbag", "controller": "remote",
    "television": "tv", "monitor": "tv", "screen": "tv", "someone": "person", "somebody": "person", "people": "person",
    "human": "person", "man": "person", "woman": "person", "kid": "person", "seat": "chair", "sofa": "couch",
    "plant": "potted plant", "bike": "bicycle", "puppy": "dog", "kitty": "cat", "notebook": "book",
}


class Detector:
    """EfficientDet-Lite0 through MediaPipe: boxes with real sizes for 80 everyday things (person,
    chair, backpack, cup, bottle, laptop, sports ball ...), in about 50 ms on a laptop. For go_to
    this beats Gemma's grounding whenever the thing has a COCO class: a box every frame, not a point
    every 2-3 s, and the box's bottom edge is where the thing really meets the floor."""

    def __init__(self, model: Path, score: float = 0.3):  # 0.3, not the browser's 0.4: the fisheye lowers every score
        import mediapipe as mp  # here: the rest of the file works without it
        from mediapipe.tasks.python import vision as mpv

        self.mp = mp
        opts = mpv.ObjectDetectorOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
                                         running_mode=mpv.RunningMode.IMAGE, score_threshold=score, max_results=12)
        self.detector = mpv.ObjectDetector.create_from_options(opts)
        self.names: set[str] = set()

    def detect(self, image) -> list[dict]:
        """[{label, score, box: [x, y, w, h] as fractions of the image}] for one PIL image."""
        rgb = np.asarray(image.convert("RGB"))
        res = self.detector.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        h, w = rgb.shape[:2]
        out = []
        for d in res.detections:
            cat = d.categories[0]
            bb = d.bounding_box
            out.append({"label": cat.category_name.lower(), "score": round(cat.score, 2),
                        "box": [bb.origin_x / w, bb.origin_y / h, bb.width / w, bb.height / h]})
        return out

    @staticmethod
    def wanted_label(name: str) -> str | None:
        """The detector's class for what a person calls a thing, or None if it has none."""
        n = " ".join(name.lower().split())
        for lead in ("the ", "a ", "an ", "my ", "that ", "this ", "nearest ", "closest "):
            if n.startswith(lead):
                n = n[len(lead):]
        n = COCO_SYNONYMS.get(n, n)
        return n if n in COCO_CLASSES else None

    @staticmethod
    def matches(label: str, wanted_label: str) -> bool:
        """Does a detection's class count as the wanted class? The fisheye makes the detector hedge
        between look-alikes (a backpack on the floor comes out as 'suitcase'), so each class accepts
        its look-alikes too."""
        return label == wanted_label or label in COCO_LOOKALIKES.get(wanted_label, set())


# ---- the same 80 classes on the Hailo-8 accelerator (PCIe, on this Pupper): YOLOv8s, ~12 ms a frame
# against ~210 ms for EfficientDet on the Pi's CPU. The HEF comes with the Raspberry Pi's hailo-all package.
DEFAULT_HAILO_HEF = Path("/usr/share/hailo-models/yolov8s_h8.hef")  # the Hailo-8's; a Hailo-8L needs its own build
HAILO_8L_HEF = Path("/usr/share/hailo-models/yolov8s_h8l.hef")  # (the Pi's hailo-models package has both)


def detector_hef(hef: Path) -> Path:
    """The detector's compiled model for the chip that is fitted: a Hailo-8 build is "Invalid HEF" on a Hailo-8L
    (Pupper's chip was swapped to an 8L on 2026-12-02, and the detector fell back to the CPU). A model asked for
    by name (--hailo-hef) is kept as it is."""
    if hef == DEFAULT_HAILO_HEF and HAILO_8L_HEF.exists() and hailo_arch() == "hailo8l":
        return HAILO_8L_HEF
    return hef
# YOLOv8's COCO class order (as the robot stack's hailo/config/coco.txt), in the names EfficientDet uses.
YOLO_COCO = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant",
    "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]


def hailo_nms_to_detections(per_class, score: float = 0.3, max_results: int = 12) -> list[dict]:
    """The Hailo's NMS-by-class output -> the CPU detector's form. per_class: for each of the 80 classes,
    an array of [y_min, x_min, y_max, x_max, score] rows, as fractions of the model's input."""
    out = []
    for c, dets in enumerate(per_class):
        for d in dets:
            y0, x0, y1, x1, sc = (float(v) for v in d[:5])
            if sc < score or c >= len(YOLO_COCO):
                continue
            x0, y0 = max(0.0, min(1.0, x0)), max(0.0, min(1.0, y0))
            x1, y1 = max(x0, min(1.0, x1)), max(y0, min(1.0, y1))
            if x1 - x0 <= 0 or y1 - y0 <= 0:
                continue
            out.append({"label": YOLO_COCO[c], "score": round(sc, 2), "box": [x0, y0, x1 - x0, y1 - y0]})
    return sorted(out, key=lambda d: -d["score"])[:max_results]


class HailoDetector(Detector):
    """YOLOv8s on the Hailo-8, through HailoRT's multi-process service (hailort.service), so it can share
    the chip with the robot stack's own person detector. It never opens the chip directly: that would
    lock the robot stack's hailo_detection out of it. Same answers as Detector."""

    input_px = 640  # the whole disc crop goes in; the model scales it to its 640 x 640 input

    def __init__(self, hef: Path = DEFAULT_HAILO_HEF, score: float = 0.3):
        from hailo_platform import HailoSchedulingAlgorithm, VDevice  # here: the rest of the file works without it

        if not Path(hef).exists():
            raise FileNotFoundError(f"no HEF at {hef}")
        params = VDevice.create_params()
        params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
        params.multi_process_service = True
        params.group_id = "SHARED"
        self.device = VDevice(params)
        self.model = self.device.create_infer_model(str(hef))
        self.side = self.model.input().shape[0]
        self._ctx = self.model.configure()
        self.configured = self._ctx.__enter__()
        self.out_name = self.model.output().name
        self.out = np.empty(self.model.output().shape, dtype=np.float32)
        self.hef, self.score = Path(hef), score
        self.names = set(YOLO_COCO)
        self.lock = threading.Lock()
        self.closed = False
        # Leaving without letting go of the chip crashed hailort.service (SEGV, seen on the Pupper): close
        # it on every way out. stop.sh ends the eyes with SIGTERM, which main() turns into a normal exit.
        atexit.register(self.close)

    def close(self) -> None:
        """Let go of the chip (the configured model, then the device), once."""
        with self.lock:
            if self.closed:
                return
            self.closed = True
            try:
                self._ctx.__exit__(None, None, None)
                self.device.release()
            except Exception as e:
                log.warning("closing the Hailo detector: %s", e)

    # The Lab 5 person follower (follow mode) runs its own model on the same chip; with both on it, the
    # follower's inferences timed out and Pupper spun in place (2026-12-03). The eyes let go of the chip
    # while follow mode is on (Eyes.share_hailo) and take it back with reopen() afterwards.
    shares_hailo = True

    def reopen(self) -> "HailoDetector":
        """A fresh detector on the same model (after close())."""
        return HailoDetector(self.hef, self.score)

    def detect(self, image) -> list[dict]:
        """[{label, score, box: [x, y, w, h] as fractions of the image}] for one PIL image."""
        from PIL import Image

        x = np.array(image.convert("RGB").resize((self.side, self.side), Image.BILINEAR), dtype=np.uint8)
        with self.lock:
            if self.closed:
                return []
            b = self.configured.create_bindings(output_buffers={self.out_name: self.out})
            b.input().set_buffer(x)
            self.configured.run([b], 5000)
            return hailo_nms_to_detections(b.output().get_buffer(), self.score)


REOPEN_S = 5.0  # after a failed reopen, how long the detector waits before trying the Hailo again


def make_detector(choice: str, model: Path, hef: Path):
    """The object detector: the Hailo's when there is one (choice 'auto' or 'hailo'), else MediaPipe on
    the CPU ('auto' or 'cpu'). None when neither works, with the reason in the log."""
    if choice in ("auto", "hailo"):
        try:
            hef = detector_hef(Path(hef))
            d = HailoDetector(hef)
            log.info("COCO detector: YOLOv8s on the Hailo (%s)", Path(hef).name)
            return d
        except Exception as e:
            log.warning("Hailo detector unavailable (%s)%s", e, "; trying the CPU one" if choice == "auto" else "")
            if choice == "hailo":
                return None
    if not model.exists():
        log.warning("no detector model at %s: run with --fetch-detector-model (about 4 MB); go_to relies on Gemma", model)
        return None
    try:
        d = Detector(model)
        log.info("COCO detector: %s on the CPU", model.name)
        return d
    except Exception as e:
        log.warning("COCO detector unavailable (%s: pip install mediapipe); go_to relies on Gemma for everything", e)
        return None


COCO_LOOKALIKES = {
    "backpack": {"suitcase", "handbag"}, "handbag": {"backpack", "suitcase"}, "suitcase": {"backpack", "handbag"},
    "chair": {"couch", "bench"}, "couch": {"chair", "bed"}, "cup": {"bowl", "wine glass", "bottle"},
    "bottle": {"cup", "vase"}, "sports ball": {"apple", "orange", "frisbee"}, "laptop": {"tv", "keyboard"},
    "tv": {"laptop"}, "cell phone": {"remote"}, "remote": {"cell phone"}, "dog": {"cat", "teddy bear"},
    "cat": {"dog", "teddy bear"}, "book": {"laptop"}, "dining table": {"bench"},
}

COCO_CLASSES = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant",
    "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
}


def fetch_detector_model(path: Path = DEFAULT_DETECTOR_MODEL, url: str = DETECTOR_MODEL_URL) -> Path:
    """Download the detector model once (about 4 MB) into vision/models/."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url} -> {path} ...", file=sys.stderr)
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(path)
    return path


# ============================================================ Gemma (through Google's API)
FRAME = ("This is one frame from a small robot dog's camera, about 15 cm above the floor, looking forward, "
         "undistorted to a 180-degree panorama: the left edge is 90 degrees to the robot's left, the right edge 90 "
         "degrees to its right, the floor right in front of the robot is at the bottom, and things at the left and "
         "right edges are beside the robot, not ahead.")


class Gemma:
    """The eyes' model, for things the detector has no class for: a vision model served by Google's
    API with the Gemini key (the Pi can't run one itself). Any vision model the API serves works.
    Measured from the Pi on a real frame: Gemma 4 (gemma-4-26b-a4b-it) thinks before every answer,
    cannot be told not to, and takes 15-20 s; gemini-3.5-flash-lite answers "is there a backpack" in
    1 s and places it in 1 s, so it is the default. The key is read from a file and never logged."""

    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, key: str, model: str = "gemini-3.5-flash-lite", timeout: float = 40.0):
        self.key, self.model, self.timeout = key.strip(), model, timeout
        self.url = self.URL.format(model=model)

    def ask(self, image_jpeg: bytes, prompt: str, json_mode: bool = False, max_tokens: int = 120) -> str:
        if json_mode:
            prompt += " Reply with the JSON only, no code fences, no words around it."
        # A thinking model (Gemma 4 on the API thinks and cannot be told not to) spends its output
        # budget on thoughts first: a 3-token budget for "yes or no" came back empty. So the budget
        # is generous and the thought parts are skipped when reading the answer.
        body = {"contents": [{"parts": [
                    {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(image_jpeg).decode()}},
                    {"text": prompt}]}],
                "generationConfig": {"temperature": 0.1, "maxOutputTokens": 600 + max_tokens}}
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "x-goog-api-key": self.key})
        data = None
        for attempt in range(2):  # the API answers 500 now and then: once more
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.loads(r.read().decode())
                break
            except urllib.error.HTTPError as e:
                if e.code < 500 or attempt:
                    raise
        try:
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        except (KeyError, IndexError, TypeError):
            raise ValueError(f"no text in the API reply: {str(data)[:200]}")
        text = text.strip()
        if text.startswith("```"):  # a fenced block despite the ask
            text = text.strip("`").split("\n", 1)[-1].rsplit("```", 1)[0].strip()
            if text.lower().startswith("json"):
                text = text[4:].strip()
        return text

    def exists(self, image_jpeg: bytes, name: str) -> bool:
        """Is ``name`` clearly in the frame? Asked before locate(): asked for a box, a small model draws
        one for almost anything ('a cup of coffee' on a breadboard); asked yes or no, it is far more honest."""
        prompt = (f"Is there a {name} clearly visible in this image? Answer with one word, yes or no.")
        self.failed = False  # set when the request failed: no answer, which is not "no"
        try:
            return self.ask(image_jpeg, prompt, max_tokens=3).strip().lower().startswith("y")
        except (urllib.error.URLError, OSError, ValueError) as e:
            log.warning("exists %r failed: %s", name, e)
            self.failed = True
            return False

    def locate(self, image_jpeg: bytes, name: str) -> tuple[list[float] | None, float, bool]:
        """Where ``name`` is in the frame: ([x, y, w, h] as fractions, confidence, bottom_known).

        Lab 5's rule: the bottom edge of a thing's box, where it meets the floor, is its distance
        (lower in the frame = nearer), so the box is asked for with its bottom spelled out. A box
        whose size is implausibly small (a model that only pointed) is kept for the bearing but
        marked bottom_known=False: the robot steers on it and never calls "arrived" from it."""
        prompt = (f"Where is the {name} in this image? Answer with JSON only: "
                  '{"found": true or false, "x": 0-1000, "bottom": 0-1000, "width": 0-1000, "height": 0-1000}: '
                  "x is the centre of it from the left edge; bottom is where it meets the floor (its lowest "
                  "visible point) from the top; width and height are its size as fractions of the image. If "
                  "there are several, pick the nearest. If it is not there, found is false.")
        self.failed = False  # set when the request failed (busy, rate-limited): no answer, which is not "not there"
        try:
            data = json.loads(self.ask(image_jpeg, prompt, json_mode=True, max_tokens=80))
            if not data.get("found"):
                return None, 0.0, False
            x = max(0.0, min(1000.0, float(data["x"]))) / 1000.0
            bottom = max(0.0, min(1000.0, float(data.get("bottom", data.get("y", 500))))) / 1000.0
            w = max(0.0, min(1000.0, float(data.get("width", 0)))) / 1000.0
            h = max(0.0, min(1000.0, float(data.get("height", 0)))) / 1000.0
            known = w >= 0.02 and h >= 0.02 and bottom > 0.0
            w, h = max(0.03, w), max(0.03, h)
            return [max(0.0, x - w / 2), max(0.0, bottom - h), w, h], 0.8, known
        except (ValueError, TypeError, KeyError, urllib.error.URLError, OSError) as e:
            log.warning("locate %r failed: %s", name, e)
            self.failed = True
            return None, 0.0, False

    INVENTORY_MAX = 8

    def inventory(self, image_jpeg: bytes) -> list[dict]:
        """The small things a person might look for later that are clearly in the frame (keys, a wallet, glasses, a
        phone, a cup, a bag ...), each with where it is and what it is on or next to: [{name, box, bottom_known, on}],
        the box as fractions like locate's. Not people, furniture, walls or the floor (the detector and the depth sense
        have those). Nothing on failure: no answer is not 'nothing there'."""
        prompt = (f"List the small objects clearly visible in this image that a person might later look for (for example"
                  f" keys, a wallet, glasses, a phone, a cup, a bottle, a bag, a remote, a book, a laptop), at most"
                  f" {self.INVENTORY_MAX}. Not people, furniture, walls, the floor or the robot. JSON only: "
                  '{"objects": [{"name": "keys", "x": 0-1000, "bottom": 0-1000, "on": "on the table"}]}: name in one to'
                  " three plain words; x is its centre from the left edge; bottom is its lowest visible point from the top;"
                  " on says what it is on or next to, in a few words. Only things you are sure of; none: an empty list.")
        try:
            data = json.loads(self.ask(image_jpeg, prompt, json_mode=True, max_tokens=60 * self.INVENTORY_MAX))
        except (ValueError, TypeError, urllib.error.URLError, OSError) as e:
            log.warning("inventory failed: %s", e)
            return []
        out = []
        for it in (data.get("objects") if isinstance(data, dict) else None) or []:
            try:
                name = " ".join(str(it["name"]).lower().split())[:40]
                x = max(0.0, min(1000.0, float(it["x"]))) / 1000.0
                bottom = it.get("bottom")
                b = max(0.0, min(1000.0, float(bottom))) / 1000.0 if bottom is not None else 0.5
            except (KeyError, TypeError, ValueError):
                continue
            if name:
                out.append({"name": name, "box": [max(0.0, x - 0.03), max(0.0, b - 0.06), 0.06, 0.06],
                            "bottom_known": bottom is not None and b > 0.0, "on": " ".join(str(it.get("on") or "").split())[:60]})
        return out[:self.INVENTORY_MAX]

    def describe(self, image_jpeg: bytes) -> str:
        prompt = (FRAME + " "
                  "Describe only what is really in the picture, in two short plain sentences, no preamble: first "
                  "the kind of place, then anything on the floor or low down that a 20 cm tall robot could bump "
                  "into, with left / ahead / right and a rough distance in metres. If the floor ahead looks clear, "
                  "say so. Never guess at things you cannot see.")
        return self.ask(image_jpeg, prompt, max_tokens=110)

    def answer(self, image_jpeg: bytes, question: str) -> str:
        prompt = (FRAME + " Answer "
                  "the question from what is really in the picture, in one or two short plain sentences, no preamble, "
                  "with left / ahead / right and rough distances in metres when they help. If the picture does not "
                  f"show the answer, say that. Question: {question}")
        return self.ask(image_jpeg, prompt, max_tokens=100)


# ============================================================ the robot server
class RobotLink:
    def __init__(self, url: str):
        self.url = url.rstrip("/")
        self.aspect = 4.0 / 3.0  # frame width / height, so the disc's radius can be given in height fractions too

    def _json(self, method: str, path: str, payload: dict | None = None, timeout: float = 3.0) -> dict | None:
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(self.url + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"} if data else {})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except (urllib.error.URLError, OSError, ValueError) as e:
            log.warning("%s %s failed: %s", method, path, e)
            return None

    def frame(self) -> bytes | None:
        try:
            with urllib.request.urlopen(self.url + "/camera/raw", timeout=3.0) as r:
                return r.read() if r.status == 200 else None
        except (urllib.error.URLError, OSError):
            return None

    def status(self, source: str) -> dict:
        """The robot's cheap answer to "should I look now?": attention and others_posting."""
        return self._json("GET", "/vision?source=" + urllib.parse.quote(source)) or {"attention": True}

    def post_freespace(self, strips: list[dict], mode: str, eyes_url: str, circle: tuple[float, float, float],
                       frame_age_s: float = 0.0, source: str = "") -> dict:
        """Posts the strips with the age of the frame they came from (a slow poster must not make
        old data look fresh); the reply carries what go_to wants found and the camera's height in
        the robot's current state (lying or standing), saving a request."""
        cx, cy, r = circle
        return self._json("POST", "/vision/freespace", {"strips": strips, "mode": mode, "eyes_url": eyes_url,
                                                        "circle": [cx, cy, r, r * self.aspect],
                                                        "frame_age_s": round(frame_age_s, 2), "source": source}) or {}

    def post_surface(self, strips: list[dict], frame_age_s: float = 0.0) -> None:
        """The segmenter's strips without depth (the phone's LiDAR is the depth sense meanwhile)."""
        self._json("POST", "/vision/surface", {"strips": strips, "frame_age_s": round(frame_age_s, 2)})

    def wanted(self) -> str | None:
        return ((self._json("GET", "/vision/wanted") or {}).get("name")) or None

    def post_detections(self, dets: list[dict], size: tuple[int, int], frame_age_s: float = 0.0) -> None:
        """The detector's boxes (lab/vision.py keeps the latest): find's looks and the named obstacle rule use them."""
        self._json("POST", "/vision/detections", {"detections": [{"label": d["label"], "score": d["score"],
                                                                  "box": [round(v, 3) for v in d["box"]]} for d in dets],
                                                  "width": size[0], "height": size[1], "frame_age_s": round(frame_age_s, 2)})

    def post_target(self, name: str, box: list | None, score: float, source: str = "gemma", bottom_known: bool = True,
                    frame_age_s: float = 0.0) -> None:
        """frame_age_s: how long ago the frame the box is about was taken. The robot is turning meanwhile, and
        takes off the turning done since (lab/blind_mode.py walk_up); a box treated as current steered it wrong."""
        self._json("POST", "/vision/target", {"name": name, "box": [round(v, 3) for v in box] if box else None,
                                              "score": score, "source": source, "bottom_known": bottom_known,
                                              "frame_age_s": round(frame_age_s, 2)})

    def post_scene(self, text: str) -> None:
        self._json("POST", "/vision/scene", {"text": text})


# ============================================================ the service
class TargetTracker:
    """What to tell the robot after each of Gemma's answers about the wanted thing.

    A box goes to the robot only when it roughly agrees with the one before (a stray box moves the robot;
    a held-back one only delays it). A disagreement or a failed request (busy, rate-limited) must not
    clear the robot's box: while the robot turns, two boxes in a row rarely agree, and a failed request
    is not "not there", so clearing on either loses the thing over and over. Only Gemma saying it is not
    there MISSES times in a row clears it; otherwise the robot keeps steering on the last good box, which
    ages out by itself (lab/blind_mode.py)."""

    MISSES = 2
    AGREE = 0.2  # centres within this (fraction of the frame) count as the same thing

    def __init__(self) -> None:
        self.previous: list[float] | None = None
        self.misses = 0

    def reset(self) -> None:
        self.previous, self.misses = None, 0

    def update(self, box: list[float] | None, failed: bool = False) -> str:
        """'post' (send the box), 'clear' (send None: it is not there), or 'hold' (send nothing)."""
        if failed:
            return "hold"
        if box is None:
            self.previous = None
            self.misses += 1
            return "clear" if self.misses >= self.MISSES else "hold"
        self.misses = 0
        prev, self.previous = self.previous, box
        if prev is None:
            return "hold"
        same = (abs(box[0] + box[2] / 2 - prev[0] - prev[2] / 2) <= self.AGREE
                and abs(box[1] + box[3] / 2 - prev[1] - prev[3] / 2) <= self.AGREE)
        return "post" if same else "hold"


DETECTOR_PATIENCE_S = 3.0  # the detector gets this long to find a thing with a class before Gemma is asked too
# Attention gating: the robot's replies say whether the eyes matter right now (a motion running or
# queued, follow mode on, a tool called in the last 10 s) and whether another eyes service is
# posting. Full rate when they matter; IDLE_HZ otherwise; asleep while another service is on.
# The cheap status poll (GET /vision) runs every POLL_S whatever the state, so a sleeping or idle
# service wakes within half a second of a tool call, well before the legs move.
IDLE_HZ = 0.2
POLL_S = 0.5
STANDBY_S = 2.0


def next_period(status: dict, hz: float) -> float | None:
    """How long until the next frame given the robot's status: None = stand down (another eyes
    service is posting), else the period for full rate or idle."""
    if status.get("others_posting"):
        return None
    return 1.0 / hz if status.get("attention") else 1.0 / IDLE_HZ


DETECT_HZ = 5.0  # the camera loop (fetch, crop, detector) while the robot needs eyes: the Hailo takes ~12 ms a frame
SURFACE_HZ = 2.0  # the segmenter's own loop runs at most this often ...
SURFACE_REUSE_S = 2.5  # ... and a depth post carries its answer only if that frame is at most this far from its own
SURFACE_INLINE_EVERY = 2  # with depth on the CPU: the segmenter runs after every 2nd depth frame, in the depth loop


@dataclass
class Frame:
    """One camera frame, fetched and undistorted once: every model and every question reads this."""
    seq: int
    jpeg: bytes  # as the camera sent it
    crop: object  # PIL image: the white-balanced undistorted view (undistort)
    geom: object  # the lens, for this frame's size (box_to_frame)
    size: tuple[int, int]  # the full frame's size
    taken: float  # time.time() when it was fetched: every box's and strip's age counts from here
    disc_jpeg: bytes | None = None  # the view as a JPEG, made the first time Gemma needs it


def disc_jpeg(f: Frame) -> bytes:
    """The frame's undistorted view as a JPEG (what Gemma is shown), encoded once per frame."""
    if f.disc_jpeg is None:
        buf = io.BytesIO()
        f.crop.save(buf, "JPEG", quality=85)
        f.disc_jpeg = buf.getvalue()
    return f.disc_jpeg


class Rate:
    """How often something happens, smoothed (for /health)."""

    def __init__(self) -> None:
        self.last, self.hz = 0.0, 0.0

    def tick(self, now: float) -> None:
        if self.last:
            dt = max(1e-3, now - self.last)
            self.hz = 1.0 / dt if not self.hz else 0.7 * self.hz + 0.3 / dt
        self.last = now


class Eyes:
    """Three loops on their own threads, so a slow model never holds up a fast one:

      camera_loop   fetches a frame, crops it once, runs the object detector on it and posts the boxes, at
                    detect_hz while the robot needs eyes (IDLE_HZ while idle; asleep while another eyes service
                    posts). On the Hailo the detector takes ~12 ms, so the named-obstacle stop sees a person
                    within about 1/detect_hz s, instead of waiting behind the depth model.
      depth_loop    takes the newest frame the camera loop has (never one it has done already), at most at hz:
                    depth (the Hailo: ~0.1 s; the CPU model: ~1 s on the Pi), then posts the strips, aged from
                    that frame, with the segmenter's latest answer if it is from about the same time.
      surface_loop  the segmenter (grass), on the newest frame, at most surface_hz: its own thread, so it
                    never slows the depth posts.
      gemma_loop    the wanted thing (find) and scene descriptions, through Google's API, on the newest frame.
    """

    def __init__(self, robot: RobotLink | None, depth: Depth | None, gemma: Gemma | None, *, hz: float,
                 describe_every: float, advertise: str, hfov_deg: float = HFOV_DEG, wb: bool = True,
                 detector: "Detector | None" = None, source: str = "", always: bool = False,
                 surface: Surface | None = None, detect_hz: float = DETECT_HZ, surface_hz: float = SURFACE_HZ):
        self.robot, self.depth, self.gemma, self.detector, self.surface = robot, depth, gemma, detector, surface
        self.source = source or socket.gethostname()
        self.always = always  # no gating: full rate whatever the robot is doing (for testing)
        self.state = "full"  # full | idle | standby, for /health
        self.detections: list[dict] = []  # the detector's latest boxes, in full-frame fractions
        self.detector_hit = 0.0  # when the detector last had a box for the wanted thing (else Gemma takes over)
        self.parked = None  # the Hailo detector, closed while follow mode has the chip (share_hailo)
        self.reopen_at = 0.0  # when to try taking the chip back again, after a failed reopen
        self.hz, self.describe_every, self.advertise, self.hfov_deg, self.wb = hz, describe_every, advertise, hfov_deg, wb
        # Without a detector the camera loop has nothing fast to feed: it fetches only as often as depth runs.
        self.detect_hz = detect_hz if detector else hz
        self.surface_hz = max(0.1, float(surface_hz))
        # With depth on the CPU the segmenter must not run beside it: both on the Pi's CPU, depth frames were 2.6 s
        # old (median) on 2026-12-01 and the walk went blind. Then it runs in the depth loop, on every
        # SURFACE_INLINE_EVERY-th frame, after that frame's depth post (depth first, always).
        self.surface_inline = bool(surface) and not isinstance(depth, HailoDepth)
        self.depth_frames = 0
        self.frame: Frame | None = None  # the newest frame
        self.lock = threading.Lock()
        self.new_frame = threading.Condition(self.lock)
        self.stop = threading.Event()  # ends every loop (the desk tests)
        self.wanted: str | None = None
        self.summary: list[dict] = []
        self.circle: tuple[float, float, float] = (0.5, 0.5, 0.5)  # the fisheye's disc (white balance, vision.in_lens)
        self.cam_height_m = CAM_HEIGHT_STANDING_M  # the robot says which (standing or lying) with each reply
        self.surface_last: tuple[float, dict] | None = None  # (frame taken, strips) of the segmenter's last answer
        self.rates = {"camera": Rate(), "detect": Rate(), "depth": Rate(), "surface": Rate()}
        # The phone's LiDAR measuring depth (the robot's status says so): the depth model stands down, freeing about a
        # core of the Pi's CPU, and the segmenter posts on its own (POST /vision/surface). It comes back the moment
        # the phone stops posting (vision.PHONE_FRESH_S), since unknown is never open.
        self.phone_live = False
        self.stats = {"frames": 0, "frame_ms": 0.0, "detect_ms": 0.0, "depth_ms": 0.0, "gemma_ms": 0.0, "surface_ms": 0.0}

    def health_stats(self) -> dict:
        return {**self.stats, **{f"{k}_hz": round(r.hz, 2) for k, r in self.rates.items()}}

    def crop(self, jpeg: bytes):
        """A frame undistorted: (PIL image of the view, the lens, full size). The camera loop calls this once
        per frame; everything else reads its Frame."""
        from PIL import Image

        im = Image.open(io.BytesIO(jpeg))
        if self.robot:
            self.robot.aspect = im.size[0] / max(1, im.size[1])
        if self.stats["frames"] % 50 == 1:  # the lens doesn't move: look for the disc now and then
            self.circle = find_circle(im)
        if self.wb:
            im = white_balance(im, self.circle)
        view, lens = undistort(im)
        return view, lens, im.size

    def newest(self) -> Frame | None:
        with self.lock:
            return self.frame

    def nap(self, seconds: float) -> None:
        self.stop.wait(max(0.0, seconds))

    # ---- camera loop: fetch, crop once, detect; a few times a second while it matters, idle otherwise
    def camera_loop(self) -> None:
        next_frame = 0.0
        seq = 0
        wanted_at = 0.0  # without depth, what find wants is asked for here, once a second
        while not self.stop.is_set():
            t0 = time.time()
            if not self.always and self.robot:
                status = self.robot.status(self.source)
                period = next_period(status, self.detect_hz)
                self.state = "standby" if period is None else ("full" if status.get("attention") else "idle")
                self.phone_live = bool(status.get("phone_live"))
                self.share_hailo(bool(status.get("following")))
                if period is None:  # another eyes service is posting: nothing to add, keep cool
                    self.nap(STANDBY_S)
                    continue
                if t0 < next_frame:  # not yet time for the next frame; just keep polling
                    self.nap(min(POLL_S, next_frame - t0))
                    continue
                next_frame = t0 + period
            else:
                next_frame = t0 + 1.0 / self.detect_hz
            jpeg = self.robot.frame() if self.robot else None
            taken = time.time()  # the frame is the camera's latest at this moment: every box's age counts from here
            if jpeg:
                self.stats["frames"] += 1
                try:
                    crop, geom, size = self.crop(jpeg)
                except Exception as e:  # a bad frame must not kill the eyes
                    log.warning("bad frame: %s", e)
                    crop = None
                if crop is not None:
                    seq += 1
                    frame = Frame(seq, jpeg, crop, geom, size, taken)
                    self.stats["frame_ms"] = (time.time() - t0) * 1000
                    self.rates["camera"].tick(taken)
                    with self.new_frame:
                        self.frame = frame
                        self.new_frame.notify_all()
                    # (else the depth posts' replies carry it; not while the phone measures: the depth loop stands down,
                    # and on 2026-12-03 Gemma never heard guide's 'trash cans', so it never tracked them)
                    if (not self.depth or self.phone_live) and self.robot and taken - wanted_at >= 1.0:
                        wanted_at = taken
                        self.wanted = self.robot.wanted()
                    if self.detector:
                        self.detect(frame)
            if self.always or not self.robot:
                self.nap(next_frame - time.time())

    def share_hailo(self, following: bool) -> None:
        """While follow mode is on, the Hailo detector lets go of the chip so the person follower has it to
        itself; when follow mode ends, the detector takes it back (retrying every REOPEN_S if that fails).
        A CPU detector never needs to: it keeps running."""
        if following and getattr(self.detector, "shares_hailo", False):
            self.parked, self.detector = self.detector, None
            self.parked.close()
            log.info("follow mode: the detector lets go of the Hailo for the person follower")
        elif not following and self.parked is not None and time.time() >= self.reopen_at:
            try:
                self.detector, self.parked = self.parked.reopen(), None
                log.info("follow mode over: the detector has the Hailo again")
            except Exception as e:
                self.reopen_at = time.time() + REOPEN_S
                log.warning("the detector could not take the Hailo back (%s); trying again in %.0f s", e, REOPEN_S)

    def detect(self, f: Frame) -> None:
        """The object detector on one frame: post its boxes, and the wanted thing's box when it has a class."""
        try:
            t1 = time.time()
            px = getattr(self.detector, "input_px", DETECT_PX)  # the Hailo takes the whole crop
            dets = self.detector.detect(f.crop.resize((px, px)) if f.crop.size[0] > px else f.crop)
            for d in dets:
                d["box"] = box_to_frame(d["box"], f.geom, f.size)
            self.detections = dets
            self.stats["detect_ms"] = (time.time() - t1) * 1000
            self.rates["detect"].tick(time.time())
            self.robot.post_detections(dets, f.size, time.time() - f.taken)
            label = Detector.wanted_label(self.wanted) if self.wanted else None
            if label:  # the wanted thing has a class: the detector's box, every frame, nearest first
                hits = [d for d in dets if Detector.matches(d["label"], label)]
                best = max(hits, key=lambda d: d["box"][1] + d["box"][3]) if hits else None  # lowest = nearest
                if best:
                    self.detector_hit = time.time()
                    self.robot.post_target(self.wanted, best["box"], best["score"], source="detector",
                                           frame_age_s=time.time() - f.taken)
                elif time.time() - self.detector_hit > DETECTOR_PATIENCE_S + 5:
                    self.robot.post_target(self.wanted, None, 0.0, source="detector")  # Gemma had its turn too
        except Exception as e:
            log.warning("detector failed: %s", e)

    # ---- depth loop: the newest frame, at most hz; the slow CPU models
    def depth_loop(self) -> None:
        if not self.depth:  # (the segmenter rides on the depth posts: strips without depth would read "all open")
            return
        done = 0  # the last frame depth ran on
        paused = False  # standing down for the phone's LiDAR
        while not self.stop.is_set():
            with self.new_frame:
                while not self.stop.is_set() and (self.frame is None or self.frame.seq == done):
                    self.new_frame.wait(POLL_S)
                f = self.frame
            if self.stop.is_set() or f is None:
                break
            done = f.seq
            t0 = time.time()
            if self.phone_live != paused:
                paused = self.phone_live
                log.info("depth: %s", "the phone's LiDAR is measuring; the depth model stands down" if paused
                         else "the depth model is back (no phone LiDAR)")
            if paused:
                if self.surface:
                    self.surface_post(f)
                elif self.robot:  # no segmenter: an empty post still says the eyes are running (vision.eyes_alive)
                    self.robot.post_surface([], frame_age_s=time.time() - f.taken)
                self.nap(t0 + 1.0 / self.surface_hz - time.time())
                continue
            self.depth_frame(f)
            self.nap(t0 + 1.0 / self.hz - time.time())

    def surface_post(self, f: Frame) -> None:
        """The segmenter on its own, while the phone measures depth: its strips, with no depth in them."""
        surf = self.surface_once(f)
        if surf and self.robot:
            self.robot.post_surface([{"name": n, **v} for n, v in surf.items()], frame_age_s=time.time() - f.taken)

    def depth_frame(self, f: Frame) -> None:
        try:
            t0 = time.time()
            closeness, metric = self.depth.closeness(f.crop)  # the undistorted view: every pixel is real, no mask
            summary = freespace_from_closeness(closeness, metric, self.hfov_deg, None, self.cam_height_m)
            self.stats["depth_ms"] = (time.time() - t0) * 1000
            if self.surface:
                surf = self.surface_near(f)
                for st in summary:
                    st.update(surf.get(st["name"], {}))
            self.summary = summary
            self.rates["depth"].tick(time.time())
            reply = self.robot.post_freespace(summary, "metric", self.advertise if self.gemma else "", self.circle,
                                              frame_age_s=time.time() - f.taken, source=self.source)
            self.depth_frames += 1
            if self.surface_inline and self.depth_frames % SURFACE_INLINE_EVERY == 0:
                self.surface_once(f)  # after the post: its answer rides on the next one
            self.wanted = reply.get("wanted") or None
            try:
                self.cam_height_m = float(reply.get("cam_height_m") or self.cam_height_m)
            except (TypeError, ValueError):
                pass
        except Exception as e:  # a bad frame must not kill the eyes
            log.warning("depth failed: %s", e)

    def surface_once(self, f: Frame) -> dict:
        """The segmenter on one frame: its strips (grass, sidewalk, road), kept as surface_last."""
        t1 = time.time()
        try:
            labels = self.surface.labels(f.crop)
            from PIL import Image

            rgb = np.asarray(f.crop.convert("RGB").resize((labels.shape[1], labels.shape[0]), Image.BILINEAR), dtype=np.uint8)
            surf = surface_strips(labels, None, self.hfov_deg, self.cam_height_m, rgb)
        except Exception as e:  # the segmenter failing must not take the depth sense with it
            log.warning("segmenter failed: %s", e)
            self.surface_last = None
            return {}
        self.surface_last = (f.taken, surf)
        self.stats["surface_ms"] = (time.time() - t1) * 1000
        self.rates["surface"].tick(time.time())
        return surf

    def surface_near(self, f: Frame) -> dict:
        """The segmenter's latest strips if its frame is within SURFACE_REUSE_S of this one (the ground ahead
        changes slowly at a walk, but not while turning), else nothing (no grass data: the rule stands aside)."""
        last = self.surface_last
        if last is None or abs(f.taken - last[0]) > SURFACE_REUSE_S:
            return {}
        return last[1]

    # ---- segmenter loop: the newest frame, at most surface_hz
    def surface_loop(self) -> None:
        if not self.surface or not self.depth or self.surface_inline:  # (its strips ride on the depth posts)
            return
        done = 0
        while not self.stop.is_set():
            with self.new_frame:
                while not self.stop.is_set() and (self.frame is None or self.frame.seq == done):
                    self.new_frame.wait(POLL_S)
                f = self.frame
            if self.stop.is_set() or f is None:
                break
            done = f.seq
            t0 = time.time()
            if not self.phone_live:  # (with the phone measuring, the depth loop runs the segmenter and posts it)
                self.surface_once(f)
            self.nap(t0 + 1.0 / self.surface_hz - time.time())

    # ---- Gemma loop: track the wanted thing, else describe now and then
    def gemma_loop(self) -> None:
        last_described = 0.0
        confirmed: str | None = None  # the wanted thing exists() said yes to
        tracker = TargetTracker()
        last_frame = 0  # the frame last asked about: each look is at a new frame
        while not self.stop.is_set():
            f = self.newest()
            if f is None or not self.gemma or not self.robot or self.state == "standby":
                self.nap(0.5)
                continue
            t0 = time.time()
            wanted, taken, geom, size = self.wanted, f.taken, f.geom, f.size
            if wanted and self.detector and Detector.wanted_label(wanted) and time.time() - self.detector_hit <= DETECTOR_PATIENCE_S:
                self.nap(0.2)  # the detector has this one (every frame, with a real box)
                continue
            if not wanted and not (self.describe_every > 0 and time.time() - last_described >= self.describe_every):
                self.nap(0.2)  # nothing to ask: no crop, no JPEG (this used to encode one five times a second)
                continue
            if wanted:
                if f.seq == last_frame:  # no new frame since the last look: wait for one
                    self.nap(0.1)
                    continue
                last_frame = f.seq
                jpeg = disc_jpeg(f)  # Gemma sees the undistorted view, not the fisheye
                if confirmed != wanted:  # a new target: first ask whether it is there at all
                    tracker.reset()
                    there = self.gemma.exists(jpeg, wanted)
                    self.stats["gemma_ms"] = (time.time() - t0) * 1000
                    if getattr(self.gemma, "failed", False):
                        log.warning("target %r: Gemma didn't answer; asking again", wanted)
                        self.nap(1.0)
                        continue
                    if not there:
                        self.robot.post_target(wanted, None, 0.0)
                        log.info("target %r: not in the frame (%.0f ms)", wanted, (time.time() - t0) * 1000)
                        continue
                    confirmed = wanted
                box, score, known = self.gemma.locate(jpeg, wanted)
                failed = getattr(self.gemma, "failed", False)
                if box is not None:
                    box = box_to_frame(box, geom, size)
                what = tracker.update(box, failed)
                if what == "post":
                    self.robot.post_target(wanted, box, score, bottom_known=known, frame_age_s=time.time() - taken)
                elif what == "clear":
                    self.robot.post_target(wanted, None, 0.0, frame_age_s=time.time() - taken)
                log.info("target %r: %s -> %s (%.0f ms)", wanted, "no answer" if failed else
                         "box %s" % [round(v, 2) for v in box] if box else "not seen", what, (time.time() - t0) * 1000)
                if failed:
                    self.nap(1.0)  # busy or rate-limited: don't hammer the API
            elif self.describe_every > 0 and time.time() - last_described >= self.describe_every:
                confirmed = None
                tracker.reset()
                text = self.gemma.describe(disc_jpeg(f))
                if text:
                    self.robot.post_scene(text)
                    log.info("scene (%.0f ms): %s", (time.time() - t0) * 1000, text)
                last_described = time.time()
            self.stats["gemma_ms"] = (time.time() - t0) * 1000

    # ---- /exists: is a thing in the frame? (find asks this at every stop)
    def exists(self, name: str) -> dict:
        f = self.newest()
        if f is None:
            return {"found": False, "error": "no camera frame yet"}
        t0, age = time.time(), time.time() - f.taken
        label = Detector.wanted_label(name) if self.detector else None
        if label:  # a thing with a class: the detector's word, this frame
            hits = [d for d in self.detections if Detector.matches(d["label"], label)]
            if hits:
                best = max(hits, key=lambda d: d["score"])
                return {"found": True, "box": best["box"], "source": "detector", "frame_age_s": round(age, 1)}
        if not self.gemma:
            return {"found": False, "source": "detector", "frame_age_s": round(age, 1)}
        found = self.gemma.exists(disc_jpeg(f), name)
        return {"found": found, "source": "gemma", "frame_age_s": round(age, 1), "ms": round((time.time() - t0) * 1000)}

    # ---- /inventory: what small things are in the frame, and where (room memory's look_around asks at each stop)
    def inventory(self) -> dict:
        f = self.newest()
        if f is None:
            return {"objects": [], "error": "no camera frame yet"}
        if not self.gemma:
            return {"objects": [], "error": "Gemma is off (--no-gemma, or no Gemini key)"}
        t0, age = time.time(), time.time() - f.taken
        return {"objects": self.gemma.inventory(disc_jpeg(f)), "frame_age_s": round(age, 1),
                "ms": round((time.time() - t0) * 1000)}

    # ---- /look
    def look(self, question: str) -> dict:
        f = self.newest()
        if f is None:
            return {"answer": "", "error": "no camera frame yet"}
        if not self.gemma:
            return {"answer": "", "error": "Gemma is off (--no-gemma, or no Gemini key)"}
        t0, age = time.time(), time.time() - f.taken
        answer = self.gemma.answer(disc_jpeg(f), question)
        return {"answer": answer, "frame_age_s": round(age, 1), "ms": round((time.time() - t0) * 1000)}

    def serve(self, port: int) -> ThreadingHTTPServer:
        eyes = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # quiet
                pass

            def _send(self, code: int, payload: dict) -> None:
                body = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path.startswith("/health"):
                    self._send(200, {"ok": True, "depth": eyes.depth is not None, "gemma": eyes.gemma is not None,
                                     "detector": eyes.detector is not None, "detections": eyes.detections,
                                     "state": eyes.state, "source": eyes.source,
                                     "wanted": eyes.wanted, "freespace": eyes.summary, **eyes.health_stats()})
                else:
                    self._send(404, {"error": "GET /health, POST /look or POST /exists"})

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                try:
                    payload = json.loads(self.rfile.read(n).decode() or "{}")
                except ValueError:
                    return self._send(400, {"error": "bad json"})
                if self.path.startswith("/look"):
                    try:
                        return self._send(200, eyes.look(str(payload.get("question", ""))))
                    except Exception as e:
                        return self._send(500, {"answer": "", "error": f"{type(e).__name__}: {e}"})
                if self.path.startswith("/exists"):
                    try:
                        return self._send(200, eyes.exists(str(payload.get("name", ""))))
                    except Exception as e:
                        return self._send(500, {"found": False, "error": f"{type(e).__name__}: {e}"})
                if self.path.startswith("/inventory"):
                    try:
                        return self._send(200, eyes.inventory())
                    except Exception as e:
                        return self._send(500, {"objects": [], "error": f"{type(e).__name__}: {e}"})
                self._send(404, {"error": "POST /look, POST /exists or POST /inventory"})

        server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server


def fetch_depth_model(path: Path = DEFAULT_DEPTH_MODEL, url: str = DEPTH_MODEL_URL) -> Path:
    """Download the depth model once (about 99 MB) into vision/models/."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url} -> {path} ...", file=sys.stderr)
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(path)
    return path


def prefer_ipv4() -> None:
    """Try IPv4 addresses before IPv6 for every outgoing connection from this process. On a phone's
    hotspot the Pi gets IPv6 addresses that go nowhere: each call to Google hung in SYN-SENT on IPv6
    before trying IPv4, and the navigator's first Gemini call took a minute (seen on the robot). IPv6
    still works where IPv4 has no address."""
    import socket as _socket

    if getattr(_socket.getaddrinfo, "ipv4_first", False):
        return
    original = _socket.getaddrinfo

    def getaddrinfo(*args, **kwargs):
        return sorted(original(*args, **kwargs), key=lambda r: r[0] != _socket.AF_INET)

    getaddrinfo.ipv4_first = True
    _socket.getaddrinfo = getaddrinfo


def main() -> None:
    prefer_ipv4()  # Gemma through Google's API
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="http://localhost:8000", help="the robot server (through the SSH tunnel)")
    ap.add_argument("--image", help="one image instead of the robot: print the depth summary and exit")
    ap.add_argument("--look", help="with --image: a question for Gemma about it")
    ap.add_argument("--hz", type=float, default=10.0, help="depth frames per second at most while the robot needs eyes (idle: one every 5 s; the CPU model manages about 1)")
    ap.add_argument("--detect-hz", type=float, default=DETECT_HZ,
                    help="camera frames (and object detector runs) per second while the robot needs eyes; its own loop, not held up by depth")
    ap.add_argument("--surface-hz", type=float, default=SURFACE_HZ,
                    help="the segmenter's own loop (grass) runs at most this often")
    ap.add_argument("--always", action="store_true", help="full rate always: no idling, no standing down for another eyes service")
    ap.add_argument("--source", default="", help="this service's name in the robot's bookkeeping (default: the hostname)")
    ap.add_argument("--port", type=int, default=8100, help="where /look is served")
    ap.add_argument("--advertise", default="http://127.0.0.1:8100",
                    help="the url the robot uses to reach /look (127.0.0.1 works on the Pi, or through ssh -R 8100:localhost:8100)")
    ap.add_argument("--depth-on", choices=["auto", "hailo", "cpu"], default="auto",
                    help="auto: SC-Depth v3 on the Hailo-8 if its HEF is there, else Depth Anything on the CPU")
    ap.add_argument("--fetch-hailo-depth-model", metavar="HAILORT_VERSION",
                    help="download the Hailo depth HEF for this HailoRT version (e.g. 2.14.0) if it is missing")
    ap.add_argument("--depth-model", type=Path, default=DEFAULT_DEPTH_MODEL)
    ap.add_argument("--fetch-depth-model", action="store_true", help="download the depth model if it is missing")
    ap.add_argument("--metric", action="store_true", help="the depth model outputs metres (a metric-indoor export)")
    ap.add_argument("--depth-size", type=int, default=DEPTH_INPUT, help="the depth model's input in pixels (a multiple of 14; the Pi: 168)")
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--surface-model", type=Path, default=DEFAULT_SURFACE_MODEL, help="the segmenter (navigation's grass rule)")
    ap.add_argument("--fetch-surface-model", action="store_true", help="download the segmenter if it is missing (about 15 MB)")
    ap.add_argument("--no-surface", action="store_true", help="no segmenter: navigation's grass rule stays off")
    ap.add_argument("--detector-model", type=Path, default=DEFAULT_DETECTOR_MODEL)
    ap.add_argument("--fetch-detector-model", action="store_true", help="download the COCO detector model if it is missing (about 4 MB)")
    ap.add_argument("--no-detector", action="store_true")
    ap.add_argument("--detector", choices=["auto", "hailo", "cpu"], default="auto",
                    help="auto: the Hailo-8 if it can be shared (hailort.service), else MediaPipe on the CPU")
    ap.add_argument("--hailo-hef", type=Path, default=DEFAULT_HAILO_HEF, help="the Hailo detector's compiled model")
    ap.add_argument("--no-gemma", action="store_true", help="detector and depth only: nothing is sent to Google's API")
    ap.add_argument("--gemma-api-model", default="gemini-3.5-flash-lite",
                    help="any vision model the API serves: gemini-3.5-flash-lite (1 s), gemini-3.6-flash (2-3 s), gemma-4-26b-a4b-it (15-20 s: it thinks)")
    ap.add_argument("--gemma-api-key-file", type=Path, default=Path.home() / ".config" / "gemini-pupper" / "api_key",
                    help="the Gemini key (never put it in the repo); $GEMINI_API_KEY also works")
    ap.add_argument("--describe-every", type=float, default=0.0, help="seconds between scene descriptions when idle (0: never)")
    ap.add_argument("--hfov", type=float, default=HFOV_DEG, help="the camera's horizontal field of view in degrees (fisheye: 180)")
    ap.add_argument("--cam-height", type=float, default=CAM_HEIGHT_STANDING_M, help="with --image: the camera's height above the floor in metres")
    ap.add_argument("--no-white-balance", action="store_true", help="keep the frames' colors as they come (default: gray-world fix for the pink cast)")
    ap.add_argument("--save-frames", type=Path, help="with --image: write the white-balanced disc crop here (to look at it)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # stop.sh's pkill: exit normally, so the Hailo is let go

    depth = None
    if not a.no_depth:
        if a.fetch_hailo_depth_model and a.depth_on != "cpu":
            try:
                fetch_hailo_depth_model(a.fetch_hailo_depth_model)
            except Exception as e:
                log.warning("couldn't download the Hailo depth HEF: %s", e)
        if a.fetch_depth_model and a.depth_on != "hailo":
            fetch_depth_model(a.depth_model)
        depth = make_depth(a.depth_on, a.depth_model, metric=a.metric, threads=a.threads, size=a.depth_size)
    surface = None
    if not a.no_surface:
        try:
            if a.fetch_surface_model:
                fetch_surface_model(a.surface_model)
            if a.surface_model.exists():
                surface = Surface(a.surface_model, threads=a.threads)
                log.info("sidewalk segmenter %s (%d px)", a.surface_model.name, surface.size)
            else:
                log.warning("no sidewalk segmenter at %s: run with --fetch-surface-model (about 15 MB);"
                            " navigation's sidewalk rule is off", a.surface_model)
        except Exception as e:
            log.warning("sidewalk segmenter unavailable (%s); navigation's sidewalk rule is off", e)
    if surface and not depth and not a.image:
        log.warning("the sidewalk segmenter needs the depth model (its strips ride on the depth posts); it is off")
        surface = None
    detector = None
    if not a.no_detector:
        if a.fetch_detector_model and a.detector != "hailo":
            fetch_detector_model(a.detector_model)
        detector = make_detector(a.detector, a.detector_model, a.hailo_hef)
    gemma = None
    if not a.no_gemma:
        key = os.environ.get("GEMINI_API_KEY", "") or (a.gemma_api_key_file.read_text().strip() if a.gemma_api_key_file.exists() else "")
        if key:
            gemma = Gemma(key, a.gemma_api_model)
            log.info("eyes' model: %s through Google's API", a.gemma_api_model)
        else:
            log.warning("no key in $GEMINI_API_KEY or %s; Gemma is off", a.gemma_api_key_file)

    if a.image:
        from PIL import Image

        jpeg = Path(a.image).read_bytes()
        im = Image.open(io.BytesIO(jpeg))
        circle = find_circle(im)
        if not a.no_white_balance:
            im = white_balance(im, circle)
        crop, geom = undistort(im)
        if a.save_frames:
            crop.save(a.save_frames)
        print(f"  image circle: centre ({circle[0]:.2f}, {circle[1]:.2f}), radius {circle[2]:.2f} of the width"
              + ("" if circle[2] < 0.5 else " (no black border: the whole frame)"))
        buf = io.BytesIO()
        crop.save(buf, "JPEG", quality=85)
        jpeg = buf.getvalue()
        if detector:
            t0 = time.time()
            px = getattr(detector, "input_px", DETECT_PX)
            dets = detector.detect(crop.resize((px, px)) if crop.size[0] > px else crop)
            print(f"  detector ({(time.time() - t0) * 1000:.0f} ms): " + ("; ".join(
                f"{d['label']} {d['score']:.2f} at {fisheye_geom.box_bearing_deg(box_to_frame(d['box'], geom, im.size)):+.0f} deg,"
                f" row {fisheye_geom.box_nearness(box_to_frame(d['box'], geom, im.size)) or 0:.2f}" for d in dets) or "nothing"))
        if depth:
            t0 = time.time()
            closeness, metric = depth.closeness(crop)
            ms = (time.time() - t0) * 1000
            for st in freespace_from_closeness(closeness, metric, a.hfov, None, a.cam_height):
                print(f"  {st['name']:>13}: " + ("floor only" if st["base_deg"] is None else
                      f"surface base {st['base_deg']:5.1f} deg down the view -> Lab 5 row {st['nearness']:.3f}, {st['closest_m']:.2f} m"
                      f" ({'blocked' if st['nearness'] is not None and st['nearness'] >= 0.68 else 'clear'})"))
            print(f"  ({ms:.0f} ms; blocked when the base's Lab 5 row >= 0.68 of the image; the stop row is 0.794: lab/fisheye_geom.py)")
        if surface:
            t0 = time.time()
            labels = surface.labels(crop)
            rgb = np.asarray(crop.convert("RGB").resize((labels.shape[1], labels.shape[0])), dtype=np.uint8)
            surf = surface_strips(labels, None, a.hfov, a.cam_height, rgb)
            ms = (time.time() - t0) * 1000
            for name in STRIPS:
                st = surf.get(name)
                print(f"  {name:>13}: " + ("too little ground in view" if st is None else
                      f"grass at the feet {st.get('grass_near_frac', float('nan')):.0%}, 1-3 m ahead"
                      f" {st.get('grass_frac', float('nan')):.0%}; sidewalk {st.get('sidewalk_frac', float('nan')):.0%},"
                      f" road {st.get('road_frac', float('nan')):.0%}"))
            print(f"  ({ms:.0f} ms; navigation keeps off a strip at grass >= 40%: lab/vision.py GRASS_MIN)")
        if gemma and a.look:
            print("  Gemma:", gemma.answer(jpeg, a.look))
        elif gemma:
            print("  Gemma:", gemma.describe(jpeg))
        return

    eyes = Eyes(RobotLink(a.robot), depth, gemma, hz=a.hz, describe_every=a.describe_every, advertise=a.advertise,
                hfov_deg=a.hfov, wb=not a.no_white_balance, detector=detector, source=a.source, always=a.always,
                surface=surface, detect_hz=a.detect_hz, surface_hz=a.surface_hz)
    eyes.serve(a.port)
    log.info("serving /look on port %d (robot reaches it at %s); frames from %s", a.port, a.advertise, a.robot)
    threading.Thread(target=eyes.gemma_loop, daemon=True, name="gemma").start()
    threading.Thread(target=eyes.depth_loop, daemon=True, name="depth").start()
    threading.Thread(target=eyes.surface_loop, daemon=True, name="surface").start()
    try:
        eyes.camera_loop()  # the main thread: SIGTERM's exit lands here, and the Hailo is let go
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
