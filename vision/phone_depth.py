#!/usr/bin/env python3
"""Pupper's second pair of eyes: an iPhone Pro's LiDAR, mounted facing forward, streamed over USB by the Record3D app.

    ~/.venvs/phone/bin/python vision/phone_depth.py          # beside the robot server (robot/start.sh starts it)
    ~/.venvs/phone/bin/python vision/phone_depth.py --once   # print one frame's strips and exit (no posting)

The fisheye camera's depth is a guess from one picture, about once every 1.7 s on the Pi's CPU (lab/vision.py). The
phone's LiDAR measures distance, 10-60 times a second, in the dark too, out to about 5 m. Each frame:

  1. its depth map (about 256 x 192, metres) becomes 3D points, through the lens numbers the phone sends with it;
  2. the ground is found in the points themselves (RANSAC on the lower half), so the phone's height and tilt on its
     mount needn't be measured, and bouncing while walking doesn't matter;
  3. for each of navigation's strips the phone sees (about +-35 deg: center-left, center, center-right), the nearest
     thing standing on the ground (OBSTACLE_MIN_M to OBSTACLE_MAX_M up: from a curb stone to a branch at a person's
     head) and the nearest place the ground drops away (DROP_M or more below it: a curb down, stairs down, a ditch),
     as metres along the ground;
  4. posted to the robot server (POST /vision/phone, at most POST_HZ). lab/vision.py merges it with the fisheye's
     strips: each strip takes the nearer of the two, a drop counts as something in the way, and a strip the phone
     covers but saw too little of is closed (never "open" for want of a look).

Needs the Record3D app's USB streaming on the iPhone (plug it into the Pi, tap "Trust"), usbmuxd, and the record3d
Python package (in ~/.venvs/phone: robot/setup.sh's phone step). Nothing here moves the robot.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import threading
import time
import urllib.request

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one maths thread: on the robot, numpy's
    os.environ.setdefault(_v, "1")  # BLAS threads took 1.4 cores and starved the fisheye's depth (2026-12-02)

import numpy as np

log = logging.getLogger("phone")

STRIP_SPANS = {"center-left": (-45.0, -15.0), "center": (-15.0, 15.0), "center-right": (15.0, 45.0)}  # lab/vision.py's
COVER_MIN = 0.3  # a strip is posted when at least this much of its bearing span is in the phone's view (with how
#                  much: "cover"); lab/vision.py uses one under PHONE_COVER_ALONE only together with the fisheye's
#                  (upright, the phone sees about +-27 deg: the center strip all, the diagonals' inner 40%)
OBSTACLE_MIN_M, OBSTACLE_MAX_M = 0.03, 1.9  # above the ground: a 3 cm lip ... a branch at a person's head
DROP_M = 0.05  # this far below the ground: the ground drops away (a curb down is about 0.1-0.15 m)
# ... both within SLOPE_FROM_M; farther, each rises by SLOPE_TOL per metre, so a ramp or a cambered path (a 5% ramp
# rises 5 cm a metre, against the one ground plane fitted near the feet) isn't read as a wall or a drop. Small
# things are caught close (3 cm at 0.5 m, 6 cm at 1 m, 12 cm at 2 m), where Pupper stops for them anyway; tall ones
# at every distance. The iPhone's LiDAR is good to about a centimetre up close.
SLOPE_FROM_M, SLOPE_TOL = 0.5, 0.06
NEAR_M, FAR_M = 0.15, 5.0  # points nearer than this are the phone's own mount; LiDAR reaches about this far
SELF_M = 0.03  # an obstacle less than this ahead of Pupper's front (or behind it) is Pupper itself
COVER_BIN_DEG, COVER_BIN_POINTS, COVER_NEAR_M = 3.0, 3, 0.8  # a strip's cover: its 3-degree bins with points seen 0.8-2 m
#   off (nearer, a camera tilted down sees the ground wider than it sees anything that far: that isn't cover)
DROP_FAR_M = 2.5  # drops are looked for this far ahead (beyond, the LiDAR's grazing angle is too low to trust)
SEEN_M = 2.0  # a strip must have at least MIN_POINTS points within this (ground or not) to count as looked at
MIN_POINTS = 12  # ... and a thing or a drop needs this many points to count (one stray return isn't a wall)
GROUND_TOL_M = 0.02  # RANSAC: a point within this of the plane is ground
MIN_GROUND_SHARE = 0.15  # ... and a plane is the ground only with at least this share of the points on it
CONF_MIN = 1  # the LiDAR's confidence map: 0 low, 1 medium, 2 high
POST_HZ = 10.0
PROCESS_HZ = 5.0  # frames worked on per second at most (the phone sends 15-60): the newest one, the rest skipped
STEP = 2  # the depth map is worked on at every STEP-th pixel each way (256 x 192 -> 128 x 96): plenty for 3 cm
NICE = 10  # the same low priority as the fisheye's eyes service, so neither can starve the other
ONCE_FRAMES = 20  # --once: frames to learn the body mask from before it answers
STALL_S = 3.0  # no frame for this long counts as the stream stopped too (the library doesn't always say)
FRONT_WAIT_S = 5.0  # streaming the front camera: look again (a fresh start) after this, until it is the LiDAR
RESTART_WAIT_S = 2.0  # then, after this pause, the driver starts again as a new process (restart())
ROBOT_URL = "http://localhost:8000"


class BodyMask:
    """The part of the phone's view that Pupper's own body or the mount blocks (on our mount about 70% of it),
    learnt as it goes: a pixel that keeps reading under BODY_M, or nothing at all, in most recent frames is
    blocked, and its pixels are left out. It keeps learning, so a mount that shifts is followed."""

    BODY_M = 0.30
    KEEP = 0.9  # each frame counts this little against the ones before (about the last 10-20 frames)
    BLOCKED = 0.7  # blocked when it read near (or nothing) in this share of them

    def __init__(self, bottom: float = 0.0) -> None:
        self.score: np.ndarray | None = None
        self.bottom = max(0.0, min(0.95, bottom))  # also always blocked: this share of the picture's rows, from the bottom

    def update(self, depth: np.ndarray, conf: np.ndarray | None = None) -> np.ndarray:
        near = ~(np.isfinite(depth) & (depth >= self.BODY_M))
        if conf is not None and conf.shape == depth.shape:
            near |= conf < CONF_MIN  # the LiDAR itself unsure (it reads the body, 5 cm off, at about 0.45 m)
        if self.score is None or self.score.shape != depth.shape:
            self.score = near.astype(np.float32)
        else:
            self.score = self.KEEP * self.score + (1.0 - self.KEEP) * near
        blocked = self.score > self.BLOCKED
        if self.bottom:
            blocked = blocked.copy()
            blocked[int(round(depth.shape[0] * (1.0 - self.bottom))):] = True
        return blocked


def points(depth: np.ndarray, fx: float, fy: float, cx: float, cy: float, conf: np.ndarray | None = None,
           mask: np.ndarray | None = None) -> np.ndarray:
    """(N, 3) camera-frame points (x right, y down, z forward) for the valid depth pixels (not the masked ones)."""
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    z = depth.astype(np.float32)
    ok = np.isfinite(z) & (z > NEAR_M) & (z < FAR_M)
    if mask is not None and mask.shape == depth.shape:
        ok &= ~mask
    if conf is not None and conf.shape == depth.shape:
        ok &= conf >= CONF_MIN
    z = z[ok]
    return np.stack([(u[ok] - cx) * z / fx, (v[ok] - cy) * z / fy, z], axis=1)


def rotate_xy(pts: np.ndarray, deg: int) -> np.ndarray:
    """The points turned in the image plane (about the camera's axis) by deg (0, 90, 180, 270): which way is down
    in the picture depends on how the phone is mounted, and on what Record3D sends."""
    if deg % 360 == 0:
        return pts
    c, s_ = {90: (0, 1), 180: (-1, 0), 270: (0, -1)}[deg % 360]
    x, y = pts[:, 0], pts[:, 1]
    return np.stack([x * c - y * s_, x * s_ + y * c, pts[:, 2]], axis=1)


ORIENT = {"deg": None, "frames": 0, "ground": None, "rival": None, "wins": 0}  # the image rotation that puts the ground
#   below (found by itself, re-checked), last frame's ground, and a rival rotation that has been beating it
ORIENT_EVERY = 50  # frames between re-checks of all four
SWITCH_WINS, SWITCH_RATIO = 3, 1.5  # another rotation takes over only after winning this many re-checks in a row, by this
#   much (on the robot one frame of a wall turned 90 deg won once, and every obstacle went to the wrong strip)
PRIOR_KEEP = 0.25  # last frame's ground is kept (refined, no search) while at least this share of the points are on it


def orient(pts: np.ndarray) -> tuple[int, tuple[np.ndarray, float] | None]:
    """Which way the picture is turned: of 0, 90, 180, 270 deg, the one whose ground plane has the most points. The
    last one is kept while its ground fits (last frame's ground first: no search, see PRIOR_KEEP); all four are
    tried every ORIENT_EVERY frames or when it fails, and another rotation takes over only after beating it
    SWITCH_WINS re-checks in a row by SWITCH_RATIO. (deg, ground) or (deg, None)."""
    ORIENT["frames"] += 1
    last = ORIENT["deg"]
    g_last = None
    if last is not None:
        g_last = fit_ground(rotate_xy(pts, last), with_count=True, prior=ORIENT["ground"])
        if g_last is not None and ORIENT["frames"] % ORIENT_EVERY:
            ORIENT["ground"] = g_last[:2]
            return last, g_last[:2]
    best = (None, None, -1)
    for deg in (0, 90, 180, 270):
        g = g_last if deg == last else fit_ground(rotate_xy(pts, deg), with_count=True)
        if g is not None and g[2] > best[2]:
            best = (deg, g[:2], g[2])
    if best[0] is None:
        return (last or 0), None
    if last is None:
        ORIENT.update(deg=best[0], ground=best[1], rival=None, wins=0)
        log.info("the picture comes turned %d deg (found by itself: the ground is below that way)", best[0])
        return best[0], best[1]
    if best[0] != last and (g_last is None or best[2] >= SWITCH_RATIO * g_last[2]):
        ORIENT["wins"] = ORIENT["wins"] + 1 if ORIENT["rival"] == best[0] else 1
        ORIENT["rival"] = best[0]
        if ORIENT["wins"] >= SWITCH_WINS:  # sustained: the phone really was turned on its mount
            log.info("the phone was turned on its mount: the picture now comes turned %d deg (was %d)", best[0], last)
            ORIENT.update(deg=best[0], ground=best[1], rival=None, wins=0)
            return best[0], best[1]
        ORIENT["frames"] -= 1  # check again next frame, not in ORIENT_EVERY
        return last, (g_last[:2] if g_last is not None else None)
    ORIENT.update(rival=None, wins=0)
    if g_last is not None:
        ORIENT["ground"] = g_last[:2]
    return last, (g_last[:2] if g_last is not None else None)


def fit_ground(pts: np.ndarray, rng: np.random.Generator | None = None, iters: int = 120,
               with_count: bool = False, prior: tuple[np.ndarray, float] | None = None) -> tuple | None:
    """The ground plane (unit normal n pointing up, offset d: n.p + d = height above the ground) by RANSAC on the
    points below the camera's axis. None when there isn't a plausible one (no ground in view)."""
    rng = rng or np.random.default_rng(0)
    cand = pts  # (all of it: with the lower picture blocked by the body, the ground is only in its upper part; the
    #            levelness and height checks below keep walls and ceilings out)
    if len(cand) < 50:
        return None
    if len(cand) > 4000:
        cand = cand[rng.choice(len(cand), 4000, replace=False)]
    best, best_n = None, 0
    if prior is not None:  # last frame's ground still fits (the usual case): refine it, no search
        inl = np.abs(cand @ prior[0] + prior[1]) < GROUND_TOL_M
        if inl.sum() >= max(40, PRIOR_KEEP * len(cand)):
            best, best_n, iters = (prior[0], prior[1], inl), int(inl.sum()), 0
    for _ in range(iters):
        a, b, c = cand[rng.choice(len(cand), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-6:
            continue
        n = n / norm
        if n[1] > 0:  # point it up (up is -y for the camera)
            n = -n
        if -n[1] < 0.6:  # not level enough to be ground (the phone is tilted at most ~50 deg)
            continue
        d = -float(n @ a)
        inl = np.abs(cand @ n + d) < GROUND_TOL_M
        if inl.sum() > best_n:
            best, best_n = (n, d, inl), int(inl.sum())
    if best is None or best_n < max(40, MIN_GROUND_SHARE * len(cand)):
        return None  # (a plane through a few points where a wall meets the floor isn't the ground: it was, turned 90 deg)
    n, d, inl = best
    g = cand[inl]  # refine on the inliers: least squares through their centroid
    c0 = g.mean(axis=0)
    _, _, vt = np.linalg.svd(g - c0, full_matrices=False)
    n = vt[2] / np.linalg.norm(vt[2])
    if n[1] > 0:
        n = -n
    d = -float(n @ c0)
    if -n[1] < 0.6:  # the refit tipped it past what can be ground (a wall, the phone pointed at the floor)
        return None
    if not 0.05 <= d <= 1.5:  # the camera's height above it: not a plausible floor
        return None
    return (n, d, best_n) if with_count else (n, d)


def strips(depth: np.ndarray, fx: float, fy: float, cx: float, cy: float, conf: np.ndarray | None = None,
           mount: tuple[float, float, float] = (0.0, 0.0, 0.0), rotation: int | None = None,
           mask: np.ndarray | None = None) -> dict:
    """navigation's strips as this frame sees them: {name: {"closest_m", "drop_m", "points", "cover"}} for each strip
    the phone covers, and {"ground": {"height_m", "tilt_deg"}} or {"ground": None} (then no strips: it can't tell
    what is up). mount: (right_m, forward_m, yaw_deg), where the phone is on Pupper: metres to the right of and ahead
    of the fisheye camera at Pupper's front (every other distance on Pupper is from there), and how far it points to
    the right of straight ahead. Distances and bearings are Pupper's. rotation: how the picture is turned (0, 90,
    180, 270); None finds it (orient)."""
    raw = points(depth, fx, fy, cx, cy, conf, mask)
    if rotation is None:
        rotation, g = orient(raw)
        pts = rotate_xy(raw, rotation)
    else:
        pts = rotate_xy(raw, rotation)
        prior = ORIENT["ground"] if ORIENT.get("fixed") == rotation else None
        g = fit_ground(pts, prior=prior)  # last frame's ground first: refined, no search, while it fits
        ORIENT.update(fixed=rotation, ground=g)
    if g is None:
        return {"ground": None, "strips": {}}
    n, d = g
    fwd = np.array([0.0, 0.0, 1.0]) - n[2] * n  # the camera's forward, along the ground
    fwd /= np.linalg.norm(fwd)
    right = np.cross(n, fwd)  # n up, fwd forward: right-handed with y down means this is to the right
    if right[0] < 0:
        right = -right
    height = pts @ n + d
    along, across = pts @ fwd, pts @ right
    right_m, forward_m, yaw_deg = mount  # from the phone to Pupper's middle: turn by the yaw, then shift
    yaw = math.radians(yaw_deg)
    along, across = (along * math.cos(yaw) - across * math.sin(yaw) + forward_m,
                     along * math.sin(yaw) + across * math.cos(yaw) + right_m)
    dist = np.hypot(along, across)
    bearing = np.degrees(np.arctan2(across, along))
    # How much of each strip it really sees: the share of its bearing span (in COVER_BIN_DEG bins) with points
    # (ground or anything) between COVER_NEAR_M and SEEN_M. The lens's nominal width would count what the body blocks.
    # A thing standing nearer than COVER_NEAR_M counts too: it is what that way holds, and it hides everything behind
    # it (on 2026-12-03 a chair under 0.8 m away hid the floor beyond, every strip went unposted, and find walked into
    # the chair: a wall at 0.7 m dropped the center strip, at 0.5 m all three).
    slack = SLOPE_TOL * np.maximum(0.0, dist - SLOPE_FROM_M)
    mine = along < SELF_M  # behind Pupper's front: Pupper's own head and body, seen from a phone mounted behind it
    standing = (height >= OBSTACLE_MIN_M + slack) & (height <= OBSTACLE_MAX_M) & (dist >= NEAR_M) & ~mine
    seen_pts = ((dist >= COVER_NEAR_M) & (dist <= SEEN_M)) | (standing & (dist < COVER_NEAR_M))
    out = {}
    for name, (lo, hi) in STRIP_SPANS.items():
        bins = np.arange(lo, hi, COVER_BIN_DEG)
        hits = np.histogram(bearing[seen_pts], bins=np.append(bins, hi))[0]
        cover = float(np.mean(hits >= COVER_BIN_POINTS))
        if cover < COVER_MIN:
            continue
        inside = (bearing >= lo) & (bearing < hi)
        seen = int(np.sum(inside & (dist <= SEEN_M)))
        obst = inside & standing
        drop = inside & (height <= -(DROP_M + slack)) & (dist <= DROP_FAR_M) & ~mine
        st = {"points": seen, "closest_m": FAR_M, "drop_m": None, "cover": round(cover, 2)}
        if obst.sum() >= MIN_POINTS:
            st["closest_m"] = round(float(np.percentile(dist[obst], 5)), 2)
        if drop.sum() >= MIN_POINTS:
            # The edge hides the first stretch of the lower ground (from d up, ground `down` below is first seen at
            # edge * (d + down) / d): work back from where it is seen to where the edge is.
            edge = dist[drop] * d / (d - height[drop])
            st["drop_m"] = round(float(np.percentile(edge, 5)), 2)
        if seen < MIN_POINTS:  # looked, but saw too little (a black surface, the sun): unknown is not open
            st["closest_m"] = 0.0
        out[name] = st
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, -n[1]))))
    return {"ground": {"height_m": round(d, 3), "tilt_deg": round(tilt, 1), "rotation": rotation}, "strips": out}


# ---------------------------------------------------------------- the stream (Record3D) and the posting
def shrink(depth, conf, fx, fy, cx, cy, step: int = STEP):
    """Every step-th pixel each way, and the lens numbers to match."""
    if step <= 1:
        return depth, conf, fx, fy, cx, cy
    c = conf[::step, ::step] if conf is not None and getattr(conf, "shape", None) == depth.shape else conf
    return depth[::step, ::step], c, fx / step, fy / step, cx / step, cy / step


def post(url: str, body: dict) -> None:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1.0) as r:
        r.read()


class Stream:
    """Record3D's USB stream: the newest frame, from its own callback thread."""

    def __init__(self) -> None:
        from record3d import Record3DStream  # here: the rest of the file (and its tests) works without it

        self.cls = Record3DStream
        self.new = threading.Event()
        self.stopped = threading.Event()
        self.s = None

    def connect(self, wait_s: float = 5.0) -> bool:
        devs = self.cls.get_connected_devices()
        if not devs:
            return False
        self.s = self.cls()
        self.s.on_new_frame = self.new.set
        self.s.on_stream_stopped = self.stopped.set
        self.stopped.clear()
        self.s.connect(devs[0])
        return True

    def frame(self, timeout: float = 1.0):
        """(depth, confidence, fx, fy, cx, cy) at the depth map's own size, or None."""
        if not self.new.wait(timeout):
            return None
        self.new.clear()
        depth = np.asarray(self.s.get_depth_frame(), dtype=np.float32)
        conf = np.asarray(self.s.get_confidence_frame())
        rgb = self.s.get_rgb_frame()
        k = self.s.get_intrinsic_mat()
        sx, sy = depth.shape[1] / rgb.shape[1], depth.shape[0] / rgb.shape[0]  # the intrinsics are for the RGB frame
        return depth, (conf if conf.size else None), k.fx * sx, k.fy * sy, k.tx * sx, k.ty * sy

    def lidar(self) -> bool:
        """Whether Record3D streams the back LiDAR (1), not the front Face ID camera (0, TrueDepth). On 2026-12-03 the
        app was on the front camera: 640 x 480 depth, no confidence, looking up and back at the wall, and the
        driver took a wall 1.3 m off for the ground. Asked after the first frame (before it, the type isn't set)."""
        return self.s.get_device_type() == 1


def restart() -> None:
    """Start this driver afresh, as a new process. On 2026-12-02 a stream that stopped never came back to a new
    Record3DStream made in the same process (connected, no frames, the app still "waiting for connection")."""
    os.execv(sys.executable, [sys.executable, "-u", *sys.argv])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default=ROBOT_URL)
    env = lambda k, v: float(os.environ.get(k, v))  # noqa: E731  (robot/start.sh passes these through)
    ap.add_argument("--right-m", type=float, default=env("PUPPER_PHONE_RIGHT_M", 0.0),
                    help="how far the phone is to the right of the fisheye camera (left: negative), metres")
    ap.add_argument("--forward-m", type=float, default=env("PUPPER_PHONE_FORWARD_M", 0.0),
                    help="how far ahead of the fisheye camera at Pupper's front (behind: negative), metres")
    ap.add_argument("--rotation", default=os.environ.get("PUPPER_PHONE_ROTATION", "auto"),
                    help="how the picture comes turned: 0, 90, 180 or 270 (fixed: our mount is on its side, 270; "
                    "upright is 0), or auto")
    ap.add_argument("--mask-bottom", type=float, default=env("PUPPER_PHONE_MASK_BOTTOM", 0.0),
                    help="this share of the picture's rows, from the bottom, is always left out (Pupper's body blocks it)")
    ap.add_argument("--yaw-deg", type=float, default=env("PUPPER_PHONE_YAW_DEG", 0.0),
                    help="how far it points to the right of straight ahead (left: negative), degrees")
    ap.add_argument("--once", action="store_true", help="print one frame's strips and exit")
    ap.add_argument("--save", metavar="DIR", help="also save a raw frame (depth, confidence, lens) every --save-every s, "
                    "as .npz, to tune the thresholds on real point clouds")
    ap.add_argument("--save-every", type=float, default=2.0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    try:
        os.nice(NICE)
    except OSError:
        pass
    rotation = None if str(a.rotation).lower() == "auto" else int(a.rotation)
    stream = Stream()
    waiting_said = False
    while True:
        if not stream.connect():
            if not waiting_said:
                log.info("no iPhone streaming over USB (Record3D, USB mode); waiting for one")
                waiting_said = True
            time.sleep(2.0)
            continue
        log.info("iPhone connected: streaming LiDAR depth")
        waiting_said = False
        last_post, frames, t0, saved_at, worked_at = 0.0, 0, time.time(), 0.0, 0.0
        body = BodyMask(a.mask_bottom)
        said_at = 0.0
        last_frame = time.time()
        why = "the app ended it"
        while not stream.stopped.is_set():
            f = stream.frame()
            if f is None:
                if time.time() - last_frame > STALL_S:
                    why = f"no frame for {STALL_S:g} s"
                    break
                continue
            taken = last_frame = time.time()
            frames += 1
            if frames == 1 and not getattr(stream, "lidar", lambda: True)():
                log.warning("Record3D is streaming the iPhone's front (Face ID) camera, not its LiDAR: nothing is "
                            "posted. In the app, switch to the back (LiDAR) camera and start the USB stream again")
                if a.once:
                    print(json.dumps({"error": "front camera, not the LiDAR"}), flush=True)
                    os._exit(1)
                why = "the front camera, not the LiDAR"
                time.sleep(FRONT_WAIT_S)
                break
            if not a.once and taken - worked_at < 1.0 / PROCESS_HZ:
                continue  # the phone sends 15-60 a second: work on the newest at PROCESS_HZ, skip the rest
            worked_at = taken
            f = shrink(*f)
            blocked = body.update(f[0], f[1])
            if a.once and frames < ONCE_FRAMES:  # learn the body mask over a few frames first
                continue
            res = strips(*f[:1], *f[2:], conf=f[1], mount=(a.right_m, a.forward_m, a.yaw_deg), mask=blocked,
                         rotation=rotation)
            res["blocked_share"] = round(float(blocked.mean()), 2)
            if taken - said_at >= 30.0:
                said_at = taken
                g = res["ground"]
                log.info("%.0f%% of the view blocked by the body/mount; ground %s; strips %s", 100 * res["blocked_share"],
                         "not found" if g is None else f"{g['height_m']:.2f} m down, tilt {g['tilt_deg']:.0f} deg,"
                         f" picture turned {g['rotation']}", {n: (x["closest_m"], x["cover"]) for n, x in res["strips"].items()})
            if a.save and taken - saved_at >= a.save_every:
                saved_at = taken
                from pathlib import Path

                Path(a.save).mkdir(parents=True, exist_ok=True)
                np.savez_compressed(Path(a.save) / time.strftime("%Y%m%d-%H%M%S.npz"), depth=f[0],
                                    conf=f[1] if f[1] is not None else np.zeros(0), lens=np.array(f[2:]),
                                    strips=json.dumps(res))
            if a.once:
                print(json.dumps(res, indent=1), flush=True)
                os._exit(0)  # (record3d's library crashes tearing a live stream down at a normal exit)
            if taken - last_post < 1.0 / POST_HZ:
                continue
            last_post = taken
            payload = {"ground": res["ground"], "fps": round(frames / max(1e-3, taken - t0), 1), "worked_hz": PROCESS_HZ,
                    "strips": [{"name": n, **st} for n, st in res["strips"].items()], "frame_age_s": time.time() - taken}
            try:
                post(a.robot + "/vision/phone", payload)
            except Exception as e:  # the server restarting: keep going
                log.debug("post failed: %s", e)
        log.info("the iPhone stream stopped (%s, after %d frames); starting the driver afresh in %g s", why, frames,
                 RESTART_WAIT_S)
        time.sleep(RESTART_WAIT_S)
        restart()


if __name__ == "__main__":
    sys.exit(main())
