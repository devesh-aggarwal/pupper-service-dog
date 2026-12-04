#!/usr/bin/env python3
"""Desk tests for the iPhone LiDAR driver (vision/phone_depth.py) and its merge into navigation's strips
(lab/vision.py). Synthetic LiDAR frames: a camera ~30 cm up, tilted down, ray-cast against a floor, walls, a box,
a curb down. No phone, no robot.

    python3 lab/test.py phone
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "vision"), str(HERE.parent / "lab")]

import phone_depth as pd  # noqa: E402

PASS = FAIL = 0
W, H, F = 256, 192, 200.0  # the LiDAR map's size and focal length (about +-33 deg across)
PW, PH, PF = 192, 256, 185.0  # the phone upright (portrait), as measured on Pupper: 55 deg across, 69 up-down


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    PASS, FAIL = PASS + bool(ok), FAIL + (not ok)
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f": {detail}"))


def scene(height=0.30, tilt_deg=15.0, walls=(), drop=None, empty=False, size=None):
    """A depth map (z, metres) for a camera `height` up, tilted down `tilt_deg`. walls: (distance ahead, from across,
    to across, top height) boxes standing on the ground; drop: (distance ahead, how far down) a curb down."""
    W_, H_, F_ = size or (W, H, F)
    v, u = np.mgrid[0:H_, 0:W_]
    d = np.stack([(u - W_ / 2 + 0.5) / F_, (v - H_ / 2 + 0.5) / F_, np.ones((H_, W_))], axis=-1)
    t = math.radians(tilt_deg)
    up = np.array([0.0, -math.cos(t), -math.sin(t)])
    fwd = np.array([0.0, 0.0, 1.0]) - up[2] * up
    fwd /= np.linalg.norm(fwd)
    right = np.cross(up, fwd)
    right = right if right[0] > 0 else -right
    du, df, dr = d @ up, d @ fwd, d @ right
    z = np.full((H_, W_), np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        tg = np.where(du < 0, -height / du, np.inf)  # the ground
        if drop is not None:
            at, down = drop
            beyond = tg * df >= at
            tg = np.where(beyond, np.where(du < 0, -(height + down) / du, np.inf), tg)
            tg = np.where(beyond & (np.where(du < 0, -(height + down) / du, np.inf) * df < at), np.inf, tg)
        z = np.minimum(z, tg)
        for dist, a, b, top in walls:
            tw = np.where(df > 0, dist / df, np.inf)
            hgt = height + tw * du
            across = tw * dr
            hit = (hgt >= 0) & (hgt <= top) & (across >= a) & (across <= b)
            z = np.minimum(z, np.where(hit, tw, np.inf))
    depth = np.where(np.isfinite(z), z * d[..., 2], 0.0).astype(np.float32)
    if empty:
        depth[:] = 0.0
    return depth


def vision_cover_alone() -> float:
    import vision

    return vision.PHONE_COVER_ALONE


def run(**kw):
    return pd.strips(scene(**kw), F, F, W / 2, H / 2)


def main() -> int:
    print("Phone LiDAR: the strips it posts, and how navigation merges them")
    r = run()
    g = r["ground"]
    check("open floor: the ground found (camera 0.30 m up, tilted 15 deg)", g is not None and abs(g["height_m"] - 0.30) < 0.02
          and abs(g["tilt_deg"] - 15) < 2, str(g))
    check("... the phone covers the middle three strips (its view is about +-33 deg)",
          set(r["strips"]) == {"center-left", "center", "center-right"}, str(list(r["strips"])))
    check("... and all three read open (nothing within 5 m, no drop)",
          all(s["closest_m"] >= 4.9 and s["drop_m"] is None for s in r["strips"].values()), str(r["strips"]))
    r = run(walls=[(1.2, -3, 3, 1.0)])
    c = r["strips"]["center"]["closest_m"]
    check("a wall 1.2 m ahead: the center strip reads about 1.2 m", abs(c - 1.2) < 0.12, str(r["strips"]))
    r = run(walls=[(0.8, -0.6, -0.25, 0.4)])
    s = r["strips"]
    check("a box 0.8 m ahead on the left: center-left reads it, center stays open",
          abs(s["center-left"]["closest_m"] - 0.8) < 0.15 and s["center"]["closest_m"] >= 4.9, str(s))
    r = run(walls=[(1.5, -3, 3, 1.9)], tilt_deg=28.0, height=0.45)
    check("a steeper mount (28 deg, 0.45 m up): still finds the ground and the wall",
          r["ground"] is not None and abs(r["ground"]["tilt_deg"] - 28) < 3
          and abs(r["strips"]["center"]["closest_m"] - 1.5) < 0.15, str(r))
    r = run(drop=(1.0, 0.15))
    s = r["strips"]["center"]
    check("a curb down (15 cm) 1.0 m ahead: a drop at about 1 m, and nothing standing in the way",
          s["drop_m"] is not None and abs(s["drop_m"] - 1.0) < 0.2 and s["closest_m"] >= 4.9, str(r["strips"]))
    r = run(drop=(1.0, 0.03))
    check("... a 3 cm lip down isn't a drop (under DROP_M)", r["strips"]["center"]["drop_m"] is None, str(r["strips"]["center"]))
    r = run(walls=[(0.45, -0.15, 0.15, 0.035)])
    check("a 3.5 cm lip up close (0.45 m): caught (the LiDAR is good to about a centimetre there)",
          abs(r["strips"]["center"]["closest_m"] - 0.45) < 0.1, str(r["strips"]["center"]))
    r = run(walls=[(1.0, -3, 3, 0.10)])
    check("a 10 cm curb up 1.0 m ahead: caught at about 1 m", abs(r["strips"]["center"]["closest_m"] - 1.0) < 0.12,
          str(r["strips"]["center"]))
    up = scene()
    v, u = np.mgrid[0:H, 0:W]  # a 5% ramp up from 1 m ahead: re-cast against a ground that rises 5 cm a metre there
    d = np.stack([(u - W / 2 + 0.5) / F, (v - H / 2 + 0.5) / F, np.ones((H, W))], axis=-1)
    t = math.radians(15.0)
    upv = np.array([0.0, -math.cos(t), -math.sin(t)])
    fwd = np.array([0.0, 0.0, 1.0]) - upv[2] * upv
    fwd /= np.linalg.norm(fwd)
    du, df = d @ upv, d @ fwd
    with np.errstate(divide="ignore", invalid="ignore"):
        tg = np.where(du < 0, -0.30 / du, np.inf)
        on = tg * df > 1.0  # beyond 1 m: height(x) = 0.05 (x - 1) -> 0.30 + t du = 0.05 (t df - 1)
        tr = (0.30 + 0.05) / (0.05 * df - du)
        tg = np.where(on & (tr > 0), tr, tg)
    ramp = np.where(np.isfinite(tg), tg * d[..., 2], 0.0).astype(np.float32)
    r = pd.strips(ramp, F, F, W / 2, H / 2)
    check("a 5% ramp up from 1 m (a wheelchair ramp): not read as a wall", r["strips"]["center"]["closest_m"] >= 2.5,
          str(r["strips"]["center"]))
    r = run(empty=True)
    check("no returns at all (covered lens, the sun): no ground, no strips (it can't tell what is up)",
          r["ground"] is None and r["strips"] == {}, str(r))

    r = run(tilt_deg=75.0)
    check("pointed nearly straight down at the floor (held in a hand, 75 deg): no ground ahead (never a wall-like plane)",
          r["ground"] is None, str(r["ground"]))
    r = run(walls=[(1.5, -3, 3, 1.9)], tilt_deg=0.0)  # (level, 30 cm up, it sees the floor from 0.63 m)
    check("level, a wall 1.5 m off filling most of the view: the wall isn't taken for the ground (the floor is)",
          r["ground"] is not None and r["ground"]["tilt_deg"] < 10 and abs(r["strips"]["center"]["closest_m"] - 1.5) < 0.12,
          str(r))

    # ---- mounted sideways: Record3D may send the picture turned. It finds which way is down by itself.
    base = scene(walls=[(1.2, -3, 3, 1.0)])
    for k, label in ((1, "turned 90 deg"), (3, "turned 270 deg"), (2, "upside down")):
        pd.ORIENT.update(deg=None, frames=0, ground=None, rival=None, wins=0, fixed=None)
        img = np.rot90(base, k)
        h2, w2 = img.shape  # the lens centre moves with the picture (square pixels: f stays)
        r = pd.strips(img, F, F, w2 / 2, h2 / 2)
        g = r["ground"] or {}
        check(f"the picture {label}: the ground found the right way up, the wall still 1.2 m ahead, all three strips",
              g.get("tilt_deg") is not None and abs(g["tilt_deg"] - 15) < 2 and set(r["strips"]) == {"center-left", "center", "center-right"}
              and abs(r["strips"]["center"]["closest_m"] - 1.2) < 0.12, f"{g} {r['strips']}")
    pd.ORIENT.update(deg=None, frames=0, ground=None, rival=None, wins=0, fixed=None)

    # ---- 70% of the view blocked by Pupper's own body (the mount, as on the robot): it learns the mask and uses the rest
    view = scene(walls=[(1.3, -3, 3, 1.0)])
    blocked_view = view.copy()
    blocked_view[:, : int(W * 0.7)] = 0.06  # the left 70% of the picture: Pupper's body, 6 cm off
    body = pd.BodyMask()
    for _ in range(25):
        m = body.update(blocked_view)
    pd.ORIENT.update(deg=None, frames=0, ground=None, rival=None, wins=0, fixed=None)
    r = pd.strips(blocked_view, F, F, W / 2, H / 2, mask=m)
    s = r["strips"]
    check("70% of the view blocked: the mask learns it (about 70% of the pixels)", 0.65 <= m.mean() <= 0.75, f"{m.mean():.2f}")
    check("... the ground is still found in what is left", r["ground"] is not None, str(r["ground"]))
    check("... and the wall 1.3 m ahead is read where it can see (the right side)",
          any(abs(x["closest_m"] - 1.3) < 0.15 for x in s.values()), str(s))
    check("... and the blocked side isn't reported as seen (center-left: not posted, or only a little of it)",
          s.get("center-left", {}).get("cover", 0.0) < vision_cover_alone(), str({n: x["cover"] for n, x in s.items()}))
    plain = pd.strips(view, F, F, W / 2, H / 2)
    check("... (without the body in the way: the center fully, the diagonals enough to count alone)",
          plain["strips"]["center"]["cover"] == 1.0 and all(x["cover"] >= vision_cover_alone() for x in plain["strips"].values()),
          str({n: x["cover"] for n, x in plain["strips"].items()}))

    # ---- a real frame from the robot (2026-12-02): the phone upright on its mount, the bottom ~60% of the view
    # Pupper's own body (5 cm off, the LiDAR reads it about 0.45 m with low confidence; its top edge 0.6 m, medium)
    fx = np.load(HERE / "fixtures" / "phone_live_2026-12-02.npz")
    body = pd.BodyMask(0.6)
    for dd in fx["depths"]:
        m = body.update(dd.astype(np.float32), fx["conf"])
    pd.ORIENT.update(deg=None, frames=0, ground=None, rival=None, wins=0, fixed=None)
    r = pd.strips(fx["depths"][-1].astype(np.float32), *fx["lens"], conf=fx["conf"], mount=(-0.03, -0.08, 0.0), mask=m)
    check("real frame, body in the bottom of the view: the ground found in the top part (about 0.33 m down, 31 deg)",
          r["ground"] is not None and abs(r["ground"]["height_m"] - 0.33) < 0.05 and abs(r["ground"]["tilt_deg"] - 31) < 5,
          str(r["ground"]))
    check("... and Pupper's own body isn't an obstacle (nothing nearer than 1 m; the body read 0.45-0.6 m)",
          r["strips"] and all(x["closest_m"] >= 1.0 for x in r["strips"].values()), str(r["strips"]))

    # ---- a real frame from the robot (2026-12-03): the phone on its side (landscape), which sees more: the body
    # blocks about 15% of the view (upright, 70-80%), and the picture comes turned 270 deg (found by itself)
    fx = np.load(HERE / "fixtures" / "phone_landscape_2026-12-03.npz")
    body = pd.BodyMask()
    for dd in fx["depths"]:
        m = body.update(dd.astype(np.float32), fx["conf"])
    pd.ORIENT.update(deg=None, frames=0, ground=None, rival=None, wins=0, fixed=None)
    auto = pd.strips(fx["depths"][-1].astype(np.float32), *fx["lens"], conf=fx["conf"], mount=(-0.03, -0.08, 0.0), mask=m)
    check("landscape, real frame: found by itself to come turned 270 deg, the ground about 0.35 m down, 18 deg",
          auto["ground"] is not None and auto["ground"]["rotation"] == 270 and abs(auto["ground"]["height_m"] - 0.35) < 0.05
          and abs(auto["ground"]["tilt_deg"] - 18) < 5, str(auto["ground"]))
    pd.ORIENT.update(deg=None, frames=0, ground=None, rival=None, wins=0, fixed=None)
    r = pd.strips(fx["depths"][-1].astype(np.float32), *fx["lens"], conf=fx["conf"], mount=(-0.03, -0.08, 0.0), mask=m,
                  rotation=270)
    check("... and fixed at 270 (PUPPER_PHONE_ROTATION=270): the middle three strips all seen, enough each alone",
          set(r["strips"]) == {"center-left", "center", "center-right"}
          and all(x["cover"] >= vision_cover_alone() for x in r["strips"].values()),
          str({n: x["cover"] for n, x in r["strips"].items()}))
    pd.ORIENT.update(deg=None, frames=0, ground=None, rival=None, wins=0, fixed=None)
    r = pd.strips(fx["depths"][-1].astype(np.float32), *fx["lens"], conf=fx["conf"], mount=(-0.03, -0.08, 0.0), mask=m,
                  rotation=0)
    check("... the old upright setting (0) on the landscape phone: no ground, so nothing posted (never wrong strips)",
          r["ground"] is None and r["strips"] == {}, str(r["ground"]))
    pd.ORIENT.update(deg=None, frames=0, ground=None, rival=None, wins=0, fixed=None)

    # ---- a real frame (2026-12-03, later): the phone turned on its mount, so the picture comes turned 90 deg. start.sh
    # had it fixed at 270 for the old mount: no ground, nothing posted, until auto (now start.sh's default)
    fx = np.load(HERE / "fixtures" / "phone_turned90_2026-12-03.npz")
    body = pd.BodyMask()
    for dd in fx["depths"]:
        m = body.update(dd.astype(np.float32), fx["conf"])
    pd.ORIENT.update(deg=None, frames=0, ground=None, rival=None, wins=0, fixed=None)
    auto = pd.strips(fx["depths"][-1].astype(np.float32), *fx["lens"], conf=fx["conf"], mount=(-0.03, -0.08, 0.0), mask=m)
    check("the phone turned to 90: auto finds it (the ground about 0.33 m down, 11 deg) and posts the middle strips",
          auto["ground"] is not None and auto["ground"]["rotation"] == 90 and abs(auto["ground"]["height_m"] - 0.33) < 0.05
          and abs(auto["ground"]["tilt_deg"] - 11) < 5 and set(auto["strips"]) == {"center-left", "center", "center-right"},
          str(auto["ground"]))
    pd.ORIENT.update(deg=None, frames=0, ground=None, rival=None, wins=0, fixed=None)
    r = pd.strips(fx["depths"][-1].astype(np.float32), *fx["lens"], conf=fx["conf"], mount=(-0.03, -0.08, 0.0), mask=m,
                  rotation=270)
    check("... start.sh's old fixed 270 on it: no ground, nothing posted (the picture showed up sideways)",
          r["ground"] is None and r["strips"] == {}, str(r["ground"]))
    landscape = np.load(HERE / "fixtures" / "phone_landscape_2026-12-03.npz")
    pd.ORIENT.update(deg=None, frames=0, ground=None, rival=None, wins=0, fixed=None)
    lb = pd.BodyMask()
    for dd in landscape["depths"]:
        lm = lb.update(dd.astype(np.float32), landscape["conf"])
    first = pd.strips(landscape["depths"][-1].astype(np.float32), *landscape["lens"], conf=landscape["conf"], mask=lm)
    turned = [pd.strips(fx["depths"][-1].astype(np.float32), *fx["lens"], conf=fx["conf"], mask=m)
              for _ in range(pd.ORIENT_EVERY * (pd.SWITCH_WINS + 1))]
    check("auto, the phone turned on its mount while running (270 -> 90): it follows within a few re-checks, and says so",
          first["ground"]["rotation"] == 270 and turned[-1]["ground"] is not None and turned[-1]["ground"]["rotation"] == 90,
          f"{first['ground']} -> {turned[-1]['ground']}")
    pd.ORIENT.update(deg=None, frames=0, ground=None, rival=None, wins=0, fixed=None)

    # ---- the phone upright (portrait: 55 deg across), and mounted off Pupper's middle
    r = pd.strips(scene(height=0.26, tilt_deg=20.0, size=(PW, PH, PF)), PF, PF, PW / 2, PH / 2)
    s = r["strips"]
    lim = vision_cover_alone()
    check("upright: the center strip fully, the diagonals only partly (at 0.8-2 m), each with how much it saw, under"
          " what counts alone", s["center"]["cover"] == 1.0 and 0.3 <= s["center-left"]["cover"] < lim
          and 0.3 <= s["center-right"]["cover"] < lim, str({n: x["cover"] for n, x in s.items()}))
    r = pd.strips(scene(walls=[(1.0, 0.05, 0.25, 0.5)]), F, F, W / 2, H / 2, mount=(0.0, 0.0, 0.0))
    seen_mid = r["strips"]["center"]["closest_m"]
    r = pd.strips(scene(walls=[(1.0, 0.05, 0.25, 0.5)]), F, F, W / 2, H / 2, mount=(-0.12, 0.10, 0.0))
    check("mounted 12 cm left of the middle and 10 cm ahead: a box 1 m ahead of the phone is 1.1 m ahead of Pupper",
          abs(r["strips"]["center"]["closest_m"] - (seen_mid + 0.10)) < 0.04, f"{seen_mid} -> {r['strips']['center']}")
    r = pd.strips(scene(walls=[(1.5, -0.2, 0.2, 0.6)]), F, F, W / 2, H / 2, mount=(0.0, 0.0, 30.0))
    check("pointing 30 deg right: a box straight ahead of the phone is in Pupper's center-right strip",
          abs(r["strips"]["center-right"]["closest_m"] - 1.5) < 0.2 and r["strips"].get("center", {}).get("closest_m", 9) >= 4.9,
          str(r["strips"]))

    # ---- the driver's own loop (main), with a fake phone: many frames in a row, each posted (on the robot the
    # posting's variable once replaced the body mask, and the second frame crashed the driver)
    import threading

    frames_left = {"n": 30}
    posts: list = []

    class FakeStream:
        def __init__(self):
            self.stopped = threading.Event()
            self.connected = False

        def connect(self, wait_s=5.0):
            if self.connected:
                raise SystemExit  # the second connect: the test is over
            self.connected = True
            return True

        def frame(self, timeout=1.0):
            if frames_left["n"] <= 0:
                self.stopped.set()
                return None
            frames_left["n"] -= 1
            return scene(walls=[(1.2, -3, 3, 1.0)]), None, F, F, W / 2, H / 2

    real_stream, real_post, real_hz, real_argv, real_work = pd.Stream, pd.post, pd.POST_HZ, sys.argv, pd.PROCESS_HZ
    restarts: list = []

    def fake_restart():  # the real one replaces the process (os.execv): here it ends the test
        restarts.append(1)
        raise SystemExit

    pd.restart, pd.RESTART_WAIT_S = fake_restart, 0.0
    pd.Stream, pd.post, pd.POST_HZ, pd.PROCESS_HZ = FakeStream, lambda url, body: posts.append(body), 1e6, 1e6
    sys.argv = ["phone_depth.py"]
    crashed = None
    try:
        pd.main()
    except SystemExit:
        pass
    except Exception as e:
        crashed = e
    finally:
        pd.Stream, pd.post, pd.POST_HZ, sys.argv, pd.PROCESS_HZ = real_stream, real_post, real_hz, real_argv, real_work
    check("the driver's loop: 30 frames in a row, every one posted, no crash", crashed is None and len(posts) == 30
          and all(any(st["name"] == "center" and abs(st["closest_m"] - 1.2) < 0.15 for st in p["strips"]) for p in posts),
          f"{crashed!r}, {len(posts)} posts")

    # ---- CPU: on the robot the driver took 1.4 cores (every frame, full size, a fresh ground search each time, many
    # maths threads) and starved the fisheye's depth. Now: the newest frame at PROCESS_HZ, half size, last ground reused.
    frames_left["n"] = 30
    posts.clear()
    pd.Stream, pd.post, pd.POST_HZ = FakeStream, lambda url, body: posts.append(body), 1e6
    sys.argv = ["phone_depth.py"]
    try:
        pd.main()
    except SystemExit:
        pass
    finally:
        pd.Stream, pd.post, pd.POST_HZ, sys.argv = real_stream, real_post, real_hz, real_argv
    check(f"30 frames arriving at once: only the newest worked on, at most PROCESS_HZ ({pd.PROCESS_HZ:g}/s): 1 here",
          len(posts) == 1, f"{len(posts)} worked on")

    # ---- the stream stopping: on 2026-12-02 a new Record3DStream in the same process never got frames again, and the
    # library doesn't always say the stream stopped. Now: the app saying so, or no frame for STALL_S, starts the driver
    # afresh (a new process).
    check("the app ending the stream: the driver starts afresh, once (not a reconnect in the same process)",
          len(restarts) == 2, f"{len(restarts)} restarts over the two runs above")

    class SilentStream(FakeStream):
        def frame(self, timeout=1.0):  # frames stop, and nothing says so
            if frames_left["n"] <= 0:
                _t.sleep(0.01)
                return None
            frames_left["n"] -= 1
            return scene(walls=[(1.2, -3, 3, 1.0)]), None, F, F, W / 2, H / 2

    import time as _t

    frames_left["n"], real_stall = 5, pd.STALL_S
    restarts.clear()
    pd.Stream, pd.post, pd.STALL_S = SilentStream, lambda url, body: None, 0.2
    sys.argv = ["phone_depth.py"]
    t0 = _t.time()
    try:
        pd.main()
    except SystemExit:
        pass
    finally:
        pd.Stream, pd.post, pd.STALL_S, sys.argv = real_stream, real_post, real_stall, real_argv
    check("frames stopping with no word from the app: after STALL_S without one, the driver starts afresh",
          restarts == [1] and _t.time() - t0 < 2.0, f"{restarts}, {_t.time() - t0:.1f} s")

    # ---- the app on the front (Face ID) camera, not the LiDAR: on 2026-12-03 it was, and the driver took a wall for
    # the ground. Now nothing is posted, and it looks again (a fresh start) after FRONT_WAIT_S.
    class FrontStream(FakeStream):
        def lidar(self):
            return False

    frames_left["n"], real_front = 10, pd.FRONT_WAIT_S
    restarts.clear()
    posts.clear()
    pd.Stream, pd.post, pd.FRONT_WAIT_S = FrontStream, lambda url, body: posts.append(body), 0.0
    sys.argv = ["phone_depth.py"]
    try:
        pd.main()
    except SystemExit:
        pass
    finally:
        pd.Stream, pd.post, pd.FRONT_WAIT_S, sys.argv = real_stream, real_post, real_front, real_argv
    check("the front camera streaming, not the LiDAR: nothing posted, the driver starts afresh to look again",
          posts == [] and restarts == [1], f"{len(posts)} posts, {restarts}")
    import time as _t

    full = scene(walls=[(1.2, -3, 3, 1.0)])
    pd.ORIENT.update(deg=None, frames=0, ground=None, rival=None, wins=0, fixed=None)
    t0 = _t.perf_counter()
    for _ in range(20):
        pd.strips(full, F, F, W / 2, H / 2)  # the old way: full size, auto, a search every frame
    before = (_t.perf_counter() - t0) / 20
    small = pd.shrink(full, None, F, F, W / 2, H / 2)
    pd.ORIENT.update(deg=None, frames=0, ground=None, rival=None, wins=0, fixed=None)
    r0 = pd.strips(small[0], *small[2:], rotation=0)
    t0 = _t.perf_counter()
    for _ in range(20):
        r = pd.strips(small[0], *small[2:], rotation=0)
    after = (_t.perf_counter() - t0) / 20
    check(f"a frame now costs a fraction of before ({1000 * after:.1f} ms vs {1000 * before:.1f} ms here), same answer",
          after < before / 3 and abs(r["strips"]["center"]["closest_m"] - 1.2) < 0.12
          and r["ground"] is not None and r0["strips"]["center"]["closest_m"] == r["strips"]["center"]["closest_m"],
          f"{1000 * after:.1f} vs {1000 * before:.1f} ms; {r['strips'].get('center')}")

    # ---- orientation: one odd frame (a wall that fits better turned 90 deg) doesn't flip it; a real remount does
    upright = scene(walls=[(1.2, -3, 3, 1.0)])
    turned = np.rot90(upright, 1)
    pd.ORIENT.update(deg=None, frames=0, ground=None, rival=None, wins=0, fixed=None)
    for _ in range(3):
        pd.strips(upright, F, F, W / 2, H / 2)
    r = pd.strips(turned, F, F, H / 2, W / 2)
    check("auto: one frame that fits better turned doesn't flip the orientation (no strips that frame instead)",
          pd.ORIENT["deg"] == 0 and r["strips"] == {}, f"deg {pd.ORIENT['deg']}, {r['strips']}")
    for _ in range(pd.SWITCH_WINS):
        r = pd.strips(turned, F, F, H / 2, W / 2)
    check(f"... but {pd.SWITCH_WINS} in a row (the phone really was turned on its mount) does, and reads right again",
          pd.ORIENT["deg"] != 0 and abs(r["strips"]["center"]["closest_m"] - 1.2) < 0.12, f"deg {pd.ORIENT['deg']}, {r['strips']}")
    r = pd.strips(turned, F, F, H / 2, W / 2, rotation=0)
    check("with the rotation fixed (start.sh: PUPPER_PHONE_ROTATION=0) a turned picture is never re-read: no ground",
          r["ground"] is None and r["strips"] == {}, str(r))

    # ---- the merge (lab/vision.py): each strip takes the nearer; a drop is in the way; unknown is closed
    import vision

    def fish(m):  # the fisheye's strips, metric (as the desk tests post them)
        vision.update_freespace([{"name": n, "closest_m": m.get(n, 2.0)} for n in vision.STRIPS], "metric", source="t")

    fish({})
    vision.update_phone([{"name": "center", "closest_m": 1.2, "drop_m": None},
                         {"name": "center-left", "closest_m": 5.0, "drop_m": None}], frame_age_s=0.05)
    m = {s["name"]: s for s in vision.fresh_freespace()}
    check("merge: the phone's wall at 1.2 m wins over the fisheye's open center", abs(m["center"]["closest_m"] - 1.2) < 1e-6
          and m["left"]["closest_m"] == 2.0, str(m))
    fish({"center-left": 0.7})
    m = {s["name"]: s for s in vision.fresh_freespace()}
    check("... and the fisheye's 0.7 m wins over the phone's open", abs(m["center-left"]["closest_m"] - 0.7) < 1e-6, str(m))
    vision.update_phone([{"name": "center", "closest_m": 5.0, "drop_m": 0.9}], frame_age_s=0.05)
    m = {s["name"]: s for s in vision.fresh_freespace()}
    check("... a drop 0.9 m ahead counts as something in the way at 0.9 m", abs(m["center"]["closest_m"] - 0.9) < 1e-6, str(m))
    vision.FREESPACE["time"] = time.time() - 10  # the fisheye's depth went stale
    vision.update_phone([{"name": "center", "closest_m": 3.0, "drop_m": None}], frame_age_s=0.05)
    m = {s["name"]: s for s in (vision.fresh_freespace() or [])}
    check("the fisheye stale, the phone fresh: the phone's strips, every other strip closed (0 m, never open)",
          m and m["center"]["closest_m"] == 3.0 and m["left"]["closest_m"] == 0.0 and m["right"]["closest_m"] == 0.0, str(m))
    check("... and the depth age is the phone's (navigation walks on it)", vision.freespace_age() < 0.5,
          f"{vision.freespace_age():.2f}")
    ages = vision.strip_ages()
    check("... each strip has its own age (the closed ones the oldest)", ages["center"] < 0.5 and ages["left"] > 5, str(ages))
    vision.update_phone([{"name": "center", "closest_m": 3.0, "drop_m": None, "cover": 1.0},
                         {"name": "center-left", "closest_m": 4.0, "drop_m": None, "cover": 0.42}], frame_age_s=0.05)
    m = {s["name"]: s for s in (vision.fresh_freespace() or [])}
    check("upright phone alone (fisheye stale): a diagonal it sees only 42% of is closed (the rest might hold anything)",
          m["center"]["closest_m"] == 3.0 and m["center-left"]["closest_m"] == 0.0, str(m))
    fish({"center-left": 1.5})
    m = {s["name"]: s for s in vision.fresh_freespace()}
    check("... but with the fisheye's too, the nearer of the two counts", abs(m["center-left"]["closest_m"] - 1.5) < 1e-6, str(m))
    vision.FREESPACE["time"] = time.time() - 10  # the fisheye stale again
    vision.PHONE["time"] = time.time() - 5  # the phone stopped too
    check("both stale: no depth at all (navigation won't step)", vision.fresh_freespace() is None)
    fish({})
    check("the phone stale, the fisheye fresh: just the fisheye's", {s["name"]: s["closest_m"] for s in vision.fresh_freespace()}
          == {n: 2.0 for n in vision.STRIPS})

    # ---- the phone as the depth sense (the fisheye's depth model stands down while it measures): the sides nobody
    # looked at are unknown (closed, and navigation turns to look at them); the segmenter's own posts ride on the
    # phone's strips, so the grass rule still applies
    vision.FREESPACE["time"] = time.time() - 10
    vision.update_phone([{"name": n, "closest_m": 3.0, "drop_m": None, "cover": 1.0}
                         for n in ("center-left", "center", "center-right")], frame_age_s=0.05)
    check("the phone alone: the two sides nobody looked at are unknown (still closed, 0 m), the middle three not",
          vision.unknown_strips() == {"left", "right"}
          and all(st["closest_m"] == 0.0 for st in vision.fresh_freespace() if st["name"] in ("left", "right")),
          str(vision.unknown_strips()))
    vision.update_surface([{"name": "center", "grass_frac": 0.9, "grass_near_frac": 0.8, "sidewalk_frac": 0.1},
                           {"name": "nowhere", "grass_frac": 1.0}], frame_age_s=0.1)
    g = vision.grass_strips() or {}
    check("the segmenter posting on its own: its grass rides on the phone's strips (the grass rule still sees it)",
          g.get("center") == {"feet": 0.8, "ahead": 0.9} and "nowhere" not in g, str(g))
    vision.SURFACE["time"] = time.time() - 10
    check("... and an old one is dropped (no grass data: the rule stands aside, never an old answer)",
          not (vision.grass_strips() or {}).get("center"), str(vision.grass_strips()))
    vision.POSTERS.clear()
    vision.update_surface([], frame_age_s=0.0)
    check("the eyes posting only their segmenter (depth stood down for the phone): they still count as running",
          vision.eyes_alive())
    vision.PHONE["time"] = time.time() - 5
    check("... but not once the phone has stopped (then the eyes must post depth again)", not vision.eyes_alive())
    vision.update_phone([{"name": "center", "closest_m": 3.0, "drop_m": None, "cover": 1.0}], frame_age_s=0.05)
    fish({})
    check("with the fisheye's depth back, nothing is unknown", vision.unknown_strips() == set(), str(vision.unknown_strips()))

    # ---- a thing close in front (2026-12-03: a chair under 0.8 m hid the floor beyond it, the phone posted no strips
    # at all, and find walked into the chair): what stands close is what that way holds, and is posted
    for dist_m in (0.7, 0.5):
        pd.ORIENT.update(deg=None, frames=0, ground=None, rival=None, wins=0, fixed=None)
        r = pd.strips(scene(walls=[(dist_m, -3, 3, 1.0)], tilt_deg=30.0), F, F, W / 2, H / 2)
        check(f"a wall {dist_m} m ahead (nothing seen beyond it): all three strips posted, closed at {dist_m} m",
              set(r["strips"]) == {"center-left", "center", "center-right"}
              and abs(r["strips"]["center"]["closest_m"] - dist_m) < 0.05, str(r["strips"]))
    pd.ORIENT.update(deg=None, frames=0, ground=None, rival=None, wins=0, fixed=None)
    r = pd.strips(scene(walls=[(0.5, 0.0, 0.45, 0.45)], tilt_deg=30.0), F, F, W / 2, H / 2)
    s = r["strips"]
    check("a chair-sized box 0.5 m ahead on the right: the strips it is in close at 0.5 m, the left stays open",
          abs(s["center"]["closest_m"] - 0.5) < 0.05 and s["center-right"]["closest_m"] < 0.6
          and s["center-left"]["closest_m"] >= 4.9, str(s))
    pd.ORIENT.update(deg=None, frames=0, ground=None, rival=None, wins=0, fixed=None)

    # ---- the phone's strips always stop a walk (lab/vision.py path_blocked), even with PUPPER_DEPTH_OBSTACLES=off
    # (start.sh: the fisheye's guessed depth saw "something low" on clear floor); without the phone, as before
    real_use = vision.USE_DEPTH
    vision.USE_DEPTH = False
    vision.VISION.update(time=0.0, detections=[])
    vision.FREESPACE["time"] = time.time() - 10
    vision.update_phone([{"name": "center", "closest_m": 0.3, "drop_m": None, "cover": 1.0},
                         {"name": "center-left", "closest_m": 5.0, "drop_m": None, "cover": 1.0},
                         {"name": "center-right", "closest_m": 5.0, "drop_m": None, "cover": 1.0}], frame_age_s=0.05)
    why = vision.path_blocked(0.3, 0.0)
    check("depth obstacles off, the phone streaming: a thing 0.3 m ahead it sees stops a walk forward",
          bool(why) and "right in front of me" in why, str(why))
    fish({"center": 0.3})
    vision.PHONE["time"] = time.time() - 5
    check("... no phone: the fisheye's 0.3 m doesn't (depth obstacles off, as before)", vision.path_blocked(0.3, 0.0) is None,
          str(vision.path_blocked(0.3, 0.0)))
    vision.USE_DEPTH = real_use
    vision.PHONE.update(time=0.0, strips={})
    print(f"\n{PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
