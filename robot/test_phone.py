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


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    PASS, FAIL = PASS + bool(ok), FAIL + (not ok)
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f": {detail}"))


def scene(height=0.30, tilt_deg=15.0, walls=(), drop=None, empty=False):
    """A depth map (z, metres) for a camera `height` up, tilted down `tilt_deg`. walls: (distance ahead, from across,
    to across, top height) boxes standing on the ground; drop: (distance ahead, how far down) a curb down."""
    v, u = np.mgrid[0:H, 0:W]
    d = np.stack([(u - W / 2 + 0.5) / F, (v - H / 2 + 0.5) / F, np.ones((H, W))], axis=-1)
    t = math.radians(tilt_deg)
    up = np.array([0.0, -math.cos(t), -math.sin(t)])
    fwd = np.array([0.0, 0.0, 1.0]) - up[2] * up
    fwd /= np.linalg.norm(fwd)
    right = np.cross(up, fwd)
    right = right if right[0] > 0 else -right
    du, df, dr = d @ up, d @ fwd, d @ right
    z = np.full((H, W), np.inf)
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
    vision.PHONE["time"] = time.time() - 5  # the phone stopped too
    check("both stale: no depth at all (navigation won't step)", vision.fresh_freespace() is None)
    fish({})
    check("the phone stale, the fisheye fresh: just the fisheye's", {s["name"]: s["closest_m"] for s in vision.fresh_freespace()}
          == {n: 2.0 for n in vision.STRIPS})
    print(f"\n{PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
