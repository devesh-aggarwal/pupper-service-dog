"""Pupper's fisheye, the way Lab 5 measured it: where in the world a pixel looks.

Lab 5 (follow_me_pupper) calibrated the lens as a double sphere camera model
(robot/camera_params.yaml: fx, fy, cx, cy, xi, alpha for the 1400 x 1050 frame) and ran its
detector on the undistorted *equirectangular* image: IMAGE_WIDTH x IMAGE_HEIGHT = 700 x 572 px
spanning H_FOV_DEG = 220 degrees across and 180 degrees top to bottom, so every row is a latitude
(0 at the top = 90 degrees up, 572 at the bottom = 90 degrees down) and every column a longitude.
Its distance sensor is the row of a thing's bottom edge, where it meets the floor: lower in the
image is nearer (Lab 5 step 4). STOP_BOTTOM = 454 is the row its follower stops at, measured on
the robot: a polite distance from a person's feet. The rules need no metres or camera height,
which is the point; where metres are wanted (how far a strip is open, dead reckoning), floor_m gives
them from the camera's measured height and horizon.

This file is the same model without numpy (lab/ runs without it in the desk tests): the inverse
projection, pixel -> ray, and the ray -> equirectangular row and column.

  unproject(u, v)             a raw-frame pixel -> a unit ray (x right, y down, z forward)
  latlon_deg(u, v)            that ray's latitude (+ down) and longitude (+ right), degrees
  nearness(u_frac, v_frac)    the equirectangular row of a point, as a fraction of IMAGE_HEIGHT
                              (Lab 5's distance sensor; STOP_NEARNESS = 454 / 572)
  bearing_deg(u_frac, ...)    the longitude: degrees right of straight ahead
  floor_m(row), floor_row(m)  a floor point's row <-> metres from the camera (measured height and horizon)
"""

from __future__ import annotations

import math

# Lab 5's calibration (follow_me_pupper/robot/camera_params.yaml), for the raw 1400 x 1050 frame.
FX = 228.81030
FY = 228.81030
CX = 680.0
CY = 479.0
XI = -0.00092
ALPHA = 0.62007
FRAME_W = 1400
FRAME_H = 1050

# Lab 5's undistorted view and its numbers (follow_me_pupper/lab/boxes.py, lab/target_lock.py).
IMAGE_WIDTH = 700
IMAGE_HEIGHT = 572
H_FOV_DEG = 220.0
STOP_BOTTOM = 454  # px: the follower stops when the person's feet reach this row (measured on the robot)
STOP_NEARNESS = STOP_BOTTOM / IMAGE_HEIGHT  # 0.794
SLOWDOWN_PX = 120  # px before STOP_BOTTOM over which the follower slows to a stop (lab/target_lock.py)
SLOW_NEARNESS = (STOP_BOTTOM - SLOWDOWN_PX) / IMAGE_HEIGHT  # 0.584
STOP_TOLERANCE_PX = 15  # px: within this of STOP_BOTTOM the follower stands still


def unproject(u: float, v: float) -> tuple[float, float, float] | None:
    """A raw-frame pixel -> a unit ray (x right, y down, z forward), or None outside the lens."""
    mx = (u - CX) / FX
    my = (v - CY) / FY
    r2 = mx * mx + my * my
    inner = 1.0 - (2.0 * ALPHA - 1.0) * r2
    if inner < 0.0:
        return None  # outside the image circle
    mz = (1.0 - ALPHA * ALPHA * r2) / (ALPHA * math.sqrt(inner) + 1.0 - ALPHA)
    k = (mz * XI + math.sqrt(mz * mz + (1.0 - XI * XI) * r2)) / (mz * mz + r2)
    x, y, z = k * mx, k * my, k * mz - XI
    n = math.sqrt(x * x + y * y + z * z) or 1.0
    return x / n, y / n, z / n


def latlon_deg(u: float, v: float) -> tuple[float, float] | None:
    """(latitude, longitude) in degrees of a raw-frame pixel: latitude + is down (toward the
    floor), longitude + is to the right. None outside the lens."""
    ray = unproject(u, v)
    if ray is None:
        return None
    x, y, z = ray
    return math.degrees(math.asin(max(-1.0, min(1.0, y)))), math.degrees(math.atan2(x, z))


def nearness(u_frac: float, v_frac: float, w: int = FRAME_W, h: int = FRAME_H) -> float | None:
    """Lab 5's distance sensor for a point given as fractions of the frame: its row in the
    equirectangular image as a fraction of IMAGE_HEIGHT (0 = straight up, 0.5 = the horizon,
    1 = straight down). Compare with STOP_NEARNESS. None outside the lens."""
    ll = latlon_deg(u_frac * w, v_frac * h)
    if ll is None:
        return None
    lat, _ = ll
    return (lat + 90.0) / 180.0


def bearing_deg(u_frac: float, v_frac: float, w: int = FRAME_W, h: int = FRAME_H) -> float | None:
    """Degrees to the right of straight ahead for a point given as fractions of the frame."""
    ll = latlon_deg(u_frac * w, v_frac * h)
    return None if ll is None else ll[1]


# Where the floor really is, measured on the robot on 2026-12-02 (the lens fitted that day), Pupper standing on a
# level floor: the lens centre is 0.150 m up (5.91 in, by ruler), and a person's toes 0.914 m (3 ft) ahead sit at
# row 339 of 572, which this lens model calls 16.7 degrees below its horizon. The true angle is
# atan(0.150 / 0.914) = 9.3 degrees: the model's horizon is 7.4 degrees too high. (The image disc agrees: its
# centre is at raw row 511 +- 4, not CY = 479, which is 8 degrees in this model.) The rows the rules use
# (STOP_BOTTOM, SLOWDOWN_PX, vision.BLOCK_NEARNESS) are rows, as in Lab 5, and stay as measured: only the
# conversions to metres below use these two numbers. Before, they took 0.22 m and no offset, and read 0.91 m as
# 0.73 m and 2 m as about 1 m.
CAM_HEIGHT_M = 0.15  # the lens centre above the floor, standing (measured)
HORIZON_DEG = 7.4  # this model's latitude of the true horizon, standing on a level floor (measured)
FAR_M = 9.0  # a floor point at or above the horizon, or farther than this, reads as this


def floor_m(row: float, cam_height_m: float = CAM_HEIGHT_M) -> float:
    """Lab 5's row of a point on the floor (a fraction of IMAGE_HEIGHT) -> metres from the camera, along the
    floor. FAR_M for a row at the horizon or above it."""
    down = row * 180.0 - 90.0 - HORIZON_DEG  # degrees below the true horizon
    if down < 0.5:
        return FAR_M
    return min(FAR_M, cam_height_m / math.tan(math.radians(down)))


def floor_row(distance_m: float, cam_height_m: float = CAM_HEIGHT_M) -> float:
    """The other way: the row of a floor point distance_m ahead of the camera."""
    down = math.degrees(math.atan2(cam_height_m, max(distance_m, 0.02)))
    return (down + HORIZON_DEG + 90.0) / 180.0


def row_after_walking(row: float, walked_m: float) -> float:
    """Where a floor point that was at ``row`` sits after the robot walked ``walked_m`` toward it:
    the row -> metres (floor_m) -> less the walk -> a row. Dead reckoning for a fix that is a second or
    two old."""
    d = floor_m(row)
    if d >= FAR_M:
        return row
    return floor_row(max(0.05, d - walked_m))


def box_nearness(box: list, w: int = FRAME_W, h: int = FRAME_H) -> float | None:
    """A box [x, y, w, h] in frame fractions -> the nearness of its bottom edge's centre."""
    return nearness(box[0] + box[2] / 2.0, box[1] + box[3], w, h)


def box_bearing_deg(box: list, w: int = FRAME_W, h: int = FRAME_H) -> float:
    """A box's bearing; outside the lens, the straight-line guess from the frame's width."""
    b = bearing_deg(box[0] + box[2] / 2.0, box[1] + box[3] / 2.0, w, h)
    return b if b is not None else (box[0] + box[2] / 2.0 - 0.5) * 180.0


if __name__ == "__main__":
    for name, u, v in (("centre", CX, CY), ("disc bottom", CX, CY + 400), ("disc right", CX + 400, CY),
                       ("STOP row on axis", CX, None)):
        if v is None:  # which raw row sits at Lab 5's STOP_BOTTOM: scan down the centre column
            for vv in range(int(CY), FRAME_H):
                n = nearness(u / FRAME_W, vv / FRAME_H)
                if n is not None and n >= STOP_NEARNESS:
                    print(f"{name}: raw row {vv} ({vv / FRAME_H:.3f} of the frame) -> nearness {n:.3f}")
                    break
            continue
        print(f"{name}: lat/lon {latlon_deg(u, v)}, nearness {nearness(u / FRAME_W, v / FRAME_H)}")
