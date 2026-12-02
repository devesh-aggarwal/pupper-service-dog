#!/usr/bin/env python3
"""Compare depth models on saved camera frames (reads images only; nothing moves).

    python3 vision/compare_depth.py ~/pupper-logs/frames/*.jpg            # Depth Anything (CPU) vs the Hailo HEF
    python3 vision/compare_depth.py --hef vision/models/fast_depth_h8l.hef frame.jpg

For each frame and model: the Lab 5 row of the nearest surface's base in each strip (lab/fisheye_geom.py; a row at
0.68 or more is "blocked", "floor" is nothing standing on the floor). A usable model reads the floor near the feet
much closer than the horizon. On 2026-12-01's frames the Hailo-8L builds of SC-Depth v3 and FastDepth didn't: they
read about the same everywhere, which counts as a wall in every direction.
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eyes  # noqa: E402


def strips_line(strips: list[dict]) -> str:
    return " | ".join(f"{s['name']}: " + ("floor" if s["nearness"] is None else f"{s['nearness']:.2f}") for s in strips)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames", nargs="+", type=Path)
    ap.add_argument("--hef", type=Path, default=None, help="the Hailo depth model (default: the first of HAILO_DEPTH_HEFS)")
    ap.add_argument("--depth-model", type=Path, default=eyes.DEFAULT_DEPTH_MODEL)
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    from PIL import Image

    models = [("cpu", eyes.Depth(a.depth_model, size=224))] if a.depth_model.exists() else []
    hef = a.hef or eyes.hailo_depth_hef()
    if hef is not None:
        try:
            models.append((f"hailo ({hef.name})", eyes.HailoDepth(hef)))
        except Exception as e:  # no chip, wrong build ("Invalid HEF"), ...
            print(f"(no Hailo model: {e})")
    for f in a.frames:
        im = Image.open(f)
        c = eyes.find_circle(im)
        im = eyes.white_balance(im, c)
        crop, geom = eyes.crop_to_circle(im, c)
        print("==", f.name)
        for name, d in models:
            y, metric = d.closeness(crop)
            h, w = y.shape
            feet = float(np.median(y[int(h * .85):int(h * .95), int(w * .4):int(w * .6)]))
            horizon = float(np.median(y[int(h * .45):int(h * .55), int(w * .4):int(w * .6)]))
            st = eyes.freespace_from_closeness(y, metric, eyes.HFOV_DEG, eyes.ellipse_mask(h, w), 0.22, geom, im.size)
            print(f"   {name:<28} closeness at the feet {feet:.3f}, at the horizon {horizon:.3f}")
            print(f"   {'':<28} {strips_line(st)}")
    for _, d in models:
        if hasattr(d, "close"):
            d.close()


if __name__ == "__main__":
    main()
