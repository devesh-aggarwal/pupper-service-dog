#!/usr/bin/env python3
"""Desk tests for the eyes service's loops (vision/eyes.py, Eyes): the detector runs in its own loop, not
behind the depth model; every frame is cropped once; the segmenter runs on every other depth frame.

    python3 lab/test.py eyes

Fake models with real-time delays and a fake robot server: no Pi, no Hailo, no network. Needs numpy and
Pillow (python3 -m pip install -r vision/requirements.txt).
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vision"))

import test_tools as tt  # noqa: E402
from test_tools import check  # noqa: E402

try:
    import io

    import numpy as np
    from PIL import Image

    import eyes
except ImportError as e:
    print(f"Eyes: skipped ({e}; python3 -m pip install -r vision/requirements.txt)")
    sys.exit(0)


def jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), (120, 120, 120)).save(buf, "JPEG")
    return buf.getvalue()


class FakeRobot:
    """The robot server, as the eyes service sees it: frames, the status poll, and the posts."""

    def __init__(self, attention: bool = True, others: bool = False) -> None:
        self.aspect = 4 / 3
        self.attention, self.others = attention, others
        self.frames = 0
        self.detections: list[tuple[float, float]] = []  # (when posted, frame_age_s)
        self.freespace: list[tuple[float, float, list]] = []  # (when, frame_age_s, strips)
        self.wanted_asks = 0
        self.lock = threading.Lock()
        self.image = jpeg()

    def frame(self) -> bytes:
        with self.lock:
            self.frames += 1
        return self.image

    def status(self, source: str) -> dict:
        return {"attention": self.attention, "others_posting": self.others}

    def post_detections(self, dets, size, frame_age_s=0.0) -> None:
        with self.lock:
            self.detections.append((time.time(), frame_age_s))

    def post_freespace(self, strips, mode, eyes_url, circle, frame_age_s=0.0, source="") -> dict:
        with self.lock:
            self.freespace.append((time.time(), frame_age_s, [dict(s) for s in strips]))
        return {"wanted": None, "cam_height_m": 0.22}

    def post_target(self, *a, **k) -> None:
        pass

    def wanted(self) -> None:
        self.wanted_asks += 1
        return None


class FakeDetector:
    input_px = 320

    def __init__(self, ms: float = 10.0, fail: bool = False) -> None:
        self.ms, self.fail, self.calls = ms, fail, 0

    def detect(self, image) -> list[dict]:
        self.calls += 1
        time.sleep(self.ms / 1000)
        if self.fail:
            raise RuntimeError("detector down")
        return [{"label": "person", "score": 0.9, "box": [0.4, 0.3, 0.2, 0.5]}]


class FakeDepth:
    size = 56

    def __init__(self, ms: float = 300.0, fail: bool = False) -> None:
        self.ms, self.fail = ms, fail

    def closeness(self, image):
        time.sleep(self.ms / 1000)
        if self.fail:
            raise RuntimeError("depth down")
        return np.zeros((self.size, self.size), np.float32), None


class FakeSurface:
    size = 56

    def __init__(self) -> None:
        self.calls = 0

    def labels(self, image):
        self.calls += 1
        time.sleep(0.02)
        return np.full((14, 14), eyes.SIDEWALK, np.int16)  # all sidewalk


class FakeGemma:
    def __init__(self) -> None:
        self.calls = 0

    def exists(self, *a):
        self.calls += 1
        return False

    def describe(self, *a):
        self.calls += 1
        return ""


def run(e: "eyes.Eyes", seconds: float) -> None:
    threads = [threading.Thread(target=f, daemon=True) for f in (e.camera_loop, e.depth_loop, e.gemma_loop)]
    for t in threads:
        t.start()
    time.sleep(seconds)
    e.stop.set()
    with e.new_frame:
        e.new_frame.notify_all()
    for t in threads:
        t.join(timeout=2.0)


def make(robot, *, depth=None, detector=None, surface=None, gemma=None, hz=5.0, detect_hz=20.0, every=2) -> "eyes.Eyes":
    return eyes.Eyes(robot, depth, gemma, hz=hz, describe_every=0.0, advertise="", detector=detector, source="test",
                     surface=surface, detect_hz=detect_hz, surface_every=every)


def main() -> int:
    import logging
    logging.getLogger("eyes").setLevel(logging.CRITICAL)  # the broken-model checks would print their warnings
    print("Eyes: the detector's own loop, one crop per frame, the segmenter every other depth frame")

    # ---- 1. the detector isn't held up by depth
    robot, det, depth, surf = FakeRobot(), FakeDetector(), FakeDepth(ms=300), FakeSurface()
    e = make(robot, depth=depth, detector=det, surface=surf)
    crops = {"n": 0}
    real_crop = e.crop

    def counting_crop(j):
        crops["n"] += 1
        return real_crop(j)

    e.crop = counting_crop
    seqs = []
    real_depth_frame = e.depth_frame
    e.depth_frame = lambda f: seqs.append(f.seq) or real_depth_frame(f)
    run(e, 2.0)
    nd, nf = len(robot.detections), len(robot.freespace)
    check("the detector posts at its own rate (20 Hz asked), not depth's: many boxes per depth post",
          nd >= 25 and nd >= 4 * nf, f"{nd} detection posts, {nf} depth posts in 2 s")
    check("... depth still runs, as fast as its ~0.3 s model allows (at most --hz)", 4 <= nf <= 8, f"{nf} depth posts")
    check("every frame fetched is cropped exactly once (depth, detector and Gemma share it)",
          crops["n"] == robot.frames and robot.frames > 0, f"{crops['n']} crops, {robot.frames} frames")
    check("depth never runs twice on the same frame, and always takes the newest (skipping the ones it was too slow for)",
          seqs == sorted(set(seqs)) and len(seqs) >= 4 and seqs[-1] - seqs[0] > len(seqs), f"frames {seqs}")
    ages_d = [a for _, a in robot.detections]
    ages_f = [a for _, a, _ in robot.freespace]
    check("boxes are posted fresh: aged from their frame, well under the depth model's time",
          max(ages_d) < 0.15, f"max {max(ages_d):.3f} s")
    check("depth posts say how old their frame really is (at least the model's 0.3 s)", min(ages_f) >= 0.3,
          f"min {min(ages_f):.3f} s")
    health = e.health_stats()
    check("/health shows each loop's rate and time (camera, detect, depth, surface)",
          all(k in health for k in ("camera_hz", "detect_hz", "depth_hz", "surface_hz", "detect_ms", "frame_ms"))
          and health["detect_hz"] > health["depth_hz"] > 0, str(health))

    # ---- 2. the segmenter: every other depth frame, never an old answer
    n_depth = len(robot.freespace)
    check("the segmenter runs on about every other depth frame (--surface-every 2)",
          n_depth // 2 <= surf.calls <= n_depth // 2 + 1, f"{surf.calls} segmenter runs for {n_depth} depth frames")
    check("... and every depth post still carries sidewalk_frac (reused on the frames between)",
          all(all("sidewalk_frac" in st for st in strips) for _, _, strips in robot.freespace))
    e2 = make(FakeRobot(), depth=FakeDepth(ms=0), surface=FakeSurface(), every=2)
    F = lambda seq, t: eyes.Frame(seq, b"", None, (0, 0, 1), (1, 1), t)  # noqa: E731
    e2.surface.labels = lambda im: np.full((14, 14), eyes.SIDEWALK, np.int16)
    calls = []
    real = eyes.surface_strips
    eyes.surface_strips = lambda *a, **k: calls.append(1) or real(*a, **k)
    try:
        for seq, t in enumerate([0.0, 1.0, 2.0, 3.0, 5.0, 7.0], 1):  # 1 s apart, then 2 s apart
            e2.surface_for(F(seq, t), None)
    finally:
        eyes.surface_strips = real
    check("surface_for: runs, reuses, runs, reuses at 1 s apart; runs every time when frames are 2 s apart"
          f" (over SURFACE_REUSE_S={eyes.SURFACE_REUSE_S:g})", len(calls) == 4, f"{len(calls)} runs for 6 frames")
    e3 = make(FakeRobot(), depth=FakeDepth(ms=0), surface=FakeSurface(), every=1)
    e3.surface.labels = lambda im: np.zeros((14, 14), np.int16)
    for seq in range(1, 4):
        e3.surface_for(F(seq, seq * 0.1), None)
    e4 = make(FakeRobot(), depth=FakeDepth(ms=0), surface=FakeSurface(), every=2)
    runs = {"n": 0}

    def flaky(im):
        runs["n"] += 1
        if runs["n"] == 2:
            raise RuntimeError("segmenter down")
        return np.full((14, 14), eyes.SIDEWALK, np.int16)

    e4.surface.labels = flaky
    got = [e4.surface_for(F(seq, seq * 0.5), None) for seq in (1, 2, 3, 4)]  # runs, reuses, fails, runs again
    check("a segmenter failure posts no sidewalk data (the rule stays out of the way), and the next frame runs it again",
          bool(got[0]) and got[1] == got[0] and got[2] == {} and bool(got[3]) and runs["n"] == 3,
          f"{[bool(g) for g in got]}, {runs['n']} runs")
    check("--surface-every 1: the segmenter runs on every depth frame", e3.surface_skipped == 0 and abs(e3.surface_last[0] - 0.3) < 1e-9)

    # ---- 3. one slow or broken model doesn't stop another
    robot = FakeRobot()
    run(make(robot, depth=FakeDepth(ms=50), detector=FakeDetector(fail=True)), 1.0)
    check("a failing detector doesn't stop depth posts", len(robot.freespace) >= 3 and not robot.detections,
          f"{len(robot.freespace)} depth posts")
    robot = FakeRobot()
    run(make(robot, depth=FakeDepth(ms=20, fail=True), detector=FakeDetector()), 1.0)
    check("a failing depth model doesn't stop detections", len(robot.detections) >= 10 and not robot.freespace,
          f"{len(robot.detections)} detection posts")
    robot = FakeRobot()
    run(make(robot, detector=FakeDetector()), 1.0)
    check("no depth model: the detector still posts, and the camera loop asks what find wants (once a second)",
          len(robot.detections) >= 10 and 1 <= robot.wanted_asks <= 2, f"{len(robot.detections)} posts, {robot.wanted_asks} asks")
    robot = FakeRobot()
    run(make(robot), 0.6)
    check("no depth and no detector: the camera loop still asks the robot what find wants", robot.wanted_asks >= 1)

    # ---- 4. gating, and Gemma with nothing to ask
    robot = FakeRobot(others=True)
    run(make(robot, depth=FakeDepth(ms=10), detector=FakeDetector()), 0.6)
    check("another eyes service posting: no frames fetched, nothing posted", robot.frames == 0 and not robot.detections)
    robot = FakeRobot(attention=False)
    run(make(robot, depth=FakeDepth(ms=10), detector=FakeDetector()), 1.0)
    check("idle (nothing needs the eyes): one frame at most in a second (IDLE_HZ), not detect_hz", robot.frames <= 1,
          f"{robot.frames} frames")
    robot, gemma = FakeRobot(), FakeGemma()
    e = make(robot, detector=FakeDetector(), gemma=gemma)
    run(e, 1.0)
    f = e.newest()
    check("Gemma with nothing wanted: no request and no JPEG encoded (it used to make one five times a second)",
          gemma.calls == 0 and f is not None and f.disc_jpeg is None and e.stats["gemma_ms"] == 0.0)

    print(f"\n{tt.PASS} passed, {tt.FAIL} failed")
    return 1 if tt.FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
