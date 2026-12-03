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
        return {"attention": self.attention, "others_posting": self.others, "phone_live": self.phone_live,
                "following": self.following}

    phone_live = False
    following = False
    surface_posts: list = []

    def post_surface(self, strips, frame_age_s=0.0) -> None:
        with self.lock:
            self.surface_posts.append((time.time(), frame_age_s, [dict(s) for s in strips]))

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


class FakeHailo(FakeDetector):
    """The Hailo detector as share_hailo sees it: close() lets go of the chip, reopen() takes it back."""
    shares_hailo = True

    def __init__(self, log: list, fail_reopen: int = 0) -> None:
        super().__init__()
        self.log, self.fail_reopen = log, fail_reopen

    def close(self) -> None:
        self.log.append("close")

    def reopen(self) -> "FakeHailo":
        if self.fail_reopen:
            self.fail_reopen -= 1
            self.log.append("reopen failed")
            raise RuntimeError("chip busy")
        self.log.append("reopen")
        return FakeHailo(self.log)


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

    def __init__(self, ms: float = 20.0) -> None:
        self.calls, self.ms = 0, ms

    def labels(self, image):
        self.calls += 1
        time.sleep(self.ms / 1000)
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
    threads = [threading.Thread(target=f, daemon=True) for f in (e.camera_loop, e.depth_loop, e.gemma_loop, e.surface_loop)]
    for t in threads:
        t.start()
    time.sleep(seconds)
    e.stop.set()
    with e.new_frame:
        e.new_frame.notify_all()
    for t in threads:
        t.join(timeout=2.0)


def make(robot, *, depth=None, detector=None, surface=None, gemma=None, hz=5.0, detect_hz=20.0, surface_hz=2.0) -> "eyes.Eyes":
    return eyes.Eyes(robot, depth, gemma, hz=hz, describe_every=0.0, advertise="", detector=detector, source="test",
                     surface=surface, detect_hz=detect_hz, surface_hz=surface_hz)


def main() -> int:
    import logging
    logging.getLogger("eyes").setLevel(logging.CRITICAL)  # the broken-model checks would print their warnings
    print("Eyes: the detector's own loop, one crop per frame, the segmenter's own loop, grass")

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

    # ---- 2. the segmenter: its own loop, so a slow one never slows depth; never an old answer
    check("the segmenter runs in its own loop (at most --surface-hz)", 1 <= surf.calls <= 6, f"{surf.calls} runs in 2 s")
    robot = FakeRobot()
    slow = FakeSurface(ms=600)
    e = make(robot, depth=FakeDepth(ms=50), surface=slow, hz=10.0, surface_hz=5.0)
    e.surface_inline = False  # as with depth on the Hailo: the segmenter has its own loop
    run(e, 2.0)
    check("a slow segmenter (0.6 s) doesn't slow the depth posts (0.05 s model: many posts per segmenter run)",
          len(robot.freespace) >= 3 * max(1, slow.calls), f"{len(robot.freespace)} depth posts, {slow.calls} segmenter runs")
    check("... and the depth posts carry its grass and sidewalk numbers once it has answered",
          any(all("sidewalk_frac" in st and "grass_frac" in st for st in strips) for _, _, strips in robot.freespace))
    robot = FakeRobot()
    cpu = make(robot, depth=FakeDepth(ms=100), surface=FakeSurface(ms=100), hz=10.0)
    check("depth on the CPU: the segmenter doesn't run beside it (both on the Pi's CPU, depth went 2.6 s stale)",
          cpu.surface_inline)
    run(cpu, 2.0)
    n_d, n_s = len(robot.freespace), cpu.surface.calls
    check("... it runs after every 2nd depth frame instead, in the depth loop", n_d >= 4 and abs(n_s - n_d // 2) <= 1,
          f"{n_d} depth posts, {n_s} segmenter runs")

    # ---- 2b. the phone's LiDAR measuring: the depth model stands down (about a core of the Pi's CPU back), the
    # segmenter posts on its own; the phone stopping brings the depth model straight back
    robot = FakeRobot()
    robot.phone_live, robot.surface_posts = True, []
    calls = {"n": 0}
    model = FakeDepth(ms=100)
    real_closeness = model.closeness
    model.closeness = lambda im: calls.__setitem__("n", calls["n"] + 1) or real_closeness(im)
    ph = make(robot, depth=model, surface=FakeSurface(ms=20), hz=10.0, surface_hz=4.0)
    run(ph, 1.5)
    check("the phone measuring: the fisheye's depth model doesn't run, and posts no depth",
          calls["n"] == 0 and not robot.freespace, f"{calls['n']} depth runs, {len(robot.freespace)} posts")
    check("... the segmenter posts its strips on its own (the grass rule still has them)",
          len(robot.surface_posts) >= 3 and all("grass_frac" in st for st in robot.surface_posts[-1][2]),
          f"{len(robot.surface_posts)} surface posts")
    check("... and the camera loop asks what find and guide want tracked (no depth replies carry it now)",
          1 <= robot.wanted_asks <= 2, f"{robot.wanted_asks} asks")
    robot = FakeRobot()
    robot.phone_live = True
    back = make(robot, depth=FakeDepth(ms=50), surface=FakeSurface(ms=10), hz=10.0)
    threading.Timer(0.6, lambda: setattr(robot, "phone_live", False)).start()
    run(back, 1.8)
    first = min((t for t, _, _ in robot.freespace), default=None)
    check("the phone stopping: the depth model is back within a moment", first is not None and len(robot.freespace) >= 4,
          f"{len(robot.freespace)} depth posts")
    # ---- 2c. /inventory (room memory's look_around): Gemma's list, cleaned; a bad answer is nothing, not a crash
    g = eyes.Gemma("test-key")
    g.ask = lambda *a, **k: ('{"objects": [{"name": "Car  Keys", "x": 250, "bottom": 800, "on": "on the  desk"},'
                             ' {"name": "", "x": 1}, {"x": 500}, {"name": "glasses", "x": 900}]}')
    inv = g.inventory(b"")
    check("inventory: each thing's name (cleaned), a box where its base is, and what it is on",
          [i["name"] for i in inv] == ["car keys", "glasses"] and abs(inv[0]["box"][1] + inv[0]["box"][3] - 0.8) < 1e-6
          and inv[0]["on"] == "on the desk" and inv[0]["bottom_known"] and not inv[1]["bottom_known"], str(inv))
    g.ask = lambda *a, **k: "not json"
    check("... a reply that isn't JSON: nothing (no crash)", g.inventory(b"") == [])
    from PIL import Image

    img = Image.new("RGB", (56, 56), (120, 120, 120))
    F = lambda seq, t: eyes.Frame(seq, b"", img, (0, 0, 1), (1, 1), t)  # noqa: E731
    e2 = make(FakeRobot(), depth=FakeDepth(ms=0), surface=FakeSurface(ms=0))
    e2.surface_once(F(1, 10.0))
    check("surface_near: the segmenter's answer for a depth frame up to SURFACE_REUSE_S away ...",
          bool(e2.surface_near(F(2, 10.0 + eyes.SURFACE_REUSE_S - 0.1))))
    check("... and nothing for one further away (no grass data: the rule stands aside, never an old answer)",
          e2.surface_near(F(3, 10.0 + eyes.SURFACE_REUSE_S + 0.5)) == {})
    e2.surface.labels = lambda im: (_ for _ in ()).throw(RuntimeError("segmenter down"))
    got = e2.surface_once(F(4, 20.0))
    check("a segmenter failure posts no surface data, and drops the last answer", got == {} and e2.surface_last is None
          and e2.surface_near(F(5, 20.0)) == {})

    # ---- 2b. grass: terrain or vegetation that is green; soil, gravel and concrete are fine
    n = 64
    lab = np.full((n, n), eyes.TERRAIN, np.int16)
    lab[:, 40:] = eyes.SIDEWALK
    rgb = np.zeros((n, n, 3), np.uint8)
    rgb[:, :20] = (70, 130, 50)  # green: grass
    rgb[:, 20:40] = (150, 120, 85)  # tan: a decomposed-granite path (still "terrain" to the model)
    rgb[:, 40:] = (150, 150, 150)  # grey concrete
    st = eyes.surface_strips(lab, rgb=rgb)
    check("grass: green terrain on the left is grass, at the feet and ahead",
          st["left"]["grass_near_frac"] == 1.0 and st["left"]["grass_frac"] == 1.0, str(st["left"]))
    check("... a tan dirt path (terrain, not green) isn't, and neither is the sidewalk",
          st["center"]["grass_near_frac"] == 0.0 and st["right"]["grass_frac"] == 0.0, str(st))
    lab2 = np.full((n, n), eyes.SIDEWALK, np.int16)
    top, bottom = eyes.ground_rows(n, eyes.CAM_HEIGHT_STANDING_M, *eyes.GRASS_FEET_M)
    lab2[top:bottom] = eyes.TERRAIN  # grass just at the feet, sidewalk beyond
    st2 = eyes.surface_strips(lab2, rgb=np.full((n, n, 3), (60, 140, 40), np.uint8))
    check("... grass at the feet and sidewalk beyond: grass_near_frac high, grass_frac low",
          st2["center"]["grass_near_frac"] >= 0.8 and st2["center"]["grass_frac"] <= 0.3, str(st2["center"]))
    # ---- 2c. the lens's colour cast: blue (the lens fitted 2026-12-02) and pink (the old one) are taken off; a lawn isn't
    from PIL import Image as _Image

    def cast(rgb_top, rgb_bottom):
        a = np.zeros((72, 96, 3), np.uint8)
        a[:36], a[36:] = rgb_top, rgb_bottom
        return _Image.fromarray(a)

    def ground_mean(im):
        return np.asarray(im, dtype=np.float32)[40:].reshape(-1, 3).mean(axis=0)

    blue = eyes.white_balance(cast((120, 160, 255), (32, 49, 152)), None)  # the field frame's ground: B/G 3.1
    m = ground_mean(blue)
    check("a deep blue cast (blue 3x green, as on the new lens) is taken off: the ground comes out about grey",
          m.max() / m.min() < 1.15, str(m.round()))
    pink = eyes.white_balance(cast((200, 150, 160), (180, 120, 130)), None)
    m = ground_mean(pink)
    check("... a pink one too (the old lens)", m.max() / m.min() < 1.15, str(m.round()))
    lawn = cast((150, 190, 230), (70, 130, 50))
    check("... but a green lawn under a blue sky is left as it is (the grass check needs it green)",
          eyes.white_balance(lawn, None) is lawn)
    check("ellipse_mask: the disc squeezed into a 256 x 320 map", eyes.ellipse_mask(256, 320).shape == (256, 320)
          and eyes.ellipse_mask(256, 320)[128, 160] and not eyes.ellipse_mask(256, 320)[0, 0])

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

    # ---- 5. follow mode: the Hailo detector lets the person follower have the chip
    robot, chip = FakeRobot(), []
    robot.following = True
    e = make(robot, depth=FakeDepth(ms=10), detector=FakeHailo(chip))
    threading.Timer(0.6, lambda: setattr(robot, "following", False)).start()
    run(e, 0.5)
    check("follow mode on: the Hailo detector closes (lets go of the chip) and posts nothing; depth keeps posting",
          chip == ["close"] and e.detector is None and not robot.detections and len(robot.freespace) >= 2,
          f"{chip}, {len(robot.detections)} detections, {len(robot.freespace)} depth posts")
    e.stop.clear()
    run(e, 0.8)
    check("follow mode over: the detector takes the chip back and posts again",
          chip == ["close", "reopen"] and e.detector is not None and len(robot.detections) >= 3,
          f"{chip}, {len(robot.detections)} detections")
    robot, chip = FakeRobot(), []
    e = make(robot, detector=FakeHailo(chip, fail_reopen=1))
    e.share_hailo(True)
    e.share_hailo(False)
    e.share_hailo(False)  # within REOPEN_S of the failure: no second try yet
    first = list(chip)
    e.reopen_at = 0.0
    e.share_hailo(False)
    check("a failed reopen waits REOPEN_S, then tries again", first == ["close", "reopen failed"]
          and chip[-1] == "reopen" and e.detector is not None, f"{chip}")
    robot = FakeRobot()
    robot.following = True
    cpu = FakeDetector()
    e = make(robot, detector=cpu)
    run(e, 0.5)
    check("follow mode with a CPU detector: it keeps running (it doesn't use the chip)",
          e.detector is cpu and len(robot.detections) >= 3, f"{len(robot.detections)} detections")

    print(f"\n{tt.PASS} passed, {tt.FAIL} failed")
    return 1 if tt.FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
