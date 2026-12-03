#!/usr/bin/env python3
"""Run the desk tests (a fake robot: no Pupper, no ROS, no Gemini needed).

    python3 lab/test.py            # everything: the lab's checks, then deaf mode's, blind mode's and collapse watch's
    python3 lab/test.py todo3      # one TODO (todo1 ... todo11)
    python3 lab/test.py part2      # one part of the lab (part1 ... part7; part6, the spider, is the notebook)
    python3 lab/test.py robot      # the provided robot (should always pass)
    python3 lab/test.py deaf       # deaf mode (lab/deaf_mode.py)
    python3 lab/test.py blind      # blind mode (lab/blind_mode.py); or one group: blind find (vision, walk, find, beacon, debug, behind, declarations)
    python3 lab/test.py collapse   # collapse watch (lab/collapse_watch.py)
    python3 lab/test.py nav        # navigation (lab/nav_agent.py, lab/navigation.py)
    python3 lab/test.py guide      # guide mode (lab/guide_mode.py); or one group: guide lead (lead, overhang, controls)
    python3 lab/test.py eyes       # the eyes service's loops (vision/eyes.py; needs numpy and Pillow)
    python3 lab/test.py kiosk      # the kiosk's network watch (robot/netwatch.py)
    python3 lab/test.py phone      # the iPhone LiDAR driver and its merge (vision/phone_depth.py; needs numpy)
    python3 lab/test.py memory     # room memory: look around, where is, take me to (lab/room_memory.py)
    python3 lab/test.py indoor     # indoor routes: teach the way, then through a door to it (lab/indoor_nav.py)

The lab's tests are in robot/test_tools.py, deaf mode's in robot/test_deaf_mode.py, blind mode's in
robot/test_blind_mode.py, collapse watch's in robot/test_collapse.py.
Each file runs in its own interpreter (they each install a fake ROS).
"""
import subprocess
import sys
from pathlib import Path

ROBOT = Path(__file__).resolve().parent.parent / "robot"


def run(script: str, *args: str) -> int:
    return subprocess.call([sys.executable, str(ROBOT / script), *args])


args = sys.argv[1:]
if args == ["deaf"]:
    sys.exit(run("test_deaf_mode.py"))
if args[:1] == ["blind"]:
    sys.exit(run("test_blind_mode.py", *args[1:]))
if args == ["collapse"]:
    sys.exit(run("test_collapse.py"))
if args == ["nav"]:
    sys.exit(run("test_navigation.py"))
if args[:1] == ["guide"]:
    sys.exit(run("test_guide.py", *args[1:]))
if args == ["attention"]:
    sys.exit(run("test_attention.py"))
if args == ["eyes"]:
    sys.exit(run("test_eyes.py"))
if args == ["kiosk"]:
    sys.exit(run("test_kiosk.py"))
if args == ["phone"]:
    sys.exit(run("test_phone.py"))
if args[:1] == ["memory"]:
    sys.exit(run("test_room_memory.py", *args[1:]))
if args[:1] == ["indoor"]:
    sys.exit(run("test_indoor_nav.py", *args[1:]))
if args:
    sys.exit(run("test_tools.py", *args))
lab = run("test_tools.py")
print("=" * 60)
deaf = run("test_deaf_mode.py")
print("=" * 60)
blind = run("test_blind_mode.py")
print("=" * 60)
collapse = run("test_collapse.py")
print("=" * 60)
navigation = run("test_navigation.py")
print("=" * 60)
guiding = run("test_guide.py")
print("=" * 60)
attention = run("test_attention.py")
print("=" * 60)
eyes = run("test_eyes.py")
print("=" * 60)
kiosk = run("test_kiosk.py")
print("=" * 60)
phone = run("test_phone.py")
print("=" * 60)
memory = run("test_room_memory.py")
print("=" * 60)
indoor = run("test_indoor_nav.py")
sys.exit(lab or deaf or blind or collapse or navigation or guiding or attention or eyes or kiosk or phone or memory or indoor)
