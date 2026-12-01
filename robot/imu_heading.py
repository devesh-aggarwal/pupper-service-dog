#!/usr/bin/env python3
"""Print Pupper's IMU heading, to check whether it works as a compass. Read-only: it only
listens to /imu_sensor_broadcaster/imu and never moves the robot.

The IMU (a BNO08x, driven by control_board_hardware_interface's rt_bno055.cpp) runs its
magnetometer-fused "rotation vector" report, so its yaw should point at magnetic north.
Whether the motors spoil that is what this script is for.

On the Pupper, with the robot stack already running (robot/start.sh or ./run_pupper.sh):

    source /opt/ros/jazzy/setup.bash
    source ~/pupperv3-monorepo/ros2_ws/install/local_setup.bash
    export ROS_LOCALHOST_ONLY=1
    python3 robot/imu_heading.py

Each line (twice a second) shows:
  yaw      the IMU's raw yaw, degrees, counter-clockwise positive (the ROS convention)
  compass  0 = north, 90 = east (clockwise), once north is set (press Enter facing north)
  moved    how far the yaw has turned since the script started
  noise    the spread of yaw over the last 2 s (circular standard deviation, degrees)
  tilt     body tilt from level, degrees

Press Enter while Pupper faces magnetic north (use a phone's compass) to set the compass
offset; without that, compass assumes the IMU's yaw 0 is north. Ctrl+C prints a summary.

The check: point Pupper N, E, S, W (lying down, then standing, then walking straight) and
compare compass with the phone. Within about 10-15 deg standing is good enough to navigate by.
"""

from __future__ import annotations

import argparse
import collections
import math
import sys
import threading
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu

TOPIC = "/imu_sensor_broadcaster/imu"
WINDOW_S = 2.0
PRINT_EVERY_S = 0.5


def yaw_deg(q) -> float:
    """Yaw (rotation about the world's up axis) from a quaternion, degrees in (-180, 180]."""
    return math.degrees(math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)))


def tilt_deg(q) -> float:
    """Angle between the body's up axis and the world's (as robot_api.py computes it)."""
    up = max(-1.0, min(1.0, 1.0 - 2.0 * (q.x * q.x + q.y * q.y)))
    return math.degrees(math.acos(up))


def wrap(deg: float) -> float:
    """Into (-180, 180]."""
    return (deg + 180.0) % 360.0 - 180.0


def circular_spread(angles: list[float]) -> float:
    """Circular standard deviation of angles in degrees (0 when they all agree)."""
    if not angles:
        return 0.0
    s = sum(math.sin(math.radians(a)) for a in angles) / len(angles)
    c = sum(math.cos(math.radians(a)) for a in angles) / len(angles)
    r = min(1.0, math.hypot(s, c))
    return math.degrees(math.sqrt(-2.0 * math.log(r))) if r > 1e-9 else 180.0


class HeadingWatcher(Node):
    def __init__(self, north_yaw: float | None) -> None:
        super().__init__("imu_heading_check")
        self.north_yaw = north_yaw
        self.window: collections.deque = collections.deque()  # (t, yaw)
        self.first_yaw: float | None = None
        self.last: tuple[float, float] | None = None  # (yaw, tilt)
        self.count = 0
        self.max_spread = 0.0
        self.lock = threading.Lock()
        self.create_subscription(Imu, TOPIC, self.on_imu, 10)
        self.create_timer(PRINT_EVERY_S, self.report)

    def on_imu(self, msg: Imu) -> None:
        q = msg.orientation
        y, t = yaw_deg(q), tilt_deg(q)
        now = time.monotonic()
        with self.lock:
            if self.first_yaw is None:
                self.first_yaw = y
            self.last = (y, t)
            self.count += 1
            self.window.append((now, y))
            while self.window and self.window[0][0] < now - WINDOW_S:
                self.window.popleft()

    def compass(self, yaw: float) -> float:
        """0 = north, clockwise. Yaw is counter-clockwise, so compass = north_yaw - yaw."""
        return (((self.north_yaw or 0.0) - yaw) % 360.0)

    def set_north(self) -> None:
        with self.lock:
            if self.last is None:
                print("no IMU data yet; can't set north")
                return
            self.north_yaw = self.last[0]
        print(f"north set: yaw {self.north_yaw:+.1f} deg is now compass 0")

    def report(self) -> None:
        with self.lock:
            if self.last is None:
                print(f"waiting for {TOPIC} ... (is the robot stack running?)")
                return
            y, t = self.last
            spread = circular_spread([a for _, a in self.window])
            self.max_spread = max(self.max_spread, spread)
            moved = wrap(y - (self.first_yaw or y))
            mark = "" if self.north_yaw is not None else " (north not set)"
        print(f"yaw {y:+7.1f}  compass {self.compass(y):5.1f}{mark}  moved {moved:+7.1f}"
              f"  noise {spread:4.1f}  tilt {t:4.1f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--north-yaw", type=float, default=None,
                    help="the IMU yaw (deg) that faces magnetic north, from an earlier run")
    args = ap.parse_args()

    rclpy.init()
    node = HeadingWatcher(args.north_yaw)

    def read_enter() -> None:
        for _ in sys.stdin:
            node.set_north()

    threading.Thread(target=read_enter, daemon=True).start()
    print(f"listening to {TOPIC} (read-only). Press Enter facing north to set the compass; Ctrl+C to stop.")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        with node.lock:
            n, spread, north = node.count, node.max_spread, node.north_yaw
        print(f"\n{n} IMU messages; worst 2 s noise {spread:.1f} deg"
              + (f"; rerun with --north-yaw {north:.1f} to keep this north" if north is not None else ""))
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
