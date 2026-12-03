#!/usr/bin/env python3
"""Log what the robot is doing, once a second, to find out why walking is bad. READ-ONLY: it only
listens to ROS topics and reads sensors; it never publishes anything and never moves the robot.
robot/diagnose.sh runs it beside robot/start.sh.

One line a second:
  cpu      total % and the busiest core %, load average, SoC temperature
  pol      walking policy inference latency, mean/max ms, and how many steps ran that second
  imu      IMU latency mean/max ms, IMU messages that second, gyro rms (deg/s)
  joints   joint_states messages that second, fastest joint (rad/s) and the biggest effort (which joint)
  cmd      the last commanded speed (vx m/s, wz deg/s)
Every 5 s: battery voltage and the Pi's throttle flags (undervoltage now / since boot shows here).
Every 10 s: the 5 busiest processes.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import time

import psutil
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float32

sys.path.append(os.path.expanduser("~/pupperv3-monorepo/robot/utils"))
try:  # the battery's voltage sensor (I2C ADC), as robot/utils/check_batt_voltage.py reads it
    import board
    import busio
    from check_batt_voltage import get_battery_voltage

    I2C = busio.I2C(board.SCL, board.SDA)
except Exception as e:  # noqa: BLE001 - logging goes on without it
    I2C = None
    print(f"(no battery reading: {e})", flush=True)

WALK = "/gemini_walk"  # the locomotion controller gemini_walk (robot/launch/gemini_pupper.launch.py)


class Diag(Node):
    def __init__(self) -> None:
        super().__init__("pupper_diag_logger")
        self.reset()
        self.cmd = (0.0, 0.0)
        self.create_subscription(Float32, f"{WALK}/policy_inference_latency_seconds", self.on_pol, 50)
        self.create_subscription(Float32, f"{WALK}/imu_latency_seconds", self.on_imu_lat, 50)
        if os.environ.get("DIAG_IMU") == "1":  # off by default: the IMU's 236 Hz cost this logger 15-20% CPU
            self.create_subscription(Imu, "/imu_sensor_broadcaster/imu", self.on_imu, qos_profile_sensor_data)
        self.create_subscription(JointState, "/joint_states", self.on_joints, qos_profile_sensor_data)
        self.create_subscription(Twist, "/cmd_vel", self.on_cmd, 10)
        self.n = 0
        psutil.cpu_percent(percpu=True)
        self.create_timer(1.0, self.report)
        print("time      cpu(tot/max core) load temp | pol ms mean/max (n) | imu ms mean/max (n) gyro | "
              "joints (n) maxvel maxeffort | cmd vx wz", flush=True)

    def reset(self) -> None:
        self.pol, self.imu_lat, self.gyro = [], [], []
        self.imu_n = self.js_n = 0
        self.max_vel = (0.0, "")
        self.max_eff = (0.0, "")

    def on_pol(self, m: Float32) -> None:
        self.pol.append(m.data * 1000.0)

    def on_imu_lat(self, m: Float32) -> None:
        self.imu_lat.append(m.data * 1000.0)

    def on_imu(self, m: Imu) -> None:
        self.imu_n += 1
        w = m.angular_velocity
        self.gyro.append(math.degrees(math.sqrt(w.x * w.x + w.y * w.y + w.z * w.z)))

    def on_joints(self, m: JointState) -> None:
        self.js_n += 1
        for i, name in enumerate(m.name):
            if i < len(m.velocity) and abs(m.velocity[i]) > abs(self.max_vel[0]):
                self.max_vel = (m.velocity[i], name)
            if i < len(m.effort) and abs(m.effort[i]) > abs(self.max_eff[0]):
                self.max_eff = (m.effort[i], name)

    def on_cmd(self, m: Twist) -> None:
        self.cmd = (m.linear.x, math.degrees(m.angular.z))

    @staticmethod
    def stats(v: list) -> str:
        return f"{sum(v) / len(v):5.1f}/{max(v):5.1f} ({len(v):3d})" if v else "   -  /  -   (  0)"

    def report(self) -> None:
        self.n += 1
        cores = psutil.cpu_percent(percpu=True)
        try:
            temp = psutil.sensors_temperatures().get("cpu_thermal", [None])[0].current
        except Exception:  # noqa: BLE001
            temp = float("nan")
        rms = math.sqrt(sum(g * g for g in self.gyro) / len(self.gyro)) if self.gyro else 0.0
        short = lambda n: n.replace("leg_", "").replace("front", "F").replace("back", "B")  # noqa: E731
        print(f"{time.strftime('%H:%M:%S')}  {sum(cores) / len(cores):3.0f}/{max(cores):3.0f}% "
              f"{os.getloadavg()[0]:4.1f} {temp:4.1f}C | {self.stats(self.pol)} | {self.stats(self.imu_lat)} "
              f"{rms:5.1f} | {self.js_n:3d} {self.max_vel[0]:+6.1f} {short(self.max_vel[1]):8s} "
              f"{self.max_eff[0]:+6.2f} {short(self.max_eff[1]):8s} | {self.cmd[0]:+.2f} {self.cmd[1]:+4.0f}", flush=True)
        self.reset()
        if self.n % 5 == 0:
            volts = "?"
            if I2C is not None:
                try:
                    volts = f"{get_battery_voltage(I2C):.2f}V"
                except Exception as e:  # noqa: BLE001
                    volts = f"? ({e})"
            try:
                thr = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2).stdout.strip()
            except Exception:  # noqa: BLE001
                thr = "?"
            print(f"          battery {volts}  {thr}  (0x0 = fine; bit 0 undervoltage now, bit 16 since boot)", flush=True)
        if self.n % 10 == 0:
            procs = sorted(psutil.process_iter(["pid", "name", "cpu_percent", "cmdline"]),
                           key=lambda p: p.info["cpu_percent"] or 0.0, reverse=True)[:5]
            top = ", ".join(f"{(p.info['cpu_percent'] or 0):.0f}% {' '.join(p.info['cmdline'] or [p.info['name']])[-40:]}"
                            for p in procs)
            print(f"          top: {top}", flush=True)


def main() -> None:
    rclpy.init()
    node = Diag()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, Exception):  # noqa: BLE001 - Ctrl+C or the stack going down
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
