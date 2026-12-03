#!/usr/bin/env python3
"""Desk tests for indoor routes (lab/indoor_nav.py): teach the way to a place once, then go there through a door.

    python3 lab/test.py indoor     # just these
    python3 lab/test.py            # everything

A simulated floor (Building): two rooms with a wall between them and a doorway in it, which a door can close, the
depth strips (metres, as the eyes service posts them) by ray casting against the walls, and the person, who opens
the door a while after Pupper asks. Pupper moves by the speeds it sends (as on test_tools.py's fake robot).
"""

from __future__ import annotations

import asyncio
import math
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_blind_mode as tb  # noqa: E402  the fake robot, lab/ loaded
import test_tools as tt  # noqa: E402
from test_tools import check  # noqa: E402

import deaf_mode as deaf  # noqa: E402
import indoor_nav as indoor  # noqa: E402
import nav_agent as agent  # noqa: E402
import vision  # noqa: E402

DOOR = ((5.0, 1.6), (5.0, 2.4))  # the doorway in the wall at x = 5 (0.8 m wide), and the door that closes it


class Building:
    """Room A (x 0-5, y 0-4) and room B (x 5-10, y 0-6), the doorway between them at x = 5, y 1.6-2.4."""

    EDGES = [-80.0, -45.0, -15.0, 15.0, 45.0, 80.0]  # the strips' bearings (+ right), as the eyes cut them
    BODY_R = 0.15

    def __init__(self, rig, x: float, y: float, heading: float, door_closed: bool = True, opens_after_s: float = 6.0,
                 says_open: bool = True) -> None:
        self.rig, self.x, self.y, self.heading = rig, x, y, heading  # heading: degrees counter-clockwise from +x
        self.walls = [((0, 0), (5, 0)), ((0, 4), (5, 4)), ((0, 0), (0, 4)), ((5, 0), (10, 0)), ((5, 6), (10, 6)),
                      ((10, 0), (10, 6)), ((5, 0), (5, 1.6)), ((5, 2.4), (5, 6))]
        self.door_closed = door_closed
        self.opens_after_s, self.says_open = opens_after_s, says_open
        self.asked_at = None
        self.asked = 0
        self.clearance = float("inf")
        self.path = [(x, y)]
        self._publish = rig.robot.publish
        rig.robot.publish = self.publish
        self.sense()

    def segments(self):
        return self.walls + ([DOOR] if self.door_closed else [])

    def ray(self, bearing: float) -> float:
        a = math.radians(self.heading - bearing)
        dx, dy = math.cos(a), math.sin(a)
        best = 9.0
        for (x1, y1), (x2, y2) in self.segments():
            ex, ey = x2 - x1, y2 - y1
            den = dx * ey - dy * ex
            if abs(den) < 1e-12:
                continue
            t = ((x1 - self.x) * ey - (y1 - self.y) * ex) / den
            u = ((x1 - self.x) * dy - (y1 - self.y) * dx) / den
            if t > 0 and 0 <= u <= 1:
                best = min(best, t)
        return best

    def wall_gap(self) -> float:
        best = float("inf")
        for (x1, y1), (x2, y2) in self.segments():
            ex, ey = x2 - x1, y2 - y1
            L2 = ex * ex + ey * ey
            t = max(0.0, min(1.0, ((self.x - x1) * ex + (self.y - y1) * ey) / L2))
            best = min(best, math.hypot(self.x - (x1 + t * ex), self.y - (y1 + t * ey)))
        return best - self.BODY_R

    def sense(self) -> None:
        strips = {}
        for name, b0, b1 in zip(vision.STRIPS, self.EDGES[:-1], self.EDGES[1:]):
            strips[name.replace("-", "_")] = round(min(2.0, min(self.ray(b0 + (b1 - b0) * k / 6) for k in range(7))), 2)
        tb.depth(**strips)
        vision.VISION.update(time=0.0, detections=[])
        # The person: opens the door a while after Pupper asks, and says so
        if indoor.DOOR["waiting"]:
            now = self.rig.clock.now
            if self.asked_at is None:
                self.asked_at = now
                self.asked += 1
            if self.door_closed and self.opens_after_s is not None and now - self.asked_at >= self.opens_after_s:
                self.door_closed = False
                if self.says_open:
                    indoor.door(self.rig.ts, "open")
        else:
            self.asked_at = None

    def publish(self, topic, msg):
        self._publish(topic, msg)
        if topic != "/llm_cmd_vel":
            return
        dt = 1.0 / tt.LLM_CMD_RATE
        vx, wz = msg.linear.x, math.degrees(msg.angular.z)
        self.heading += wz * dt
        self.x += vx * math.cos(math.radians(self.heading)) * dt
        self.y += vx * math.sin(math.radians(self.heading)) * dt
        self.path.append((self.x, self.y))
        self.clearance = min(self.clearance, self.wall_gap())
        self.sense()

    def close(self) -> None:
        self.rig.robot.publish = self._publish


async def teach_bathroom(rig, b: Building) -> object:
    """Walk Pupper from (1, 2) east to the door, through it, then left (north) to the bathroom at (7, 5), noting
    the door 1 m before it (where Pupper is when the person, a metre ahead, reaches it)."""
    res = await tb.call(rig, "teach_route", action="start", name="the bathroom")
    door_open = b.door_closed
    b.door_closed = False  # while teaching the person holds the door open
    await tb.call(rig, "move", direction="forward", duration=7.5)  # 3 m: to (4, 2)
    await tb.call(rig, "teach_route", action="door", note="the wooden door")
    await tb.call(rig, "move", direction="forward", duration=7.5)  # to (7, 2)
    await tb.call(rig, "turn", direction="left", angle=90)
    await tb.call(rig, "move", direction="forward", duration=7.5)  # to (7, 5)
    end = await tb.call(rig, "teach_route", action="end")
    b.door_closed = door_open
    return res, end


async def main_tests() -> None:
    print("Indoor routes: teach the way to the bathroom, then lead a person there through a closed door")
    tmp = Path(tempfile.mkdtemp()) / "routes.json"
    indoor.ROUTES_FILE = tmp
    indoor.ROUTES.clear()
    agent.BATTERY = lambda: 80.0
    tb.reset()
    rig = tb.make_rig()
    res = await tb.call(rig, "go_to_place", place="the bathroom")
    check("before teaching: it doesn't know the way, and says how to teach it", not res.ok and "teach_route" in res.message,
          res.message)
    b = Building(rig, 1.0, 2.0, 0.0)
    start, end = await teach_bathroom(rig, b)
    check("teach_route start: recording, and says to call follow", start.ok and "follow" in start.message, start.message)
    route = indoor.ROUTES.get("bathroom")
    check("teach_route end: saved, about 9 m, one door", end.ok and route is not None and 8.5 <= route["length_m"] <= 9.5
          and sum(m["kind"] == "door" for m in route["marks"]) == 1, end.message)
    check("... kept as its corners (a few points, not every step)", route and 3 <= len(route["points"]) <= 6,
          str(route and route["points"]))
    check("... and saved to the routes file", tmp.exists() and "bathroom" in tmp.read_text())
    res = await tb.call(rig, "teach_route", action="list")
    check("teach_route list: knows the bathroom", "bathroom" in res.message, res.message)
    b.close()

    # Back to the start, facing the same way; the door closed. Lead the person there.
    b = Building(rig, 1.0, 2.0, 0.0, door_closed=True, opens_after_s=6.0)
    rig.ts.odom.update(x=0.0, y=0.0, heading=0.0, at=None)
    indoor.ROUTES.clear()  # read back from the file, as after a restart
    before = deaf.EVENTS.last_id
    start_clock = rig.clock.now
    res = await tb.call(rig, "go_to_place", place="the bathroom")
    said = [e["text"] for e in deaf.EVENTS.since(before) if e["kind"] == "nav_say"]
    told = [e.get("for_gemini", "") for e in deaf.EVENTS.since(before) if e["kind"] == "route"]
    check("go_to_place: accepted, says the length and the door", res.ok and "1 door" in res.message, res.message)
    check("... at the closed door it asks out loud, in its own words", indoor.ASK_DOOR in said and b.asked == 1,
          str(said))
    check("... and tells Gemini to call door open when the person says so", any("door with action open" in t for t in told),
          str(told))
    check("... the person opened it and said so: it went through and on", "Thanks! Going through the door." in said
          and "We're through the door." in said, str(said))
    check("... it arrived at the bathroom (within 0.8 m of where it was taught)", math.hypot(b.x - 7.0, b.y - 5.0) < 0.8
          and "We're at the bathroom." in said, f"at ({b.x:.2f}, {b.y:.2f}); {said[-3:]}")
    check("... said the turn", "Turning left." in said, str(said))
    check("... never touched a wall or the door frame", b.clearance > 0.05, f"closest {b.clearance:.2f} m")
    walked_through = [p for p in b.path if 4.9 <= p[0] <= 5.1]
    check("... went through the doorway itself (between its frame), not through a wall",
          walked_through and all(1.6 + 0.1 < y < 2.4 - 0.1 for _, y in walked_through), str(walked_through[:3]))
    check("... and Gemini hears it arrived", any("arrived at the bathroom" in t for t in told), str(told[-1:]))
    b.close()

    # The door opened without a word: it sees the doorway open and goes on by itself
    rig.ts.odom.update(x=0.0, y=0.0, heading=0.0, at=None)
    b = Building(rig, 1.0, 2.0, 0.0, door_closed=True, opens_after_s=4.0, says_open=False)
    before = deaf.EVENTS.last_id
    await tb.call(rig, "go_to_place", place="bathroom")
    said = [e["text"] for e in deaf.EVENTS.since(before) if e["kind"] == "nav_say"]
    check("the door opened without a word: it sees the doorway open and goes through by itself",
          "Thanks! The door is open. Going through." in said and math.hypot(b.x - 7.0, b.y - 5.0) < 0.8,
          f"{said}; at ({b.x:.2f}, {b.y:.2f})")
    b.close()

    # The door already open: no asking
    rig.ts.odom.update(x=0.0, y=0.0, heading=0.0, at=None)
    b = Building(rig, 1.0, 2.0, 0.0, door_closed=False)
    before = deaf.EVENTS.last_id
    await tb.call(rig, "go_to_place", place="bathroom", lead=False)
    said = [e["text"] for e in deaf.EVENTS.since(before) if e["kind"] == "nav_say"]
    check("an open door: it doesn't ask, and goes straight through to the bathroom",
          indoor.ASK_DOOR not in said and b.asked == 0 and math.hypot(b.x - 7.0, b.y - 5.0) < 0.8,
          f"{said}; at ({b.x:.2f}, {b.y:.2f})")
    b.close()

    # "It's open" said while it is still closed: it checks itself, and asks again
    rig.ts.odom.update(x=0.0, y=0.0, heading=0.0, at=None)
    b = Building(rig, 1.0, 2.0, 0.0, door_closed=True, opens_after_s=None)
    real_wait = indoor.DOOR_WAIT_S
    indoor.DOOR_WAIT_S = 20.0
    fibbed = {"done": False}
    real_sense = b.sense

    def sense_and_fib():
        real_sense()
        if indoor.DOOR["waiting"] and not fibbed["done"] and rig.clock.now - (b.asked_at or rig.clock.now) > 3.0:
            fibbed["done"] = True
            r = indoor.door(rig.ts, "open")
            fibbed["reply"] = r

    b.sense = sense_and_fib
    before = deaf.EVENTS.last_id
    await tb.call(rig, "go_to_place", place="bathroom")
    indoor.DOOR_WAIT_S = real_wait
    said = [e["text"] for e in deaf.EVENTS.since(before) if e["kind"] == "nav_say"]
    told = [e.get("for_gemini", "") for e in deaf.EVENTS.since(before) if e["kind"] == "route"]
    check("'it's open' while it is still closed: it checks for itself and says it still sees it closed",
          any("still see the door closed" in t for t in said) and b.x < 5.0, f"{said}; x={b.x:.2f}")
    check("... never walks into the closed door", b.clearance > 0.05, f"closest {b.clearance:.2f} m")
    check("... and in the end stops and tells Gemini to ask the person", any("stopped at a door" in t for t in told),
          str(told[-1:]))
    res = indoor.door(rig.ts, "open")
    check("door open with no door waiting: refused", not res.ok and "not waiting" in res.message, res.message)
    b.close()

    # Drift: the odometry reads 8% short of the real walk (a slipping gait): it still gets through the door and there
    rig.ts.odom.update(x=0.0, y=0.0, heading=0.0, at=None)
    b = Building(rig, 1.0, 2.0, 0.0, door_closed=True, opens_after_s=5.0)
    real_odo = rig.ts._odometry
    rig.ts._odometry = lambda vx, vy, wz: real_odo(vx * 0.92, vy * 0.92, wz)
    await tb.call(rig, "go_to_place", place="bathroom")
    rig.ts._odometry = real_odo
    check("odometry 8% short: it still finds the door, goes through it, and arrives near the bathroom",
          b.asked == 1 and math.hypot(b.x - 7.0, b.y - 5.0) < 1.2 and b.clearance > 0.05,
          f"at ({b.x:.2f}, {b.y:.2f}); asked {b.asked}; closest {b.clearance:.2f} m")
    b.close()

    res = await tb.call(rig, "teach_route", action="end")
    check("teach_route end with nothing being taught: refused with how to start", not res.ok and "start" in res.message,
          res.message)
    res = await tb.call(rig, "door", action="status")
    check("door status when idle: not walking a route", res.ok and "not walking" in res.message, res.message)
    rig.close()


GROUPS = {"routes": main_tests}


def main(groups: list[str]) -> None:
    for name in groups or GROUPS:
        if name not in GROUPS:
            sys.exit(f"unknown indoor test group {name!r}; choose from {list(GROUPS)}")
        asyncio.run(GROUPS[name]())
        print()
    if tt.FAIL:
        print(f"{tt.FAIL} check(s) failed, {tt.PASS} passed.")
        raise SystemExit(1)
    print(f"All {tt.PASS} indoor route checks passed.")


if __name__ == "__main__":
    main(sys.argv[1:])
