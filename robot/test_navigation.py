#!/usr/bin/env python3
"""Desk tests for navigation (lab/navigation.py). No robot, no ROS, no GPS, no Google.

    python3 lab/test.py nav        # just these
    python3 lab/test.py            # everything

They run on test_tools.py's fake robot and fake clock. A small simulated world moves the robot by
the speeds it sends (as if the policy walked them exactly), and feeds back what the real sensors
would: the IMU's yaw (navigation's compass) and a GPS fix once a second. Routes come from a fake in
place of Google's Routes API.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_tools as tt  # noqa: E402  a fake ROS, and lab/ loaded
from test_tools import Rig, _Msg, _Quat, _Vec, _real_sleep, check, tools  # noqa: E402

import collapse_watch  # noqa: E402
import deaf_mode  # noqa: E402
import navigation as nav  # noqa: E402
import vision  # noqa: E402

LAT0, LON0 = 37.4275, -122.1697  # somewhere on campus
M_PER_DEG_LAT = math.radians(1) * nav.R_EARTH
M_PER_DEG_LON = M_PER_DEG_LAT * math.cos(math.radians(LAT0))


def latlon(x: float, y: float) -> tuple[float, float]:
    """Metres east, north of (LAT0, LON0) -> (lat, lon)."""
    return LAT0 + y / M_PER_DEG_LAT, LON0 + x / M_PER_DEG_LON


def route(*legs: tuple[str, float, str], start=(0.0, 0.0)) -> dict:
    """A fake Routes API answer: legs of (compass direction, metres, instruction), straight lines."""
    dirs = {"north": (0, 1), "east": (1, 0), "south": (0, -1), "west": (-1, 0)}
    x, y = start
    steps = []
    for d, m, words in legs:
        dx, dy = dirs[d]
        pts = [latlon(x + dx * m * k / 4, y + dy * m * k / 4) for k in range(5)]
        x, y = x + dx * m, y + dy * m
        steps.append({"instruction": words, "maneuver": "TURN_LEFT" if steps else "DEPART", "distance_m": m, "points": pts})
    return {"distance_m": sum(s["distance_m"] for s in steps), "duration_s": sum(s["distance_m"] for s in steps) / 1.3,
            "steps": steps}


class World:
    """Where the fake robot is and which way it faces, moved by every speed it sends."""

    def __init__(self, rig: Rig, x=0.0, y=0.0, heading=90.0, gps_offset=(0.0, 0.0), acc=4.0) -> None:
        self.rig, self.x, self.y, self.heading = rig, x, y, heading
        self.cmd = (0.0, 0.0)  # (vx m/s, wz deg/s) being walked
        self.last = rig.clock.now
        self.last_fix = -1e9
        self.gps_on, self.gps_offset, self.acc = True, gps_offset, acc
        self.path: list[tuple[float, float]] = []
        send = rig.ts.send_speed

        def send_speed(vx, vy, wz_deg):
            self.advance()
            self.cmd = (float(vx), float(wz_deg))
            send(vx, vy, wz_deg)

        rig.ts.send_speed = send_speed
        self.sense(force=True)

    def advance(self) -> None:
        dt = self.rig.clock.now - self.last
        self.last = self.rig.clock.now
        vx, wz = self.cmd
        if dt > 0:
            self.heading = (self.heading - wz * dt) % 360.0  # a left turn (+wz) lowers the compass heading
            h = math.radians(self.heading)
            self.x += vx * dt * math.sin(h)
            self.y += vx * dt * math.cos(h)
            self.path.append((self.x, self.y))
        self.sense()

    def sense(self, force: bool = False) -> None:
        """The IMU (every call) and the GPS (once a second)."""
        yaw = math.radians(nav.north_yaw() - self.heading)  # the IMU's yaw is counter-clockwise
        self.rig.robot.send("/imu_sensor_broadcaster/imu", _Msg(
            orientation=_Quat(z=math.sin(yaw / 2), w=math.cos(yaw / 2)), angular_velocity=_Vec()))
        now = self.rig.clock.now
        if self.gps_on and (force or now - self.last_fix >= 1.0):
            self.last_fix = now
            nav.update_gps(*latlon(self.x + self.gps_offset[0], self.y + self.gps_offset[1]), self.acc, "sim", now=now)

    def at(self, x: float, y: float) -> float:
        return math.hypot(self.x - x, self.y - y)


def eyes(center_m: float = 2.0) -> None:
    """The eyes service posts its depth sense: something center_m straight ahead (2 m: nothing close)."""
    vision.POSTERS.clear()
    vision.update_detections([])
    vision.update_freespace([{"name": n, "closest_m": center_m if n == "center" else 2.0} for n in vision.STRIPS],
                            "metric", source="test")


def fresh(fake_route: dict | None = None, *, key: str | None = "test-key", **world) -> tuple[Rig, World]:
    rig = Rig()
    nav.ROUTE.clear()
    nav.GPS.update(lat=None, lon=None, acc_m=None, time=0.0, source="")
    nav.FETCH_ROUTE = lambda k, lat, lon, dest: fake_route
    nav.maps_key = lambda: key
    deaf_mode.clear_display()
    eyes()
    w = World(rig, **world)
    return rig, w


async def walk_until_idle(rig: Rig, w: World) -> None:
    await rig.settle()
    w.advance()


def nav_events(before: int) -> list[dict]:
    return [e for e in deaf_mode.EVENTS.since(before) if e["kind"] == "nav"]


async def unit_tests() -> None:
    print("Navigation: the pieces")
    pts = nav.decode_polyline("_p~iF~ps|U_ulLnnqC_mqNvxq`@")
    check("decodes Google's polyline example", [tuple(round(v, 3) for v in p) for p in pts]
          == [(38.5, -120.2), (40.7, -120.95), (43.252, -126.453)], str(pts))
    gga = nav.parse_gga("$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*47")
    check("reads a GGA sentence (lat, lon, accuracy from HDOP)", gga is not None and abs(gga[0] - 48.1173) < 1e-4
          and abs(gga[1] - 11.516667) < 1e-4 and 2.0 <= gga[2] <= 3.0, str(gga))
    check("... and refuses a bad checksum or no fix",
          nav.parse_gga("$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*48") is None
          and nav.parse_gga("$GPGGA,123519,,,,,0,00,,,M,,M,,*66") is None)
    nav.GPS.update(lat=None, time=0.0)
    nav._last_stamp["utc"] = ""
    a = "$GPGGA,015341,3725.84969,N,12210.28458,W,1,8,0.9,22.3,M,-32.7,M,0,2*73"  # from GPS2IP on the iPhone
    first = nav.take_nmea(a)
    t_first = nav.GPS["time"]
    again = nav.take_nmea(a)
    check("a GPS2IP fix is stored, and its repeats (same NMEA time) don't count as new",
          first and not again and nav.GPS["time"] == t_first and abs(nav.GPS["lat"] - 37.430828) < 1e-5)
    line = nav.Line([(0, 0), (0, 10), (10, 10)])
    s, off = line.project(2, 5)
    check("projects onto a polyline (distance along, distance off)", abs(s - 5) < 1e-6 and abs(off - 2) < 1e-6, f"{s} {off}")
    check("finds the point a distance along it", line.point_at(15) == (5.0, 10.0), str(line.point_at(15)))

    rig, w = fresh(heading=0.0)
    check("the compass: facing north reads 0", abs((nav.heading_deg(rig.ts) or 0) - 0.0) < 0.5 or
          abs((nav.heading_deg(rig.ts) or 0) - 360.0) < 0.5, str(nav.heading_deg(rig.ts)))
    w.heading = 90.0
    w.sense()
    check("... facing east reads 90 (NORTH_YAW_DEG, clockwise)", abs(nav.heading_deg(rig.ts) - 90.0) < 0.5,
          str(nav.heading_deg(rig.ts)))
    rig.clock.now += 5
    check("... and an old IMU reading is no compass", nav.heading_deg(rig.ts) is None)
    rig.close()


async def tool_tests() -> None:
    print("Navigation: navigate and navigation")
    rig = Rig()
    decls = {d["name"]: d for d in tools.declarations(rig.ts)}
    rig.close()
    check("Gemini gets navigate and navigation", "navigate" in decls and "navigation" in decls
          and decls["navigation"]["parameters"]["properties"]["action"]["enum"] == ["continue", "skip", "status", "stop"])

    rig, w = fresh(route(("north", 30, "Head north on Lomita Mall")), key=None)
    res = await rig.call("navigate", destination="Green Library")
    check("no Maps key: says where the key goes", not res.ok and "maps_api_key" in res.message, res.message)
    rig.close()

    rig, w = fresh(route(("north", 30, "Head north")))
    w.gps_on = False
    nav.GPS.update(lat=None)
    res = await rig.call("navigate", destination="Green Library")
    check("no GPS fix: refuses and says so", not res.ok and "GPS" in res.message, res.message)
    rig.close()

    rig, w = fresh(route(("north", 30, "Head north")), acc=40.0)
    res = await rig.call("navigate", destination="Green Library")
    check("a rough fix (40 m): refuses with the accuracy it needs", not res.ok and "too rough" in res.message
          and "20 m" in res.message, res.message)
    rig.close()

    rig, w = fresh(route(("north", 2500, "Head north")))
    res = await rig.call("navigate", destination="Paris")
    check("a route over MAX_ROUTE_M is refused (probably the wrong place)", not res.ok and "2.5 km" in res.message,
          res.message)
    rig.close()

    rig, w = fresh(route(("north", 30, "Head north")))
    vision.POSTERS.clear()
    res = await rig.call("navigate", destination="Green Library")
    check("no eyes service: won't walk a route blind", not res.ok and "eyes" in res.message, res.message)
    rig.close()


async def walk_tests() -> None:
    print("Navigation: walking a route")
    # Facing east at the start; the route goes 30 m north, then turns left 25 m west.
    rig, w = fresh(route(("north", 30, "Head north on Lomita Mall"), ("west", 25, "Turn left onto Serra St")), heading=90.0)
    before = deaf_mode.EVENTS.last_id
    res = await rig.call("navigate", destination="Green Library")
    w.advance()
    check("navigate says the route and that it walks step 1", res.ok and "55 m" in res.message and "step 1 of 2" in res.message
          and "Head north" in res.message, res.message)
    first = next((m for _, m in rig.robot.twists() if m.linear.x or m.angular.z), None)
    check("facing east with the route north: it turns left in place first", first is not None and first.linear.x == 0
          and first.angular.z > 0, str(first and (first.linear.x, first.angular.z)))
    check("... walks step 1 and stops near its end (within ARRIVE_M + a little)", w.at(0, 30) <= nav.ARRIVE_M + 1.0,
          f"at ({w.x:.1f}, {w.y:.1f})")
    check("... keeping to the line on the way (never more than 3 m off)", max(abs(x) for x, y in w.path) < 3.0,
          f"{max(abs(x) for x, y in w.path):.1f} m")
    evs = nav_events(before)
    check("... then says the next instruction and waits for continue", evs and "Turn left onto Serra St" in
          evs[-1]["for_gemini"] and "continue" in evs[-1]["for_gemini"] and nav.ROUTE.get("index") == 1
          and not nav.ROUTE.get("walking"), str([e["text"] for e in evs]))
    check("... and tells Gemini a street crossing is the person's call", "can't see traffic" in evs[-1]["for_gemini"])
    check("speeds stay within the move limits",
          all(abs(m.linear.x) <= tt.LIMITS.vx_max and abs(m.angular.z) * 57.2958 <= tt.LIMITS.wz_max + 1e-6
              for _, m in rig.robot.twists()))
    check("collapse watch was held off while it walked", collapse_watch._quiet_until > 0)

    res = await rig.call("navigation", action="status")
    check("status: which step, how far, which way it faces", res.ok and "step 2 of 2" in res.message
          and "facing" in res.message, res.message)

    before = deaf_mode.EVENTS.last_id
    res = await rig.call("navigation", action="continue")
    w.advance()
    check("continue walks step 2", res.ok and "step 2 of 2" in res.message, res.message)
    check("... to the destination", w.at(-25, 30) <= nav.ARRIVE_M + 1.0, f"at ({w.x:.1f}, {w.y:.1f})")
    evs = nav_events(before)
    check("... and says it arrived; the route is over", evs and evs[-1]["text"] == "arrived at Green Library"
          and not nav.ROUTE, str([e["text"] for e in evs]))
    res = await rig.call("navigation", action="continue")
    check("continue with no route says there is none", not res.ok and "no route" in res.message, res.message)
    rig.close()


async def stop_tests() -> None:
    print("Navigation: when it stops")
    rig, w = fresh(route(("north", 40, "Head north")), heading=0.0)
    vision.update_detections([{"label": "chair", "score": 0.8, "box": [0.3, 0.4, 0.4, 0.6]}])  # right ahead, and it stays
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="the bookstore")
    w.advance()
    check("a chair in the way: it never walks into it", all(m.linear.x == 0 for _, m in rig.robot.twists()))
    evs = nav_events(before)
    check("... and gives up after OBSTACLE_WAIT_S, saying why", evs and evs[-1]["text"].startswith("stopped: blocked"),
          str([e["text"] for e in evs]))
    check("... keeping the route, so continue can try again", nav.ROUTE.get("index") == 0 and not nav.ROUTE.get("walking"))
    rig.close()

    if vision.USE_DEPTH:  # robot/start.sh turns depth obstacles off (PUPPER_DEPTH_OBSTACLES=off) by default
        rig, w = fresh(route(("north", 40, "Head north")), heading=0.0)
        eyes(center_m=0.3)  # something low the detector can't name
        await rig.call("navigate", destination="the bookstore")
        w.advance()
        check("with depth obstacles on, something unnamed in the way stops it too",
              all(m.linear.x == 0 for _, m in rig.robot.twists()))
        rig.close()

    rig, w = fresh(route(("north", 60, "Head north")), heading=0.0)
    orig = w.sense

    def gps_dies():
        if w.y > 10:
            w.gps_on = False
        orig()

    w.sense = gps_dies
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="the bookstore")
    w.advance()
    evs = nav_events(before)
    check("GPS lost on the way: stops and says so", evs and "lost GPS" in evs[-1]["text"], str([e["text"] for e in evs]))
    check("... after walking at most a few metres blind", w.y < 10 + nav.NAV_SPEED * (nav.GPS_LOST_S + 2), f"{w.y:.1f} m")
    rig.close()

    rig, w = fresh(route(("north", 60, "Head north")), heading=0.0)

    def jumps():
        if w.y > 8:
            w.gps_offset = (30.0, 0.0)  # the fix says 30 m east of the line
        orig2()

    orig2 = w.sense
    w.sense = jumps
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="the bookstore")
    w.advance()
    evs = nav_events(before)
    check("more than OFF_ROUTE_M off the line: stops and offers a new route", evs and "off the route" in evs[-1]["text"]
          and "navigate" in evs[-1]["for_gemini"], str([e["text"] for e in evs]))
    rig.close()

    rig, w = fresh(route(("north", 400, "Head north on Campus Drive")), heading=0.0)
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="the stadium")
    w.advance()
    evs = nav_events(before)
    check("a long step stops at each CHECKPOINT_M to check in", evs and evs[-1]["text"].startswith("checkpoint")
          and abs(w.y - nav.CHECKPOINT_M) < 3.0, f"{[e['text'] for e in evs]} at {w.y:.1f} m")
    await rig.call("navigation", action="continue")
    w.advance()
    check("... and continue goes on along the same step", nav.ROUTE.get("index") == 0 and w.y > nav.CHECKPOINT_M + 100,
          f"at {w.y:.1f} m")
    rig.close()

    rig, w = fresh(route(("north", 20, "Head north"), ("north", 15, "Turn right. Take the stairs"),
                         ("north", 20, "Turn left")), heading=0.0)
    res = await rig.call("navigate", destination="Green Library")
    w.advance()
    check("navigate warns up front which step takes stairs", "Step 2 takes stairs" in res.message, res.message)
    evs = nav_events(0)
    check("... and at the end of step 1, Gemini is told to ask the person to carry it and say skip",
          evs and "carry you" in evs[-1]["for_gemini"] and "skip" in evs[-1]["for_gemini"], evs and evs[-1]["for_gemini"])
    y = w.y
    res = await rig.call("navigation", action="continue")
    check("continue on a stairs step is refused: it never walks the stairs", not res.ok and "stairs" in res.message
          and w.y == y, res.message)
    w.y += 15  # carried up the stairs
    w.sense(force=True)
    res = await rig.call("navigation", action="skip")
    check("skip goes on to the next step", res.ok and nav.ROUTE.get("index") == 2 and "step 3 of 3" in res.message,
          res.message)
    res = await rig.call("navigation", action="continue")
    w.advance()
    check("... which it then walks to the end", not nav.ROUTE and w.at(0, 55) <= nav.ARRIVE_M + 1.0,
          f"{res.message} at ({w.x:.1f}, {w.y:.1f})")
    rig.close()

    rig, w = fresh(route(("north", 40, "Head north")), heading=0.0)
    res = await tools.call(rig.ts, "navigate", {"destination": "the bookstore"})
    for _ in range(400):
        await _real_sleep(0)
    await rig.call("stop")
    w.advance()
    y_at_stop = w.y
    check("stop ends the walk at once, keeping the route for continue", nav.ROUTE.get("index") == 0
          and not nav.ROUTE.get("walking") and y_at_stop < 40, f"at {y_at_stop:.1f} m, route {nav.ROUTE.get('walking')}")
    res = await rig.call("navigation", action="stop")
    check("navigation stop ends the route", res.ok and not nav.ROUTE, res.message)
    rig.close()


async def main() -> int:
    await unit_tests()
    await tool_tests()
    await walk_tests()
    await stop_tests()
    print(f"\n{tt.PASS} passed, {tt.FAIL} failed")
    return 1 if tt.FAIL else 0


if __name__ == "__main__":
    import asyncio

    sys.exit(asyncio.run(main()))
