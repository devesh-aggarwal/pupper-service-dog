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

import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_tools as tt  # noqa: E402  a fake ROS, and lab/ loaded
from test_tools import Rig, _Msg, _Quat, _Vec, _real_sleep, check, tools  # noqa: E402

import collapse_watch  # noqa: E402
import deaf_mode  # noqa: E402
import nav_agent as agent  # noqa: E402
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

    def __init__(self, rig: Rig, x=0.0, y=0.0, heading=90.0, gps_offset=(0.0, 0.0), acc=4.0, obstacles=(),
                 strips=True) -> None:
        self.rig, self.x, self.y, self.heading = rig, x, y, heading
        self.obstacles = list(obstacles)  # (x, y, radius) circles the depth sense sees
        self.strips = strips  # False: leave whatever eyes() posted
        self.clearance = float("inf")  # the closest the robot's middle came to an obstacle's edge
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

    def ray(self, compass_deg: float, limit: float = 5.0) -> float:
        """How far the depth sense sees along a compass bearing before an obstacle."""
        h = math.radians(compass_deg)
        dx, dy = math.sin(h), math.cos(h)
        best = limit
        for ox, oy, r in self.obstacles:
            fx, fy = ox - self.x, oy - self.y
            t = fx * dx + fy * dy
            d2 = fx * fx + fy * fy - t * t
            if t > 0 and d2 <= r * r:
                best = min(best, max(0.0, t - math.sqrt(r * r - d2)))
        return best

    def sense(self, force: bool = False) -> None:
        """The IMU (every call), the depth strips (every call) and the GPS (once a second)."""
        for ox, oy, r in self.obstacles:
            self.clearance = min(self.clearance, math.hypot(self.x - ox, self.y - oy) - r)
        if self.strips:
            vision.update_freespace([{"name": n, "closest_m": min(self.ray(self.heading + b + k) for k in (-12, 0, 12))}
                                     for n, b in agent.SECTORS], "metric", source="test")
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
    nav.FETCH_ROUTE = fake_route if callable(fake_route) else (lambda k, lat, lon, dest: fake_route)
    os.environ["PUPPER_NAV_BRAIN"] = "rules"
    agent.make_brain = _make_brain
    nav.maps_key = lambda: key
    deaf_mode.clear_display()
    eyes()
    w = World(rig, **world)
    return rig, w


_make_brain = agent.make_brain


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



def wall(y: float, x0: float, x1: float) -> list[tuple[float, float, float]]:
    return [(x0 + k * 0.4, y, 0.3) for k in range(int((x1 - x0) / 0.4) + 1)]


def asked(before: int) -> list[str]:
    return [e["text"] for e in nav_events(before) if e["text"].startswith("asking:")]


async def agent_tests() -> None:
    print("Navigation: the agent, the local planner and the supervisor")
    check("choose_heading: straight at the goal when it is open", agent.choose_heading(10.0, {b: 2.0 for _, b in agent.SECTORS}) == 10.0)
    r = {b: 2.0 for _, b in agent.SECTORS}
    r[0.0] = r[-30.0] = 0.3
    check("... around the blocked middle, on the side with room for its body", agent.choose_heading(-5.0, r) == 60.0,
          str(agent.choose_heading(-5.0, r)))
    r2 = {b: 2.0 for _, b in agent.SECTORS}
    r2[0.0] = 0.3
    check("... and to the nearer side when both have room", agent.choose_heading(-5.0, r2) == -60.0 or
          agent.choose_heading(-5.0, r2) == -30.0, str(agent.choose_heading(-5.0, r2)))
    check("... None when nothing is open", agent.choose_heading(0.0, {b: 0.2 for _, b in agent.SECTORS}) is None)
    check("... and a goal behind turns in place first", agent.choose_heading(150.0, r) == 150.0)

    # 1. An open route, two steps: walked end to end with no stops in between.
    rig, w = fresh(route(("north", 30, "Head north on Lomita Mall"), ("west", 25, "Turn left onto the path")), heading=90.0)
    before = deaf_mode.EVENTS.last_id
    res = await rig.call("navigate", destination="Green Library")
    w.advance()
    check("navigate: says the route and starts the agent", res.ok and "55 m" in res.message and "navigate to Green Library queued"
          in res.message, res.message)
    check("... it walks both steps without stopping in between, to the destination", w.at(-25, 30) <= agent.ARRIVE_M + 1.0
          and not nav.ROUTE, f"at ({w.x:.1f}, {w.y:.1f}), route {bool(nav.ROUTE)}")
    evs = nav_events(before)
    check("... and says it arrived", evs and evs[-1]["text"] == "arrived at Green Library", str([e["text"] for e in evs]))
    check("... keeping near the line (within 4 m)", max(min(abs(x), abs(y - 30)) for x, y in w.path) < 4.0)
    check("speeds stay within the move limits",
          all(abs(m.linear.x) <= tt.LIMITS.vx_max and abs(m.angular.z) * 57.2958 <= tt.LIMITS.wz_max + 1e-6
              for _, m in rig.robot.twists()))
    check("collapse watch was held off while it walked", collapse_watch._quiet_until > 0)
    rig.close()

    # 2. A bin on the line: the local planner walks around it, no stop, no question.
    rig, w = fresh(route(("north", 30, "Head north")), heading=0.0, obstacles=[(0.0, 12.0, 0.6)])
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="the bookstore")
    w.advance()
    check("an obstacle on the line: walked around it (never closer than 0.2 m to it)", w.clearance > 0.2
          and w.at(0, 30) <= agent.ARRIVE_M + 1.0 and not asked(before), f"clearance {w.clearance:.2f} m, at ({w.x:.1f}, {w.y:.1f})")
    rig.close()

    # 3. A wall across the way: stuck, detours don't get past, reroute finds another way.
    calls = []

    def fetch(k, lat, lon, dest):
        calls.append((lat, lon))
        if len(calls) == 1:
            return route(("north", 30, "Head north"))
        x = (lon - LON0) * M_PER_DEG_LON
        y = (lat - LAT0) * M_PER_DEG_LAT
        return route(("west", 12 + x, "Head west"), ("north", 30 - y, "Turn right"), start=(x, y))

    rig, w = fresh(fetch, heading=0.0, obstacles=wall(10.0, -9.0, 9.0))
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="the bookstore")
    w.advance()
    check("a wall across the way: it rerouted from where it was stuck", len(calls) >= 2, f"{len(calls)} route requests")
    check("... and got there the other way, never touching the wall", w.at(-12, 30) <= agent.ARRIVE_M + 1.5
          and w.clearance > 0.1, f"at ({w.x:.1f}, {w.y:.1f}), clearance {w.clearance:.2f}")
    rig.close()

    # 4. A road: it stops and asks; only the person's go-ahead lets it on.
    rig, w = fresh(route(("north", 20, "Head north"), ("west", 20, "Turn left onto Serra St")), heading=0.0)
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="the stadium")
    w.advance()
    q = asked(before)
    check("a step onto a road: it walks to it, then asks the person", w.at(0, 20) <= agent.ARRIVE_M + 1.0 and q
          and "road" in q[-1] and not nav.ROUTE.get("running"), f"{q} at ({w.x:.1f}, {w.y:.1f})")
    st = await rig.call("navigation", action="status")
    check("... status says it is waiting for the person", "waiting for the person" in st.message, st.message)
    res = await rig.call("navigation", action="continue", reply="it's clear, go")
    w.advance()
    check("... and once they say go, it crosses and arrives", w.at(-20, 20) <= agent.ARRIVE_M + 1.0 and not nav.ROUTE,
          f"{res.message} at ({w.x:.1f}, {w.y:.1f})")
    rig.close()

    # 5. Stairs: never walked; one reroute; then the person carries it and says skip.
    rig, w = fresh(route(("north", 20, "Head north"), ("north", 10, "Take the stairs"), ("north", 15, "Continue")), heading=0.0)
    before = deaf_mode.EVENTS.last_id
    res = await rig.call("navigate", destination="Green Library")
    w.advance()
    check("navigate says up front which step takes stairs", "step 2 takes stairs" in res.message, res.message)
    q = asked(before)
    check("at the stairs: it doesn't climb them, and asks to be carried", q and "carry" in q[-1] and w.y < 20 + agent.ARRIVE_M,
          f"{q} at {w.y:.1f}")
    w.y += 10  # carried up
    w.sense(force=True)
    await rig.call("navigation", action="skip")
    w.advance()
    check("... skip goes on, and it walks the rest", w.at(0, 45) <= agent.ARRIVE_M + 1.0 and not nav.ROUTE,
          f"at ({w.x:.1f}, {w.y:.1f})")
    rig.close()

    # 6. Something named right ahead that never goes away: the supervisor never lets it walk into it.
    rig, w = fresh(route(("north", 30, "Head north")), heading=0.0)
    vision.update_detections([{"label": "chair", "score": 0.8, "box": [0.3, 0.4, 0.4, 0.6]}])
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="the bookstore")
    w.advance()
    check("a chair always right ahead: it never walks forward into it", all(m.linear.x == 0 or abs(m.angular.z) > 0
          for _, m in rig.robot.twists()) and w.y < 1.0, f"y {w.y:.2f}")
    check("... and in the end asks the person", bool(asked(before)), str([e["text"] for e in nav_events(before)]))
    rig.close()

    # 7. GPS lost on the way: it stops and asks.
    rig, w = fresh(route(("north", 60, "Head north")), heading=0.0)
    orig = w.sense

    def gps_dies(force=False):
        if w.y > 10:
            w.gps_on = False
        orig(force)

    w.sense = gps_dies
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="the bookstore")
    w.advance()
    q = asked(before)
    check("GPS lost: stops and asks, after at most a few metres by dead reckoning", q and "GPS" in q[-1]
          and w.y < 10 + agent.NAV_SPEED * (nav.GPS_LOST_S + 2), f"{q} at {w.y:.1f}")
    rig.close()

    # 8. The agent as Gemini: its tool calls run, and each result goes back as a functionResponse.
    script = [("get_status", {}), ("surroundings", {}), ("follow_route", {}), ("finish", {"arrived": True, "summary": "here"})]
    bodies = []

    def post(body):
        bodies.append(json.loads(json.dumps(body)))
        name, args = script[min(len(bodies) - 1, len(script) - 1)]
        return {"candidates": [{"content": {"role": "model", "parts": [{"functionCall": {"name": name, "args": args}}]}}]}

    rig, w = fresh(route(("north", 25, "Head north")), heading=0.0)
    agent.make_brain = lambda: agent.GeminiBrain("test-key", post=post)
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="the bookstore")
    w.advance()
    check("Gemini's calls run in order and it arrives", len(bodies) == 4 and w.at(0, 25) <= agent.ARRIVE_M + 1.0
          and not nav.ROUTE, f"{len(bodies)} requests, at ({w.x:.1f}, {w.y:.1f})")
    check("... it gets the tools and the plan", bodies and {t["name"] for t in bodies[0]["tools"][0]["functionDeclarations"]}
          >= {"follow_route", "detour", "reroute", "look", "ask_person", "finish"} and "Take the person to" in json.dumps(bodies[0]["contents"]))
    resp = [p["functionResponse"] for c in bodies[-1]["contents"] for p in c["parts"] if "functionResponse" in p]
    check("... and every result goes back as a functionResponse", [r["name"] for r in resp] == ["get_status", "surroundings", "follow_route"]
          and resp[-1]["response"]["outcome"] == "arrived", str([(r["name"], r["response"].get("outcome")) for r in resp]))
    rig.close()

    # 9. Gemini unreachable: the rules decide, and it still gets there.
    def down(body):
        raise OSError("no internet")

    rig, w = fresh(route(("north", 25, "Head north")), heading=0.0)
    agent.make_brain = lambda: agent.GeminiBrain("test-key", post=down)
    await rig.call("navigate", destination="the bookstore")
    w.advance()
    check("Gemini unreachable: the rules decide each turn and it still arrives", w.at(0, 25) <= agent.ARRIVE_M + 1.0
          and not nav.ROUTE, f"at ({w.x:.1f}, {w.y:.1f})")
    rig.close()

    # 10. stop and navigation stop.
    rig, w = fresh(route(("north", 40, "Head north")), heading=0.0)
    await tools.call(rig.ts, "navigate", {"destination": "the bookstore"})
    for _ in range(400):
        await _real_sleep(0)
    await rig.call("stop")
    w.advance()
    check("stop ends the walk at once, keeping the plan for continue", nav.ROUTE and not nav.ROUTE.get("running")
          and w.y < 40, f"at {w.y:.1f} m")
    res = await rig.call("navigation", action="stop")
    check("navigation stop ends the route", res.ok and not nav.ROUTE, res.message)
    rig.close()


async def main() -> int:
    await unit_tests()
    await tool_tests()
    await agent_tests()
    print(f"\n{tt.PASS} passed, {tt.FAIL} failed")
    return 1 if tt.FAIL else 0


if __name__ == "__main__":
    import asyncio

    sys.exit(asyncio.run(main()))
