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

import asyncio
import json
import math
import time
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
        turn = "TURN_LEFT" if "left" in words.lower() else "TURN_RIGHT" if "right" in words.lower() else "STRAIGHT"
        steps.append({"instruction": words, "maneuver": turn if steps else "DEPART", "distance_m": m, "points": pts})
    return {"distance_m": sum(s["distance_m"] for s in steps), "duration_s": sum(s["distance_m"] for s in steps) / 1.3,
            "steps": steps}


class World:
    """Where the fake robot is and which way it faces, moved by every speed it sends."""

    def __init__(self, rig: Rig, x=0.0, y=0.0, heading=90.0, gps_offset=(0.0, 0.0), acc=4.0, obstacles=(),
                 strips=True, sidewalk=None, compass_bias=0.0, imu_north=None, grass=None, depth_age=0.0,
                 depth_every=0.0, phone=False) -> None:
        self.rig, self.x, self.y, self.heading = rig, x, y, heading
        self.compass_bias = compass_bias  # degrees the IMU's compass reads off (+: it reads clockwise of the truth)
        self.imu_north = nav.north_yaw() if imu_north is None else imu_north  # the IMU's yaw facing true north, this boot
        self.obstacles = list(obstacles)  # (x, y, radius) circles the depth sense sees
        self.strips = strips  # False: leave whatever eyes() posted
        self.sidewalk = sidewalk  # (x, y) -> bool: where the segmenter sees sidewalk (None: no surface sense)
        self.grass = grass  # (x, y) -> bool: where it sees grass (None: no grass numbers)
        self.depth_age = depth_age  # how old each depth post's frame is, s (the Pi's CPU model: about 1-2 s)
        self.depth_every = depth_every  # a depth post only this often (sim seconds; 0: every tick)
        self.depth_at = -1e9  # (sim) when the last one was posted
        self.phone = phone  # an iPhone LiDAR on board too: fresh metric strips for the middle three, every tick
        self.sent: list[tuple[float, float]] = []  # (the depth summary's age when sent, vx) for every speed sent
        self.clearance = float("inf")  # the closest the robot's middle came to an obstacle's edge
        self.cmd = (0.0, 0.0)  # (vx m/s, wz deg/s) being walked
        self.last = rig.clock.now
        self.last_fix = -1e9
        self.gps_on, self.gps_offset, self.acc = True, gps_offset, acc
        self.path: list[tuple[float, float]] = []
        send = rig.ts.send_speed

        def send_speed(vx, vy, wz_deg):
            self.advance()
            self.sent.append((vision.freespace_age(), float(vx)))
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

    def ground(self, compass_deg: float) -> float:
        """The share of the ground 0.5-2 m ahead along a bearing that is sidewalk (the segmenter's strip)."""
        h = math.radians(compass_deg)
        pts = [(self.x + d * math.sin(h), self.y + d * math.cos(h)) for d in (0.5, 1.0, 1.5, 2.0)]
        return sum(bool(self.sidewalk(x, y)) for x, y in pts) / len(pts)

    def grassy(self, compass_deg: float, near: float, far: float) -> float:
        """The share of the ground near..far ahead along a bearing that is grass."""
        h = math.radians(compass_deg)
        ds = [near + (far - near) * k / 4 for k in range(5)]
        return sum(bool(self.grass(self.x + d * math.sin(h), self.y + d * math.cos(h))) for d in ds) / len(ds)

    def sense(self, force: bool = False) -> None:
        """The IMU (every call), the depth strips (every call) and the GPS (once a second)."""
        for ox, oy, r in self.obstacles:
            self.clearance = min(self.clearance, math.hypot(self.x - ox, self.y - oy) - r)
        now = self.rig.clock.now
        if self.strips and self.depth_every and now - self.depth_at < self.depth_every:
            # No new depth post yet: the last one ages by the simulated time (vision ages it by the real clock)
            vision.FREESPACE["time"] = time.time() - (now - self.depth_at) - self.depth_age
        elif self.strips:
            self.depth_at = now
            vision.update_freespace([{"name": n, "closest_m": min(self.ray(self.heading + b + k) for k in (-12, 0, 12)),
                                      **({"sidewalk_frac": self.ground(self.heading + b)} if self.sidewalk else {}),
                                      **({"grass_near_frac": self.grassy(self.heading + b, 0.3, 1.0),
                                          "grass_frac": self.grassy(self.heading + b, 1.0, 3.0)} if self.grass else {})}
                                     for n, b in agent.SECTORS], "metric", frame_age_s=self.depth_age, source="test")
        if self.phone:
            vision.update_phone([{"name": n, "closest_m": min(self.ray(self.heading + b + k) for k in (-12, 0, 12)),
                                  "drop_m": None} for n, b in agent.SECTORS if abs(b) <= 30.0], frame_age_s=0.05)
        yaw = math.radians(self.imu_north - (self.heading + self.compass_bias))  # the IMU's yaw is counter-clockwise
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
    agent.BATTERY = lambda: 80.0  # a charged battery (the real script would read the Pi's own)
    nav.NORTH.update(yaw=None, source="", at=None)  # not calibrated: north is NORTH_YAW_DEG
    agent.make_brain = _make_brain
    nav.maps_key = lambda: key
    deaf_mode.clear_display()
    eyes()
    agent.SIDEWALK_ONLY = SIDEWALK_RULE["on"] and world.get("sidewalk") is not None  # PUPPER_SIDEWALK_ONLY=on there
    w = World(rig, **world)
    return rig, w


SIDEWALK_RULE = {"on": True}  # the old sidewalk rule's tests turn it on (its default is now off)


_make_brain = agent.make_brain


async def walk_until_idle(rig: Rig, w: World) -> None:
    await rig.settle()
    w.advance()


def nav_events(before: int) -> list[dict]:
    return [e for e in deaf_mode.EVENTS.since(before) if e["kind"] == "nav"]


async def unit_tests() -> None:
    print("Navigation: the pieces")
    saved = os.environ.pop("PUPPER_GPS", None)
    try:
        check("GPS source: the iPhone's GPS2IP on its hotspot by default", nav.gps_source() == "tcp://172.20.10.1:11123")
        os.environ["PUPPER_GPS"] = "/dev/ttyACM1"
        check("... and $PUPPER_GPS when it is set", nav.gps_source() == "/dev/ttyACM1")
    finally:
        os.environ.pop("PUPPER_GPS", None)
        if saved is not None:
            os.environ["PUPPER_GPS"] = saved
    rig = Rig()
    src, fix = dict(nav.GPS_SOURCE), dict(nav.GPS)
    try:
        nav.GPS_SOURCE.update(source=nav.PHONE_GPS, state="retrying", error="ConnectionRefusedError: refused")
        nav.GPS.update(lat=None, lon=None, acc_m=None, time=0.0)
        st = nav.gps_status(rig.ts)
        check("GPS status: not connected, and says what to check", st["state"] == "not_connected" and "hotspot" in st["text"]
              and "GPS2IP" in st["text"], str(st))
        nav.GPS_SOURCE.update(state="reading", error="")
        st = nav.gps_status(rig.ts)
        check("... connected but no position yet", st["state"] == "no_fix" and "no position yet" in st["text"], str(st))
        nav.update_gps(37.43, -122.17, 2.7, "nmea", now=rig.ts.now())
        st = nav.gps_status(rig.ts)
        check("... connected with a fresh position", st["state"] == "fix" and "about 3 m" in st["text"], str(st))
        check("... and GET /gps carries it", nav.gps_state(rig.ts)["status"]["state"] == "fix")
        nav.GPS_SOURCE.update(source="", state="off (PUPPER_GPS=off)")
        check("... off", nav.gps_status(rig.ts)["state"] == "off")
    finally:
        nav.GPS_SOURCE.clear(); nav.GPS_SOURCE.update(src)
        nav.GPS.clear(); nav.GPS.update(fix)
        rig.close()
    try:
        import numpy as np
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vision"))
        import eyes
    except ImportError:
        print("  (numpy missing: the segmenter's strip summary is not checked)")
    else:
        lab = np.full((64, 64), 9, np.int16)  # terrain (grass) ...
        lab[:, :32] = eyes.SIDEWALK  # ... sidewalk on the left, road on the right
        lab[:, 40:] = eyes.ROAD
        surf = eyes.surface_strips(lab)
        check("segmenter strips: sidewalk on the left, road on the right", surf["left"]["sidewalk_frac"] == 1.0
              and surf["center-left"]["sidewalk_frac"] == 1.0 and surf["right"]["road_frac"] == 1.0
              and surf["center-right"]["sidewalk_frac"] == 0.0, str(surf))
        lab[:, 26:38] = 11  # a person standing in the middle hides the ground there
        check("... a strip hidden by a person has no surface (the depth sense handles the person)",
              "center" not in eyes.surface_strips(lab))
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
    nav.GPS.update(lat=None, time=0.0)
    nav._last_stamp.update(utc="", gga_at=-1e9)
    rmc = "$GPRMC,231016,A,3725.79571,N,12210.37933,W,0.00,66.7,011226,003.1,W*71"  # GPS2IP, RMC only
    check("reads an RMC sentence (status A): position, accuracy unknown", nav.parse_rmc(rmc) is not None
          and abs(nav.parse_rmc(rmc)[0] - 37.429929) < 1e-5 and abs(nav.parse_rmc(rmc)[1] + 122.172989) < 1e-5
          and nav.parse_rmc(rmc)[2] is None, str(nav.parse_rmc(rmc)))
    check("... and refuses one with status V (no fix) or a bad checksum",
          nav.parse_rmc("$GPRMC,231016,V,3725.79571,N,12210.37933,W,0.00,66.7,011226,003.1,W*67") is None
          and nav.parse_rmc(rmc[:-1] + "0") is None)
    stored = nav.take_nmea(rmc, now=100.0)
    check("with only RMC coming (GGA off in GPS2IP), its fix is stored", stored and abs(nav.GPS["lat"] - 37.429929) < 1e-5
          and nav.GPS["acc_m"] is None, str(nav.GPS))
    nav._last_stamp.update(utc="", gga_at=-1e9)
    nav.take_nmea(a, now=200.0)  # a GGA: position and accuracy
    t_gga = nav.GPS["time"]
    check("while GGA comes too, RMC lines are ignored (GGA has the accuracy)", not nav.take_nmea(rmc, now=201.0)
          and nav.GPS["time"] == t_gga and nav.GPS["acc_m"] is not None, str(nav.GPS))
    # A campus building name the Routes API can't route to as an address: looked up as a place near Pupper first.
    real_post = nav._post_google
    sent = []
    poly = "_p~iF~ps|U_ulLnnqC"  # (any two points)

    def fake_post(url, key, fields, body, api):
        sent.append((api, body))
        if api == "Places API":
            return {"places": [{"displayName": {"text": "Shriram Center for Bioengineering"},
                                "location": {"latitude": 37.4290, "longitude": -122.1720}, "formattedAddress": "443 Via Ortega"}]}
        if "address" in body["destination"]:
            return {}  # "no walking route" (what Google answered for 'Shriram Center' in the field)
        return {"routes": [{"distanceMeters": 300, "duration": "240s", "legs": [{"steps": [
            {"distanceMeters": 300, "polyline": {"encodedPolyline": poly}, "navigationInstruction": {"instructions": "Head north"}}]}]}]}

    nav._post_google = fake_post
    try:
        r = nav.google_route("k", 37.4298, -122.1730, "Shriram Center")
    finally:
        nav._post_google = real_post
    places = [b for a, b in sent if a == "Places API"]
    check("a name Google can't route to as an address: found as a place near Pupper, then routed to by position",
          r.get("place", {}).get("name") == "Shriram Center for Bioengineering" and places
          and places[0]["locationBias"]["circle"]["center"]["latitude"] == 37.4298
          and "location" in sent[-1][1]["destination"], str(sent))
    nav._post_google = lambda *a: (_ for _ in ()).throw(ValueError("Google's Places API said 403: not enabled"))
    try:
        nav.google_route("k", 37.4298, -122.1730, "Shriram Center")
        msg = ""
    except ValueError as e:
        msg = str(e)
    finally:
        nav._post_google = real_post
    check("... and if the lookup fails (Places API not enabled on the key), it says why", "Places API said 403" in msg, msg)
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
          and decls["navigation"]["parameters"]["properties"]["action"]["enum"] == ["continue", "skip", "status", "slower", "faster", "quieter", "more_detail", "grass_ok",
                                                                         "facing_north", "stop"])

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

    # 3. A wall across the way, too long to step around (60 m): stuck, detours don't get past, reroute finds another
    # way. (An 18 m wall it now walks around the end of, curving along it, with no reroute.)
    calls = []

    def fetch(k, lat, lon, dest):
        calls.append((lat, lon))
        if len(calls) == 1:
            return route(("north", 30, "Head north"))
        x = (lon - LON0) * M_PER_DEG_LON
        y = (lat - LAT0) * M_PER_DEG_LAT
        return route(("west", 35 + x, "Head west"), ("north", 30 - y, "Turn right"), start=(x, y))

    rig, w = fresh(fetch, heading=0.0, obstacles=wall(10.0, -30.0, 30.0))  # too long to sidestep around
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="the bookstore")
    w.advance()
    check("a wall across the way: it rerouted from where it was stuck", len(calls) >= 2, f"{len(calls)} route requests")
    check("... and got there the other way, never touching the wall", w.at(-35, 30) <= agent.ARRIVE_M + 1.5
          and w.clearance > 0.1, f"at ({w.x:.1f}, {w.y:.1f}), clearance {w.clearance:.2f}")
    rig.close()

    # 4. A road it can't check for traffic itself (no camera here): it stops and asks; only the person's go-ahead
    #    lets it on. (With a camera it checks and crosses by itself: crossing_tests.)
    rig, w = fresh(route(("north", 20, "Head north"), ("west", 20, "Turn left onto Serra St")), heading=0.0)
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="the stadium")
    w.advance()
    q = asked(before)
    check("a step onto a road: it walks to it, then asks the person", w.at(0, 20) <= agent.ARRIVE_M + 1.0 and q
          and "road" in q[-1] and not nav.ROUTE.get("running"), f"{q} at ({w.x:.1f}, {w.y:.1f})")
    st = await rig.call("navigation", action="status")
    check("... status says it is waiting for the person", "waiting for you" in st.message, st.message)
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

    # 11. The sidewalk rule. The route's line runs 2 m east of a 2 m-wide sidewalk (GPS is off by that much):
    # it walks on the sidewalk, never on the grass beside it.
    def walk_strip(x, y):
        return -3.0 <= x <= -1.0 or y < 1.0  # it starts on a little plaza that joins the sidewalk

    rig, w = fresh(route(("north", 30, "Head north on the path")), heading=0.0, sidewalk=walk_strip)
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="the bookstore")
    w.advance()
    off = [(x, y) for x, y in w.path if not walk_strip(x, y) and not (-3.3 <= x <= -0.7)]  # 0.3 m: the body; the camera sees from 0.5 m ahead
    check("sidewalk rule: the route's line is beside the sidewalk; it walks on the sidewalk, not the grass",
          not off and w.y > 30 - agent.ARRIVE_M - 1.0 and not asked(before),
          f"{len(off)} points off it (first {off[:1]}), at ({w.x:.1f}, {w.y:.1f}), asked {asked(before)}")
    rig.close()

    # 12. The sidewalk ends at a lawn: it stops at the edge, looks once, then asks the person.
    rig, w = fresh(route(("north", 30, "Head north")), heading=0.0, sidewalk=lambda x, y: y < 8.0)
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="the bookstore")
    w.advance()
    q = asked(before)
    stepped = [(x, y) for x, y in w.path if y >= 8.3]  # 0.3 m: the body; the camera sees from 0.5 m ahead
    check("the sidewalk ends: it never steps onto the lawn, and asks to be guided back onto sidewalk",
          not stepped and q and "sidewalk" in q[-1], f"{q}, furthest y {max(y for _, y in w.path):.1f}")
    rig.close()

    # 13. An approved road step with no sidewalk on it: the rule is lifted, it crosses.
    rig, w = fresh(route(("north", 20, "Head north"), ("west", 12, "Turn left onto Serra St")), heading=0.0,
                   sidewalk=lambda x, y: x > -1.0 and y < 21.0)
    await rig.call("navigate", destination="the stadium")
    w.advance()
    await rig.call("navigation", action="continue", reply="it's clear, go")
    w.advance()
    check("an approved road step: walked though there is no sidewalk on it", w.at(-12, 20) <= agent.ARRIVE_M + 1.0
          and not nav.ROUTE, f"at ({w.x:.1f}, {w.y:.1f}), route {bool(nav.ROUTE)}")
    rig.close()

    # 14. PUPPER_SIDEWALK_ONLY=off: it walks the lawn as before.
    SIDEWALK_RULE["on"] = False
    try:
        rig, w = fresh(route(("north", 20, "Head north")), heading=0.0, sidewalk=lambda x, y: y < 5.0)
        await rig.call("navigate", destination="the bookstore")
        w.advance()
        check("PUPPER_SIDEWALK_ONLY=off: no sidewalk rule", w.at(0, 20) <= agent.ARRIVE_M + 1.0 and not nav.ROUTE,
              f"at ({w.x:.1f}, {w.y:.1f})")
        rig.close()
    finally:
        SIDEWALK_RULE["on"] = True

    # 9b. The route is stopped while Gemini is still deciding: the run ends quietly, nothing runs on a cleared route.
    cleared_at = {}

    def slow_then_walk(body):
        cleared_at["n"] = len(rig.robot.twists())
        nav.ROUTE.clear()  # "cancel that navigation" arrives during the call
        return {"candidates": [{"content": {"role": "model", "parts": [{"functionCall": {"name": "get_status", "args": {}}}]}}]}

    rig, w = fresh(route(("north", 25, "Head north")), heading=0.0)
    agent.make_brain = lambda: agent.GeminiBrain("test-key", post=slow_then_walk)
    start = len(rig.records)
    await rig.call("navigate", destination="the bookstore")
    w.advance()
    crashed = [r for r in rig.outcomes(start) if "raised" in r or "failed" in r.lower()]
    after = rig.robot.twists()[cleared_at.get("n", 0):]
    check("stopped while the navigator was still deciding: it ends quietly, no crash, no walking after the stop",
          not crashed and "n" in cleared_at and all(m.linear.x == 0 for _, m in after) and not nav.ROUTE,
          str(rig.outcomes(start)[-3:]))
    rig.close()

    # 9c. The road check: crossings and turns onto roads ask; "toward ..." and paths, malls and axes don't.
    cases = [("Head south on North-South Axis toward Jane Stanford Way", False), ("Turn left toward Samuel Morris Way", False),
             ("Continue onto Samuel Morris Way", True), ("Turn right onto Panama Mall", False),
             ("Turn left onto Serra St", True), ("Turn left onto Via Ortega Dr / Destination will be on the right", True),
             ("Turn left onto the path", False), ("Cross the street", True), ("Head north on Lomita Mall", False),
             ("Turn left onto Wayland Path", False)]
    wrong = [(t, e) for t, e in cases if agent.needs_ok({"instruction": t}) != e]
    check("the road check asks at crossings and turns onto roads, not at every step that names a street", not wrong,
          str(wrong))

    # 9d. The battery: too low to start; a warning when the route is long for it; a stop when it runs low.
    rig, w = fresh(route(("north", 30, "Head north")), heading=0.0)
    agent.BATTERY = lambda: 25.0
    res = await rig.call("navigate", destination="the bookstore")
    check("battery at 25%: navigate refuses and asks to be charged", not res.ok and "25%" in res.message
          and "charge" in res.message and not rig.robot.twists(), res.message)
    rig.close()
    rig, w = fresh(route(("north", 1100, "Head north")), heading=0.0)
    agent.BATTERY = lambda: 40.0
    res = await rig.call("navigate", destination="Arrillaga")
    check("battery at 40% for 1.1 km (about 46 min of walking): it warns it probably won't last",
          "probably won't last" in res.message and "40%" in res.message, res.message)
    nav.ROUTE.clear()
    rig.close()
    rig, w = fresh(route(("north", 60, "Head north")), heading=0.0)
    agent.BATTERY = lambda: 80.0 if w.y < 10 else 15.0
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="the bookstore")
    w.advance()
    q = asked(before)
    check("the battery drops below 20% mid-walk: it stops within a few metres and asks the person",
          q and "battery" in q[-1] and w.y < 10 + agent.NAV_SPEED * agent.BATTERY_EVERY_S + 1, f"{q} at {w.y:.1f}")
    agent.BATTERY = lambda: 80.0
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


def said(before: int) -> list[str]:
    """What the body said out loud (nav_say events) since ``before``."""
    return [e["data"]["say"] for e in deaf_mode.EVENTS.since(before) if e["kind"] == "nav_say"]


async def narration_tests() -> None:
    print("Navigation: turn-by-turn narration")
    from nav_narration import steps_phrase, speakable, street_of
    check("distances in steps: 2 m now, 6 m a few steps, 30 m about 40 steps",
          (steps_phrase(2), steps_phrase(6), steps_phrase(30)) == ("now", "in a few steps", "in about 40 steps"),
          str((steps_phrase(2), steps_phrase(6), steps_phrase(30))))
    check("street names said in full ('Serra St' -> 'Serra Street')", street_of({"instruction": "Turn left onto Serra St"})
          == "Serra Street" and speakable("Head south on Lomita Dr") == "Head south on Lomita Drive")

    # North 60 m, then left 20 m to the path: every cue, in order, each once, at the right place.
    rig, w = fresh(route(("north", 60, "Head north on Lomita Mall"), ("west", 20, "Turn left onto the path")), heading=0.0)
    spoke_at: list[tuple[str, float, float]] = []
    orig = agent.nav_narration.Narrator.say

    def recording(self, text, priority="info"):
        ok = orig(self, text, priority)
        if ok:
            spoke_at.append((self.last_text, w.x, w.y))
        return ok

    agent.nav_narration.Narrator.say = recording
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="Green Library")
    w.advance()
    agent.nav_narration.Narrator.say = orig
    words = [t for t, _, _ in spoke_at]
    check("it starts by saying the first step and the first turn", words and words[0].startswith("Let's go. Head north on"
          " Lomita Mall.") and "turn left onto the path" in words[0], str(words[:1]))
    far = [(t, y) for t, _, y in spoke_at if t.startswith("In about 40 steps, turn left")]
    near = [(t, y) for t, _, y in spoke_at if t.startswith("In about 15 steps, turn left")]
    check("'in about 40 steps, turn left' once, about 30 m before the turn", len(far) == 1 and abs(far[0][1] - 30) <= 3,
          str(far))
    check("'in about 15 steps, turn left' once, about 11 m before it", len(near) == 1 and abs(near[0][1] - 49) <= 3,
          str(near))
    check("'turn left now' at the corner", any(t == "Turn left onto the path now." for t in words), str(words))
    check("then 'we've arrived'", words[-1] == "We've arrived at Green Library.", str(words[-2:]))
    evs = [e for e in deaf_mode.EVENTS.since(before) if e["kind"] == "nav_say"]
    check("narration never paints the screen or goes to Gemini (no display, no for_gemini)",
          evs and all(e["display"] is None and not e["for_gemini"] for e in evs))
    arrive = [e for e in deaf_mode.EVENTS.since(before) if e["kind"] == "nav" and e["text"].startswith("arrived")]
    check("... and Gemini, told of the arrival, is told not to repeat it", arrive and "don't repeat" in arrive[-1]["for_gemini"])
    rig.close()

    # Detailed (the default): a reminder of where it is on a long stretch; normal: none.
    for level, expect in (("detailed", True), ("normal", False)):
        rig, w = fresh(route(("north", 120, "Head north on Lomita Mall")), heading=0.0)
        agent.AGENT["level"] = level
        before = deaf_mode.EVENTS.last_id
        await rig.call("navigate", destination="the bookstore")
        w.advance()
        still = [t for t in said(before) if t.startswith("Still on Lomita Mall")]
        check(f"{level}: {'a reminder on a long stretch' if expect else 'no reminders'} ('Still on Lomita Mall, about ... steps to go')",
              bool(still) == expect and (not expect or "steps to go" in still[0]), str(still))
        rig.close()
    agent.AGENT["level"] = "detailed"

    # A bench close on the right: said once, not again while it stays (the cooldown); quiet says nothing.
    for level, expect in (("detailed", 1), ("quiet", 0)):
        rig, w = fresh(route(("north", 40, "Head north")), heading=0.0)
        agent.AGENT["level"] = level
        vision.update_detections([{"label": "bench", "score": 0.8, "box": [0.6, 0.5, 0.15, 0.25]}])
        before = deaf_mode.EVENTS.last_id
        await rig.call("navigate", destination="the bookstore")
        w.advance()
        benches = [t for t in said(before) if "bench" in t]
        check(f"a bench on the right: {'said once' if expect else 'not said when quiet'}", len(benches) == expect
              and (not expect or benches[0] == "A bench on your right."), str(benches))
        rig.close()
    agent.AGENT["level"] = "detailed"

    rig = Rig()
    n = agent.nav_narration.Narrator(rig.ts)
    bench = [{"label": "bench", "score": 0.8, "box": [0.6, 0.5, 0.15, 0.25]}]
    before = deaf_mode.EVENTS.last_id
    for t, dets in ((0, bench), (30, bench), (31, []), (40, bench)):
        rig.clock.now = 1000.0 + t
        vision.update_detections(dets)
        n.objects_cue(rig.ts.now())
    check("a bench that stays in view is said once; gone and back later, it is said again",
          [x for x in said(before)] == ["A bench on your right.", "A bench on your right."], str(said(before)))
    rig.close()

    # Slower takes effect mid-walk; faster stops at 1.0 m/s (the fastest for guiding).
    rig, w = fresh(route(("north", 40, "Head north")), heading=0.0)
    await tools.call(rig.ts, "navigate", {"destination": "the bookstore"})

    def walking(after: int = 0) -> list:
        return [m.linear.x for _, m in rig.robot.twists()[after:] if m.linear.x]

    async def until_walking(after: int = 0, n: int = 5) -> None:
        """Wait (real time, bounded) until n forward commands came: a fixed count of loop turns was too few on
        the Pi, where the walk starts later (the battery read and Gemini-free brain run in threads)."""
        for _ in range(200_000):
            if len(walking(after)) >= n:
                return
            await _real_sleep(0)

    await until_walking()
    res = await tools.call(rig.ts, "navigation", {"action": "slower"})
    mark = len(rig.robot.twists())
    await until_walking(mark, 20)
    later = walking(mark)
    check("'slower' works while walking, at once (0.5 -> 0.4 m/s)", res.ok and "0.4 m/s" in res.message and later
          and max(later) <= 0.4 + 1e-6, f"{res.message} / {later[:3]}")
    for _ in range(4):
        res = await tools.call(rig.ts, "navigation", {"action": "faster"})
    check("'faster' tops out at 1 m/s (a little under a person's walking pace)", "1 m/s" in res.message
          and "fastest" in res.message, res.message)
    await rig.settle()
    rig.close()
    agent.AGENT["speed"] = agent.NAV_SPEED

    # 'where are we?': one sentence with the street, the next turn in steps, and how far to go.
    rig, w = fresh(route(("north", 30, "Head north on Lomita Mall"), ("east", 20, "Turn right onto Panama Mall")), heading=0.0)
    nav.ROUTE.update(destination="Huang", steps=route(("north", 30, "Head north on Lomita Mall"),
                                                      ("east", 20, "Turn right onto Panama Mall"))["steps"],
                     waypoint=0, id=999, running=False, question="", origin=(LAT0, LON0), approved=[], reroutes=0,
                     pending_ok=None, distance_m=50)
    agent.AGENT["narrator"] = agent.nav_narration.Narrator(rig.ts, agent.needs_ok)
    res = await rig.call("navigation", action="status")
    check("'where are we?': the street, the way it faces, the next turn and steps to go", res.ok
          and "We're on Lomita Mall, heading north." in res.message and "In about 40 steps we turn right onto Panama Mall."
          in res.message and "About 70 steps to go." in res.message, res.message)
    res = await rig.call("navigation", action="quieter")
    check("'talk less' lowers the narration one level", res.ok and "normal" in res.message and agent.AGENT["level"] == "normal",
          res.message)
    await rig.call("navigation", action="more_detail")
    nav.ROUTE.clear()
    rig.close()

    # A road it can't check itself (no camera here): the body says so and asks the person to check for traffic
    # at the stop; Gemini is told not to ask again.
    rig, w = fresh(route(("north", 20, "Head north"), ("west", 20, "Turn left onto Serra St")), heading=0.0)
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="the stadium")
    w.advance()
    words = said(before)
    check("before a road it says it will stop there and check for traffic", any("I'll stop there and check for traffic" in t
          and "Serra Street" in t for t in words[:-1]), str(words))
    check("at the road: 'We're at Serra Street. Wait here while I check for traffic.'",
          "We're at Serra Street. Wait here while I check for traffic." in words[:-1], str(words))
    check("... and when it can't tell: 'I can't make sure the road is clear. Check for traffic, and tell me...'",
          words and words[-1].startswith("I can't make sure the road is clear. Check for traffic, and tell me when"),
          str(words[-1:]))
    check("nobody answers the road question: it is asked once more after 20 s (and only once)",
          sum(t.startswith("I can't make sure the road is clear.") for t in words) == 2, str(words))
    asks = [e for e in deaf_mode.EVENTS.since(before) if e["text"].startswith("asking:")]
    check("... and Gemini is told not to repeat the question", asks and "Don't repeat" in asks[-1]["for_gemini"])
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigation", action="continue", reply="it's safe")
    w.advance()
    check("once they say it's safe: 'Turn left onto Serra Street now.'", said(before)[:1] == ["Turn left onto Serra Street now."],
          str(said(before)[:2]))
    rig.close()

    # A wall: it says it is going around, then that it is finding another way.
    calls = []

    def fetch(k, lat, lon, dest):
        calls.append(1)
        if len(calls) == 1:
            return route(("north", 30, "Head north"))
        x = (lon - LON0) * M_PER_DEG_LON
        y = (lat - LAT0) * M_PER_DEG_LAT
        return route(("west", 35 + x, "Head west"), ("north", 30 - y, "Turn right"), start=(x, y))

    rig, w = fresh(fetch, heading=0.0, obstacles=wall(10.0, -30.0, 30.0))  # too long to sidestep around
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="the bookstore")
    w.advance()
    words = said(before)
    check("a detour is said ('Something's in the way. Going around it on the ...')",
          any(t.startswith("Something's in the way. Going around it on the") for t in words), str(words))
    check("... and a reroute ('This way is blocked. Finding another way.')", "This way is blocked. Finding another way." in words)
    rig.close()


async def human_nav_tests() -> None:
    print("Navigation: walking like a person (step intentions, follow_path)")
    import nav_intent
    r = route(("north", 60, "Head south on North-South Axis toward Jane Stanford Way"),
              ("west", 25, "Turn left onto Jane Stanford Way"), ("west", 10, "Continue"))
    its = nav_intent.intents(r["steps"])
    check("step intentions: direction, length, street, and what to do at the end",
          abs(its[0].bearing) < 1 or abs(its[0].bearing - 360) < 1, str(its[0].summary()))
    check("... the turn at the end of step 1 is a left onto Jane Stanford Way",
          its[0].turn == "left" and its[0].turn_words == "turn left onto Jane Stanford Way"
          and its[0].on_street == "North-South Axis", str(its[0].summary()))
    check("... the last step ends in arriving; a 60 m step looks for its turn 15 m out (a quarter, at least 15)",
          its[-1].turn == "end" and its[0].decision_zone_m == 15.0 and nav_intent.decision_zone(200) == 30.0,
          f"{its[-1].turn} {its[0].decision_zone_m}")
    line = nav.Line([(0, 0), (0, 10)])
    a, off, b = nav_intent.signed_offset(line, 2.0, 5.0)
    a2, off2, _ = nav_intent.signed_offset(line, -3.0, 5.0)
    check("signed offset from a line: + to its right, - to its left", abs(a - 5) < 1e-6 and abs(off - 2) < 1e-6
          and abs(off2 + 3) < 1e-6 and abs(b) < 1e-6, f"{a} {off} {off2} {b}")

    def on_band(center):
        return lambda x, y: abs(x - center(y)) <= 1.0 or y < 1.0  # a 2 m sidewalk (and a little plaza to start on)

    def stayed(w, center, margin=1.3):
        return [(round(x, 1), round(y, 1)) for x, y in w.path if y >= 1.0 and abs(x - center(y)) > margin]

    # 1. The sidewalk curves (up to 4 m east of Google's straight line): it follows the sidewalk, not the line.
    bulge = lambda y: 4.0 * math.sin(math.pi * min(max(y, 0.0), 40.0) / 40.0)
    rig, w = fresh(route(("north", 40, "Head north on the path")), heading=0.0, sidewalk=on_band(bulge))
    await rig.call("navigate", destination="the library")
    w.advance()
    off = stayed(w, bulge)
    check("a curving sidewalk (4 m off Google's straight line): it follows the sidewalk all the way",
          not off and w.y > 40 - agent.ARRIVE_M - 1.0 and not nav.ROUTE, f"{len(off)} off it, first {off[:1]}, at ({w.x:.1f}, {w.y:.1f})")
    check("... and it never steered back toward the line onto the grass", max(x for x, y in w.path) >= 2.7,
          f"furthest east {max(x for x, y in w.path):.1f} m")
    rig.close()

    # 2. GPS 6 m east of the truth: it keeps to the sidewalk it sees, not to where GPS says the line is.
    straight = lambda y: 0.0
    rig, w = fresh(route(("north", 40, "Head north on the path")), heading=0.0, sidewalk=on_band(straight),
                   gps_offset=(6.0, 0.0))
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="the library")
    w.advance()
    off = stayed(w, straight)
    check("GPS 6 m off: it stays on the sidewalk and gets there (GPS within its own error isn't steered on)",
          not off and w.y > 40 - agent.ARRIVE_M - 1.5 and not asked(before), f"{len(off)} off, at ({w.x:.1f}, {w.y:.1f}),"
          f" asked {asked(before)}")
    rig.close()

    # 3. The compass reads 10 deg off: the sidewalk keeps it on course anyway.
    rig, w = fresh(route(("north", 40, "Head north on the path")), heading=0.0, sidewalk=on_band(straight),
                   compass_bias=10.0)
    await rig.call("navigate", destination="the library")
    w.advance()
    off = stayed(w, straight)
    check("the compass 10 deg off: it stays on the sidewalk and gets there", not off and w.y > 40 - agent.ARRIVE_M - 1.5,
          f"{len(off)} off, at ({w.x:.1f}, {w.y:.1f})")
    rig.close()

    # 4. Before a turn, follow_path hands over at the decision zone (here 15 m out), and the turn is made.
    rig, w = fresh(route(("north", 50, "Head north on Lomita Mall"), ("west", 20, "Turn left onto the path")), heading=0.0)
    calls = []
    orig = agent.drive

    async def spying(*a, **k):
        out = await orig(*a, **k)
        calls.append((out.get("outcome"), round(w.y, 1), out.get("metres_to_turn")))
        return out

    agent.drive = spying
    await rig.call("navigate", destination="the cafe")
    w.advance()
    agent.drive = orig
    turn = next((c for c in calls if c[0] == "approaching_turn"), None)
    check("follow_path stops at the decision zone before a turn (about 15 m out)", turn is not None
          and 50 - 15 - 3 <= turn[1] <= 50 - 15 + 3 and turn[2] is not None and 12 <= turn[2] <= 16, str(calls[:4]))
    check("... and the turn is made: it arrives at the end of the second step", w.at(-20, 50) <= agent.ARRIVE_M + 1.0
          and not nav.ROUTE, f"at ({w.x:.1f}, {w.y:.1f}); {calls}")
    rig.close()


async def compass_tests() -> None:
    print("Navigation: the compass, calibrated facing north at start-up")
    # This boot the IMU's yaw facing true north is +148.6 deg (measured on the robot), not the saved -44.
    rig, w = fresh(route(("north", 20, "Head north")), heading=0.0, imu_north=148.6)
    before = nav.heading_deg(rig.ts)
    check("not calibrated: facing north, the compass reads about 167 (south): what sent it the wrong way",
          before is not None and abs(nav.wrap(before - 167.4)) < 1.0, f"{before}")
    msg = await nav.calibrate_north_at_start(rig.ts)
    w.sense()  # (the simulated IMU reports when asked; the real one ~200 times a second)
    after = nav.heading_deg(rig.ts)
    check("calibrated at start-up (facing north): it reads 0 now", "calibrated at start-up" in msg
          and abs(nav.wrap(after)) < 0.5 and nav.north_source() == "facing north at start-up", f"{msg} / {after}")
    w.heading = 90.0
    w.sense()
    check("... and turned to face east, it reads 90", abs(nav.wrap(nav.heading_deg(rig.ts) - 90.0)) < 0.5,
          str(nav.heading_deg(rig.ts)))
    await rig.call("navigate", destination="the library")
    w.advance()
    check("... so a route north walks north (to the end of it), not south", w.y > 20 - agent.ARRIVE_M - 1.0
          and abs(w.x) < 3.0, f"at ({w.x:.1f}, {w.y:.1f})")
    rig.close()

    rig, w = fresh(route(("north", 20, "Head north")), heading=200.0, imu_north=30.0)
    res = await rig.call("navigation", action="facing_north")
    w.sense()
    check("'facing_north' with no route: the compass is set from where it faces now",
          res.ok and abs(nav.wrap(nav.heading_deg(rig.ts))) < 0.5, f"{res.message} {nav.heading_deg(rig.ts)}")
    rig.close()

    rig, w = fresh(route(("north", 20, "Head north")), heading=0.0, imu_north=148.6)
    os.environ["PUPPER_NORTH_AT_START"] = "off"
    msg = await nav.calibrate_north_at_start(rig.ts)
    del os.environ["PUPPER_NORTH_AT_START"]
    check("PUPPER_NORTH_AT_START=off: no calibration (the saved north is kept)", "off" in msg and nav.NORTH["yaw"] is None,
          msg)
    rig.close()


async def no_pause_tests() -> None:
    print("Navigation: no stop-and-go (the battery read, waiting on the navigator)")
    import threading
    import time as _time

    # 1. The battery read takes a while (a script on the Pi): the walk keeps going meanwhile.
    rig, w = fresh(route(("north", 30, "Head north")), heading=0.0)
    reading = threading.Event()
    sent_while = []
    send = rig.ts.send_speed

    def spy(vx, vy, wz):
        send(vx, vy, wz)
        if reading.is_set() and vx > 0:
            sent_while.append(vx)

    rig.ts.send_speed = spy

    def slow_battery():
        reading.set()
        _time.sleep(0.3)
        reading.clear()
        return 80.0

    agent.BATTERY = slow_battery
    await rig.call("navigate", destination="the bookstore")
    w.advance()
    agent.BATTERY = lambda: 80.0
    check("a slow battery read (0.3 s): walking commands keep coming while it is read (no halt every 10 s)",
          len(sent_while) > 3 and w.y > 30 - agent.ARRIVE_M - 1.0, f"{len(sent_while)} commands during reads, at {w.y:.1f}")
    rig.close()

    # 2. No standing still for a decision when none is needed: at the start, and after a segment that just timed out.
    posts = []
    twists_at_first_post = {}

    def post(body):
        posts.append(1)
        twists_at_first_post.setdefault("n", len([m for _, m in rig.robot.twists() if m.linear.x > 0]))
        return {"candidates": [{"content": {"role": "model", "parts": [
            {"functionCall": {"name": "finish", "args": {"arrived": True, "summary": "here"}}}]}}]}

    rig, w = fresh(route(("north", 30, "Head north")), heading=0.0)
    agent.make_brain = lambda: agent.GeminiBrain("test-key", post=post)
    old_segment = agent.SEGMENT_S
    agent.SEGMENT_S = 20.0  # shorter than the walk: one segment times out on the way
    await rig.call("navigate", destination="the bookstore")
    w.advance()
    agent.SEGMENT_S = old_segment
    check("it walks straight away (no Gemini call first), through a segment timeout (no call), and asks Gemini only"
          " at the end", len(posts) == 1 and twists_at_first_post.get("n", 0) > 100 and w.y > 30 - agent.ARRIVE_M - 1.0,
          f"{len(posts)} Gemini calls, {twists_at_first_post.get('n')} steps walked before the first, at {w.y:.1f}")
    rig.close()

    # 3. After the person says more than a plain go-ahead, the navigator reads it before walking.
    rig, w = fresh(route(("north", 20, "Head north"), ("west", 20, "Turn left onto Serra St")), heading=0.0)
    await rig.call("navigate", destination="the stadium")
    w.advance()
    decided = []
    orig = agent.RuleBrain.decide

    async def spying(self, last):
        decided.append(len([m for _, m in rig.robot.twists() if m.linear.x > 0]))
        return await orig(self, last)

    agent.RuleBrain.decide = spying
    before = len([m for _, m in rig.robot.twists() if m.linear.x > 0])
    await rig.call("navigation", action="continue", reply="the crossing is closed, find another way")
    agent.RuleBrain.decide = orig
    check("a reply with more in it than 'go': the navigator decides before any step", decided and decided[0] == before,
          f"steps before the first decision: {decided[:1]} (had {before})")
    rig.close()


def town(length: float, junctions: list[dict], *, turn_y: float | None = None) -> list[tuple[float, float, float]]:
    """Walls lining a north-going sidewalk (x in -1..1) with gaps where side paths go off; each side path has
    its own walls (a corridor 3 m wide), so the depth sense sees a real opening. A junction: {"y", "side": -1 left
    / +1 right}. turn_y: where the route turns (left): its corridor runs on west past the end."""
    walls = []
    gaps = {-1: [j["y"] for j in junctions if j["side"] < 0], 1: [j["y"] for j in junctions if j["side"] > 0]}
    for side, x in ((-1, -2.2), (1, 2.2)):
        y = -3.0
        while y <= length + 25:
            if not any(abs(y - g) <= 1.5 for g in gaps[side]):
                walls.append((x, y, 0.3))
            y += 0.4
    for j in junctions:
        for wy in (j["y"] - 1.6, j["y"] + 1.6):
            x = 2.2 * j["side"]
            while abs(x) <= 40:
                walls.append((x, wy, 0.3))
                x += 0.4 * j["side"]
    return walls


def fake_vision(w, junctions: list[dict], unavailable: bool = False, starts: bool = False, asks: list | None = None):
    """inspect_junction's camera question, answered from the world: the side paths within a few metres. starts:
    also say where each starts (beside, within_5m, further), as the real question now asks. asks: record, for
    each question, whether the robot was walking when it was asked."""
    async def ask(robot, expected, onto):
        if asks is not None:
            asks.append(w.cmd[0] > 0)
        if unavailable:
            return None
        paths = [{"direction": "ahead", "kind": "sidewalk", "confidence": 0.9}]
        crossing = False
        for j in junctions:
            d = j["y"] - w.y  # how far ahead the side path is
            if (abs(d) <= 3.5 or (starts and -1.5 <= d <= 8.0)) and not j.get("hidden"):
                p = {"direction": "left" if j["side"] < 0 else "right", "kind": j.get("kind", "path"),
                     "confidence": j.get("conf", 0.85)}
                if starts:
                    p["starts"] = "beside" if abs(d) <= 1.0 else "within_5m" if d <= 5.0 else "further"
                paths.append(p)
                crossing = crossing or bool(j.get("crossing"))
        return {"at_intersection": len(paths) > 1, "paths": paths, "crossing_ahead": crossing, "street_signs": []}
    return ask


async def junction_tests() -> None:
    print("Navigation: finding the turn by what it sees (junctions)")
    orig_ask = agent.ASK_JUNCTION
    relocated = []
    orig_relocate = agent.Pose.relocate

    def spy_relocate(self, x, y, weight=agent.RELOCATE_WEIGHT):
        moved = orig_relocate(self, x, y, weight)
        relocated.append(moved)
        return moved

    agent.Pose.relocate = spy_relocate

    def turned_into(w, y0, before):
        """Did it go west into the side corridor at y0 (and not into another)?"""
        west = [(x, y) for x, y in w.path[before:] if x < -3.0]
        return bool(west) and all(abs(y - y0) <= 1.5 for x, y in west)

    # 1. A T-junction on the left; GPS 5 m behind and 4 m east of the truth: it turns at the real opening.
    js = [{"y": 30.0, "side": -1}]
    rig, w = fresh(route(("north", 30, "Head north on Lomita Mall"), ("west", 20, "Turn left onto the path")), heading=0.0,
                   obstacles=town(30, js), gps_offset=(4.0, -5.0))
    agent.ASK_JUNCTION = fake_vision(w, js)
    relocated.clear()
    await rig.call("navigate", destination="the cafe")
    w.advance()
    check("a left turn with GPS 5 m behind and 4 m off: it turns at the real opening, into the side path",
          turned_into(w, 30.0, 0) and w.clearance > 0.0, f"at ({w.x:.1f}, {w.y:.1f}), clearance {w.clearance:.2f}")
    check("... gets to the end of the side path", w.x < -14.0 and not nav.ROUTE, f"at ({w.x:.1f}, {w.y:.1f}), route {bool(nav.ROUTE)}")
    check("... and the corner reset its position (by over 2 m)", relocated and max(relocated) > 2.0, str(relocated))
    rig.close()

    # 2. A driveway 10 m before the real turn: the camera says it is a driveway; it walks on and turns at the path.
    js = [{"y": 20.0, "side": -1, "kind": "driveway"}, {"y": 30.0, "side": -1}]
    rig, w = fresh(route(("north", 30, "Head north"), ("west", 20, "Turn left onto the path")), heading=0.0,
                   obstacles=town(30, js))
    agent.ASK_JUNCTION = fake_vision(w, js)
    await rig.call("navigate", destination="the cafe")
    w.advance()
    into_driveway = [(x, y) for x, y in w.path if x < -3.0 and abs(y - 20.0) <= 1.5]
    check("a driveway first: it doesn't turn into it, and turns at the real path", not into_driveway
          and turned_into(w, 30.0, 0) and w.x < -14.0, f"{len(into_driveway)} points in the driveway, at ({w.x:.1f}, {w.y:.1f})")
    rig.close()

    # 3. Two side paths 12 m apart; the route turns at the second: GPS tells them apart.
    js = [{"y": 18.0, "side": -1}, {"y": 30.0, "side": -1}]
    rig, w = fresh(route(("north", 30, "Head north"), ("west", 20, "Turn left onto the path")), heading=0.0,
                   obstacles=town(30, js))
    agent.ASK_JUNCTION = fake_vision(w, js)
    await rig.call("navigate", destination="the cafe")
    w.advance()
    check("two side paths 12 m apart: it passes the first and turns at the second", turned_into(w, 30.0, 0)
          and not [(x, y) for x, y in w.path if x < -3.0 and abs(y - 18.0) <= 1.5], f"at ({w.x:.1f}, {w.y:.1f})")
    rig.close()

    # 4. The turn isn't there (the path is walled off): it never walks into the wall, and asks.
    js = []
    rig, w = fresh(route(("north", 30, "Head north"), ("west", 20, "Turn left onto the path")), heading=0.0,
                   obstacles=town(30, js))
    agent.ASK_JUNCTION = fake_vision(w, js)
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="the cafe")
    w.advance()
    check("no path where the turn should be: it never goes into the wall, and asks the person",
          min(x for x, y in w.path) > -2.0 and asked(before), f"min x {min(x for x, y in w.path):.1f}, asked {asked(before)}")
    rig.close()

    # 5. The camera can't be asked (a timeout): depth and GPS together still find the turn.
    js = [{"y": 30.0, "side": -1}]
    rig, w = fresh(route(("north", 30, "Head north"), ("west", 20, "Turn left onto the path")), heading=0.0,
                   obstacles=town(30, js))
    agent.ASK_JUNCTION = fake_vision(w, js, unavailable=True)
    await rig.call("navigate", destination="the cafe")
    w.advance()
    check("the camera unavailable: depth (the opening) and GPS still make the turn", turned_into(w, 30.0, 0) and w.x < -14.0,
          f"at ({w.x:.1f}, {w.y:.1f})")
    rig.close()

    # 6. A road crossing at the junction: it asks first, and only turns once the person says it is safe.
    js = [{"y": 30.0, "side": -1, "crossing": True}]
    rig, w = fresh(route(("north", 30, "Head north"), ("west", 20, "Turn left onto the path")), heading=0.0,
                   obstacles=town(30, js))
    agent.ASK_JUNCTION = fake_vision(w, js)
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="the cafe")
    w.advance()
    q = asked(before)
    stopped_at = w.x
    check("a crossing at the junction: it asks before turning (and hasn't gone in)", q and stopped_at > -3.0,
          f"{q} at x {stopped_at:.1f}")
    await rig.call("navigation", action="continue", reply="it's safe")
    w.advance()
    check("... and once they say it's safe, it goes on and gets there", w.x < -14.0 and not nav.ROUTE,
          f"at ({w.x:.1f}, {w.y:.1f})")
    rig.close()

    # 6b. A right turn, with GPS 5 m ahead of the truth: it still turns at the real opening.
    js = [{"y": 30.0, "side": 1}]
    rig, w = fresh(route(("north", 30, "Head north"), ("east", 20, "Turn right onto the path")), heading=0.0,
                   obstacles=town(30, js), gps_offset=(0.0, 5.0))
    agent.ASK_JUNCTION = fake_vision(w, js)
    await rig.call("navigate", destination="the cafe")
    w.advance()
    east = [(x, y) for x, y in w.path if x > 3.0]
    check("a right turn with GPS 5 m ahead: it turns at the real opening, into the side path",
          east and all(abs(y - 30.0) <= 1.5 for x, y in east) and w.x > 14.0 and w.clearance > 0.0,
          f"at ({w.x:.1f}, {w.y:.1f}), clearance {w.clearance:.2f}")
    rig.close()

    # 7. The navigator as Gemini is told about the junction tools.
    rig = Rig()
    names = {t["name"] for t in agent.AGENT_TOOLS}
    check("Gemini gets approach_turn, inspect_junction, take_turn and continue_past",
          {"approach_turn", "inspect_junction", "take_turn", "continue_past"} <= names, str(sorted(names)))
    rig.close()

    # 8. In the open (no wall to see a gap in), with GPS 5 m behind: the camera, asked while walking up, says
    # the path starts right beside it; it turns there, without standing still to ask.
    js = [{"y": 30.0, "side": -1}]
    asks: list = []
    rig, w = fresh(route(("north", 30, "Head north on the path"), ("west", 20, "Turn left onto the path")), heading=0.0,
                   gps_offset=(0.0, -5.0))
    agent.ASK_JUNCTION = fake_vision(w, js, starts=True, asks=asks)
    await rig.call("navigate", destination="the cafe")
    w.advance()
    west = [(x, y) for x, y in w.path if x < -2.0]
    check("in the open, GPS 5 m behind: the camera, asked while walking, finds the path; it turns at it",
          west and abs(west[0][1] - 30.0) <= 1.5 and w.x < -14.0, f"turned at y={west[0][1] if west else None}")
    check("... every camera question was asked while walking (none stood still for)", asks and all(asks), str(asks))
    rig.close()

    agent.ASK_JUNCTION = orig_ask
    agent.Pose.relocate = orig_relocate


async def seamless_tests() -> None:
    """The field test's lessons (2026-12-01): it crawled at 0.25-0.4 m/s, stopped to turn and to ask Gemini at every
    small doubt, walked into a ditch off the path, and said it had arrived too early."""
    print("Navigation: walking pace, no stop-and-go, the grass rule, the arrival check")
    agent.AGENT["speed"] = agent.NAV_SPEED

    def moving(rig) -> list:
        return [(m.linear.x, m.angular.z) for _, m in rig.robot.twists()]

    check("the default walking speed is 0.5 m/s (1.0 hit a wall with stale depth; 'faster' goes up to 1.0)",
          agent.NAV_SPEED == 0.5 and agent.SPEED_LEVELS[-1] == 1.0)
    # 1. An open, straight 60 m route at 'faster' x3 (1.0 m/s): about walking pace, and it never stops on the way.
    agent.AGENT["speed"] = 1.0
    rig, w = fresh(route(("north", 60, "Head north on Lomita Mall")), heading=0.0)
    t0 = rig.clock.now
    await rig.call("navigate", destination="Green Library")
    w.advance()
    tw = moving(rig)
    first = next(k for k, (vx, _) in enumerate(tw) if vx > 0)
    last = max(k for k, (vx, _) in enumerate(tw) if vx > 0)
    stops = sum(1 for vx, _ in tw[first:last] if vx <= 0)
    check("an open route: it walks at about 1 m/s (a little under a person's pace)",
          0.95 <= max(vx for vx, _ in tw) <= 1.0 + 1e-6, f"top {max(vx for vx, _ in tw):.2f} m/s")
    check("... and never stops on the way (no zero-speed command between setting off and arriving)",
          stops == 0 and w.at(0, 60) <= agent.ARRIVE_END_M + 1.0, f"{stops} stops, at ({w.x:.1f}, {w.y:.1f})")
    check("... so 60 m takes about a minute (it took over 2 at 0.4 m/s)", rig.clock.now - t0 < 75.0,
          f"{rig.clock.now - t0:.0f} s")
    rig.close()

    # 2. The Pi's CPU depth model: each depth frame 1.5 s old. It walks slower, as far as it could stop in.
    agent.AGENT["speed"] = 1.0
    rig, w = fresh(route(("north", 30, "Head north")), heading=0.0, depth_age=1.5)
    await rig.call("navigate", destination="Green Library")
    w.advance()
    top = max(vx for vx, _ in moving(rig))
    cap = (agent.OPEN_M - agent.STOP_MARGIN_M) / (1.5 + agent.REACT_S)
    check(f"depth frames 1.5 s old: it walks no faster than what it can see clear ({cap:.2f} m/s), and still walks",
          0.5 <= top <= cap + 1e-6 and w.at(0, 30) <= agent.ARRIVE_END_M + 1.0, f"top {top:.2f} m/s")
    rig.close()
    agent.AGENT["speed"] = agent.NAV_SPEED

    # 3. The depth sense sees something very close ahead: the step stops at once, with PUPPER_DEPTH_OBSTACLES off too
    # (that is find's indoor setting; outdoors a wall isn't anything the detector can name).
    real_fb, real_use = vision.freespace_blocked, vision.USE_DEPTH
    vision.USE_DEPTH = False
    try:
        vision.freespace_blocked = lambda vx, vy: "blocked: something low is right in front of me, very close; ..."
        rig, w = fresh(route(("north", 30, "Head north")), heading=0.0)
        await rig.call("navigate", destination="Green Library")
        w.advance()
        check("depth sees something very close ahead: no step, even with PUPPER_DEPTH_OBSTACLES=off", w.y < 0.5,
              f"walked to y={w.y:.1f}")
        rig.close()
    finally:
        vision.freespace_blocked, vision.USE_DEPTH = real_fb, real_use

    # 3b. The crash of 2026-12-01: a wall ahead, and depth that arrives only every 3 s (each frame 1.2 s old, so the
    # last look is up to 4.2 s old). It must never step on blind, nor touch the wall.
    agent.AGENT["speed"] = 1.0  # even asked to walk at 1 m/s
    rig, w = fresh(route(("north", 30, "Head north")), heading=0.0, obstacles=wall(6.0, -30.0, 30.0),
                   depth_every=3.0, depth_age=1.2)
    await rig.call("navigate", destination="Coupa Cafe")
    w.advance()
    tick = 1.0 / tt.robot_api.LLM_CMD_RATE + 1e-6  # (the sim records the age one control tick after it was read)
    blind_steps = [vx for age, vx in w.sent if vx > 0 and age > agent.DEPTH_STALE_S + tick]
    old_fast = [vx for age, vx in w.sent if vx > agent.CRAWL_SPEED + 1e-6 and age > agent.DEPTH_SLOW_AGE_S + tick]
    check("depth every 3 s with a wall ahead: never a step forward on a depth summary too old to use",
          not blind_steps and any(vx > 0 for _, vx in w.sent), f"{len(blind_steps)} blind steps")
    check("... no faster than a crawl on a 2-2.5 s old one", not old_fast, f"{len(old_fast)} too fast")
    check("... and it never touches the wall", w.clearance > 0.15, f"clearance {w.clearance:.2f} m")
    rig.close()
    agent.AGENT["speed"] = agent.NAV_SPEED

    # 3d. Depth every 2 s (fresh frames, never "stale"), a wall ahead, asked for 1 m/s: between frames it counts what
    # it walked since the last one, so it slows as it uses up the space it last saw clear (without that it walked at
    # full speed between frames; the close-stop on the next fresh frame was all that kept it off the wall).
    r = agent.walked_since({0.0: 1.5, 30.0: 2.0, 60.0: 2.0, -30.0: 0.9, -60.0: 2.0}, 0.5)
    check("walked_since: 0.5 m walked takes 0.5 m off straight ahead, 0.43 m at 30 deg, 0.25 m at 60 deg",
          abs(r[0.0] - 1.0) < 1e-6 and abs(r[30.0] - (2.0 - 0.5 * math.cos(math.radians(30)))) < 1e-6
          and abs(r[60.0] - 1.75) < 1e-6 and abs(r[-30.0] - (0.9 - 0.5 * math.cos(math.radians(30)))) < 1e-6, str(r))
    agent.AGENT["speed"] = 1.0
    rig, w = fresh(route(("north", 30, "Head north")), heading=0.0, obstacles=wall(6.0, -30.0, 30.0),
                   depth_every=2.0, depth_age=0.0)
    await rig.call("navigate", destination="Coupa Cafe")
    w.advance()
    top = max(vx for _, vx in w.sent)
    check("depth every 2 s, wall ahead, 1 m/s asked: it slows as it uses up the space it last saw clear (not full speed"
          " on an old view), and keeps clear of the wall", top < 0.9 and w.clearance > 0.3,
          f"top {top:.2f} m/s, clearance {w.clearance:.2f} m")
    rig.close()
    agent.AGENT["speed"] = agent.NAV_SPEED

    # 3e. The iPhone's LiDAR on board: fresh measured depth for the middle three strips, while the fisheye's comes
    # only every 3 s. It walks on the phone's (no "no depth" stops straight ahead), and still stops short of the wall.
    rig, w = fresh(route(("north", 30, "Head north")), heading=0.0, obstacles=wall(8.0, -30.0, 30.0),
                   depth_every=3.0, depth_age=1.2, phone=True)
    at5 = []
    real_advance = w.advance

    def advance_watch():
        real_advance()
        if not at5 and w.y >= 5.0:
            at5.append(rig.clock.now)

    w.advance = advance_watch
    t0 = rig.clock.now
    await rig.call("navigate", destination="Coupa Cafe")
    w.advance()
    took = at5[0] - t0 if at5 else float("inf")
    check("with the phone's LiDAR: the first 5 m in under 15 s at 0.5 m/s (31 s on the fisheye's 3 s old depth alone)",
          took < 15.0, f"{took:.1f} s")
    check("... and stops short of the wall the phone sees", w.clearance > 0.3, f"clearance {w.clearance:.2f} m")
    rig.close()
    vision.PHONE.update(time=0.0, strips={})

    # 3f. The phone's LiDAR as the only depth sense (the fisheye's depth model stands down while it measures): it sees
    # the middle three strips, the sides are unknown. A wall across all three, 2 m ahead: it used to read every way
    # closed and stop ("nothing open ahead"); now it turns in place to look at a side, finds the way round and walks on.
    unknown = {60.0, -60.0}
    check("choose_heading: a side nothing has looked at leaves room for the body beside an open diagonal",
          agent.choose_heading(0.0, {0.0: 0.8, 30.0: 2.0, -30.0: 0.3, 60.0: 0.0, -60.0: 0.0}, unknown=unknown) == 30.0
          and agent.choose_heading(0.0, {0.0: 0.8, 30.0: 2.0, -30.0: 0.3, 60.0: 0.0, -60.0: 0.0}) is None)
    check("... but is never a way to walk itself",
          agent.choose_heading(60.0, {0.0: 0.3, 30.0: 0.3, -30.0: 0.3, 60.0: 0.0, -60.0: 0.0}, unknown=unknown) is None)
    rig, w = fresh(route(("north", 30, "Head north")), heading=0.0, obstacles=wall(2.0, -1.6, 1.6),
                   depth_every=1e9, phone=True)  # the fisheye's depth: one post at the start, then nothing
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="Coupa Cafe")
    w.advance()
    looked = [e for e in nav_events(before) if "stuck" in e["text"] or "nothing open" in e["text"]]
    check("phone LiDAR only, a wall across the middle 2 m ahead: it turns to look, goes round it and walks on",
          w.y > 4.0 and w.clearance > 0.2, f"y={w.y:.1f}, clearance {w.clearance:.2f} m; {looked[:2]}")
    check("... and never walked toward a side nobody had looked at (every step forward with depth seen ahead)",
          all(age <= agent.DEPTH_STALE_S for age, vx in w.sent if vx > 0), "")
    rig.close()
    vision.PHONE.update(time=0.0, strips={})

    # 3c. The depth sense stops answering mid-walk: it stops stepping at once, then says it can't see and asks.
    rig, w = fresh(route(("north", 40, "Head north")), heading=0.0, depth_every=1e9)  # one post, at the start
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="Coupa Cafe")
    w.advance()
    q = asked(before)
    tick = 1.0 / tt.robot_api.LLM_CMD_RATE + 1e-6
    blind_steps = [vx for age, vx in w.sent if vx > 0 and age > agent.DEPTH_STALE_S + tick]
    check("no depth after the start: it never walks blind, and asks the person (it can't see)",
          not blind_steps and w.y < 3.0 and q and "can't see" in q[-1], f"{q}; y={w.y:.1f}; {len(blind_steps)} blind steps")
    rig.close()

    # 4. The grass rule: a 2 m path curving up to 3 m off Google's straight line, lawn on both sides. It keeps to
    # the path (it walked into a ditch beside one in the field), at walking pace.
    def center(y: float) -> float:
        return 3.0 * math.sin(math.pi * max(0.0, y) / 40.0)

    path = lambda x, y: abs(x - center(y)) <= 1.0 or y < 1.0  # noqa: E731  (a little plaza to start on)
    rig, w = fresh(route(("north", 40, "Head north on the path")), heading=0.0, grass=lambda x, y: not path(x, y))
    await rig.call("navigate", destination="the library")
    w.advance()
    off = max(abs(x - center(y)) for x, y in w.path if y >= 1.0)
    check("grass both sides of a curving path: it keeps to the path all the way (never a foot on the lawn)",
          off <= 1.0 and w.y > 40 - agent.ARRIVE_END_M - 1.5, f"at most {off:.2f} m from the middle; y={w.y:.1f}")
    check("... at its walking speed", max(vx for vx, _ in moving(rig)) >= agent.NAV_SPEED - 0.05)
    rig.close()

    # 5. The path ends at a lawn: it never steps onto it, and asks; "the grass is fine" lets it walk across.
    lawn = lambda x, y: y > 12.0  # noqa: E731
    rig, w = fresh(route(("north", 30, "Head north")), heading=0.0, grass=lawn)
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="the quad")
    w.advance()
    q = asked(before)
    check("a path that ends at a lawn: it doesn't step onto the grass, and asks the person",
          max(y for _, y in w.path) <= 12.0 and q and "grass" in q[-1], f"{q}; furthest y {max(y for _, y in w.path):.1f}")
    res = await tools.call(rig.ts, "navigation", {"action": "grass_ok"})
    await rig.settle()
    w.advance()
    check("... 'the grass is fine' (navigation grass_ok): it walks across the lawn and gets there",
          res.ok and w.y >= 30 - agent.ARRIVE_END_M - 1.0 and abs(w.x) <= agent.CORRECT_M + 1.0 and not nav.ROUTE,
          f"{res.message}; at ({w.x:.1f}, {w.y:.1f})")
    rig.close()

    # 6. Something in the way it can't get past: it sidesteps by itself twice (no decision, no stop to think), then
    # the navigator decides.
    calls_log = []
    real_write, real_on = agent.NAV_LOG.write, agent.NAV_LOG.on
    agent.NAV_LOG.write = lambda kind, **f: calls_log.append((f.get("tool"), f.get("decided"))) if kind == "call" else None
    agent.NAV_LOG.on = False  # (tick's log lines stay off; calls are recorded through write)
    try:
        rig, w = fresh(route(("north", 30, "Head north")), heading=0.0, obstacles=wall(10.0, -30.0, 30.0))
        await rig.call("navigate", destination="the bookstore")
        w.advance()
        rig.close()
    finally:
        agent.NAV_LOG.write, agent.NAV_LOG.on = real_write, real_on
    first_brain = next((k for k, (_, d) in enumerate(calls_log) if d == "RuleBrain"), len(calls_log))
    auto_detours = [t for t, d in calls_log[:first_brain] if t == "detour" and d == "auto"]
    check("stuck: it sidesteps by itself first (no navigator decision, at most twice), then it is asked",
          calls_log[:2] == [("follow_path", "auto"), ("detour", "auto")] and 1 <= len(auto_detours) <= agent.AUTO_DETOURS
          and first_brain < len(calls_log), str(calls_log[:8]))

    # 7. The navigator says "arrived" 50 m short (as Gemini did in the field): refused, it keeps going.
    class SaysArrived(agent.RuleBrain):
        def __init__(self) -> None:
            super().__init__()
            self.seen = []

        async def decide(self, last):
            self.seen.append(last)
            if not any((x or {}).get("outcome") == "not_there_yet" for x in self.seen):
                return "finish", {"arrived": True, "summary": "I think we're there"}
            return "finish", {"arrived": False, "summary": "testing"}

    brain = SaysArrived()
    agent.make_brain = lambda: brain
    rig, w = fresh(route(("north", 60, "Head north")), heading=0.0, obstacles=wall(10.0, -30.0, 30.0))
    agent.make_brain = lambda: brain  # (fresh() put the rules back)
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="Coupa Cafe")
    w.advance()
    refusal = next((x for x in brain.seen if (x or {}).get("outcome") == "not_there_yet"), None)
    check("'arrived' 50 m from the end is refused (not_there_yet, with how far is left)",
          refusal is not None and refusal["metres_left"] > agent.ARRIVE_DEST_M
          and not any(e["text"].startswith("arrived") for e in nav_events(before)), str(refusal))
    rig.close()
    agent.make_brain = _make_brain


def forward(rig: Rig) -> int:
    """How many forward walking commands the robot has been sent."""
    return len([m for _, m in rig.robot.twists() if m.linear.x > 0])


CLEAR = {"road_visible": True, "moving_vehicles": False, "coming_from": "none", "dont_walk_signal": False,
         "clear_to_cross": True, "confidence": 0.9, "why": "an empty road both ways"}
CARS = {"road_visible": True, "moving_vehicles": True, "coming_from": "left", "dont_walk_signal": False,
        "clear_to_cross": False, "confidence": 0.9, "why": "a car coming from the left"}
UNSURE = {"road_visible": False, "moving_vehicles": False, "coming_from": "none", "dont_walk_signal": False,
          "clear_to_cross": False, "confidence": 0.3, "why": "a parked van hides the road"}


def traffic(rig: Rig, w: World, answers: list, on_look=None):
    """A fake look at the road (nav_agent.ASK_TRAFFIC): the answers in turn (the last one for ever), noting at
    each look where the robot was, which way it faced and how many forward commands it had been sent."""
    looks: list[dict] = []

    async def look(robot, pause):
        w.advance()
        looks.append({"x": w.x, "y": w.y, "heading": w.heading, "forward": forward(rig), "at": rig.clock.now})
        if on_look is not None:
            on_look(len(looks))
        if not await pause(agent.CROSS_FRAME_GAP_S):
            return None
        a = answers[min(len(looks) - 1, len(answers) - 1)]
        return None if a is None else {**a, "taken": robot.now()}

    agent.ASK_TRAFFIC = look
    return looks


async def crossing_tests() -> None:
    print("Navigation: crossing a road (Pupper checks for traffic itself)")
    orig_ask = agent.ASK_TRAFFIC
    road = route(("north", 20, "Head north"), ("west", 12, "Turn left onto Serra St"))
    n = agent.CLEAR_LOOKS

    # The verdict: clear only when every field says so, surely enough, and the answer is fresh.
    v = agent.traffic_verdict
    check("a look is clear only when the road is seen both ways, nothing moves, no don't-walk signal, and it is sure",
          v(CLEAR)[0] == "clear" and v(CARS)[0] == "traffic" and v({**CLEAR, "dont_walk_signal": True})[0] == "traffic"
          and v(UNSURE)[0] == "unsure" and v({**CLEAR, "confidence": 0.5})[0] == "unsure"
          and v({**CLEAR, "road_visible": False})[0] == "unsure",
          str([v(a)[0] for a in (CLEAR, CARS, UNSURE)]))
    no_field = {k: x for k, x in CLEAR.items() if k != "moving_vehicles"}
    check("no answer, a missing field, or an answer that came late: unsure, never clear",
          v(None)[0] == "unsure" and v({})[0] == "unsure" and v(no_field)[0] == "unsure"
          and v({**CLEAR, "taken": 100.0}, 100.0 + agent.LOOK_FRESH_S + 1)[0] == "unsure"
          and v({**CLEAR, "taken": 100.0}, 101.0)[0] == "clear")

    # A look is two different frames: a camera that stopped sending new ones is no look at all.
    class Cam:
        def __init__(self, frames):
            self.frames = list(frames)

        def get_nowait(self):
            return type("Img", (), {"data": self.frames.pop(0) if len(self.frames) > 1 else self.frames[0]})()

        def put_nowait(self, msg):
            pass

    async def no_pause(seconds):
        return True

    two = await agent.traffic_frames(type("R", (), {"latest_image": Cam([b"one", b"two"])})(), no_pause)
    same = await agent.traffic_frames(type("R", (), {"latest_image": Cam([b"one"])})(), no_pause)
    none = await agent.traffic_frames(type("R", (), {})(), no_pause)
    check("a look needs two different camera frames (a stalled camera, or none: no look)",
          two == (b"one", b"two") and same is None and none is None, f"{two}, {same}, {none}")

    # The real look (ask_traffic), with Gemini's reply faked: both frames go, with the schema, and the answer
    # carries when its second frame was taken.
    sent = []

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"candidates": [{"content": {"parts": [{"text": json.dumps(CLEAR)}]}}]}).encode()

    def urlopen(req, timeout=None):
        sent.append(json.loads(req.data.decode()))
        return Reply()

    orig_urlopen, orig_key = agent.urllib.request.urlopen, os.environ.get("GEMINI_API_KEY")
    agent.urllib.request.urlopen, os.environ["GEMINI_API_KEY"] = urlopen, "test-key"
    try:
        cam = type("R", (), {"latest_image": Cam([b"one", b"two"]), "now": lambda self: 50.0})()
        answer = await agent.ask_traffic(cam, no_pause)
    finally:
        agent.urllib.request.urlopen = orig_urlopen
        os.environ.pop("GEMINI_API_KEY") if orig_key is None else os.environ.update(GEMINI_API_KEY=orig_key)
    parts = sent[0]["contents"][0]["parts"] if sent else []
    check("the look sends both frames and the question, asks for the schema, and notes when it was taken",
          len([x for x in parts if "inlineData" in x]) == 2 and "second taken" in parts[-1].get("text", "")
          and sent[0]["generationConfig"]["responseSchema"] == agent.TRAFFIC_SCHEMA and answer is not None
          and answer["taken"] == 50.0 and agent.traffic_verdict(answer, 51.0)[0] == "clear", f"{answer}")

    # 1. A clear road: it stops, faces the road, looks, says so and crosses, without asking anyone.
    rig, w = fresh(road, heading=0.0)
    looks = traffic(rig, w, [CLEAR])
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="the stadium")
    w.advance()
    words = said(before)
    check("a clear road: it crosses by itself and arrives, asking nobody", w.at(-12, 20) <= agent.ARRIVE_M + 1.0
          and not nav.ROUTE and not asked(before), f"at ({w.x:.1f}, {w.y:.1f}), asked {asked(before)}")
    check(f"... after exactly {n} clear looks in a row, standing still at the road the whole time", len(looks) == n
          and looks[0]["forward"] == looks[-1]["forward"] and all(abs(k["y"] - 20) <= agent.ARRIVE_M + 1.0
                                                                    and k["x"] > -1.0 for k in looks),
          str([(round(k["x"], 1), round(k["y"], 1), k["forward"]) for k in looks]))
    check("... facing the road as it came up to it (north: Serra St runs across its view, both ways in sight)",
          all(abs(nav.wrap(k["heading"] - 0.0)) <= 15.0 for k in looks), str([round(k["heading"]) for k in looks]))
    waits = [k for k, t in enumerate(words) if t == "We're at Serra Street. Wait here while I check for traffic."]
    goes = [k for k, t in enumerate(words) if t == "It's clear. Crossing now."]
    check("... it says 'Wait here while I check for traffic', then 'It's clear. Crossing now.'",
          len(waits) == 1 and len(goes) == 1 and waits[0] < goes[0], str(words))
    rig.close()

    # 2. Traffic, then a gap: it warns the person, doesn't move while there is traffic, and goes by itself after.
    rig, w = fresh(road, heading=0.0)
    looks = traffic(rig, w, [CARS] * 4 + [CLEAR])
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="the stadium")
    w.advance()
    words = said(before)
    check("traffic: it says so and tells the person not to cross", "Traffic from the left. Don't cross yet. Wait here."
          in words, str(words))
    check("... takes no step while there is traffic, nor until the clear looks are in", len(looks) == 4 + n
          and looks[0]["forward"] == looks[-1]["forward"], str([k["forward"] for k in looks]))
    check("... and when the traffic has gone it crosses by itself, with no go-ahead from the person",
          w.at(-12, 20) <= agent.ARRIVE_M + 1.0 and not nav.ROUTE and not asked(before)
          and words.index("It's clear. Crossing now.") > words.index("Traffic from the left. Don't cross yet. Wait here."),
          f"at ({w.x:.1f}, {w.y:.1f}), asked {asked(before)}, said {words}")
    rig.close()

    # 3. A car comes while it is counting clear looks: the count starts over.
    rig, w = fresh(road, heading=0.0)
    looks = traffic(rig, w, [CLEAR] * (n - 1) + [CARS] + [CLEAR])
    await rig.call("navigate", destination="the stadium")
    w.advance()
    check(f"a car after {n - 1} clear looks: it needs {n} more in a row", len(looks) == 2 * n
          and looks[0]["forward"] == looks[-1]["forward"] and not nav.ROUTE, f"{len(looks)} looks")
    rig.close()

    # 3b. A step that turns and then crosses: it turns to face across the road before it looks.
    rig, w = fresh(route(("north", 20, "Head north"), ("west", 12, "Turn left and cross Serra St")), heading=0.0)
    looks = traffic(rig, w, [CLEAR])
    await rig.call("navigate", destination="the stadium")
    w.advance()
    check("a step that turns, then crosses: it faces across the road (west) to look, without stepping",
          len(looks) == n and all(abs(nav.wrap(k["heading"] - 270.0)) <= agent.TURN_TOL_DEG for k in looks)
          and looks[0]["forward"] == looks[-1]["forward"] and w.at(-12, 20) <= agent.ARRIVE_M + 1.0,
          str([round(k["heading"]) for k in looks]))
    rig.close()

    # 4. Traffic that never stops: it keeps waiting (reminding the person), then asks whether to keep waiting.
    #    The person's "it's safe" doesn't send it into traffic it can see: it looks again.
    rig, w = fresh(road, heading=0.0)
    answers = [CARS]
    looks = traffic(rig, w, answers)
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="the stadium")
    w.advance()
    q, words = asked(before), said(before)
    waited = looks[-1]["at"] - looks[0]["at"]
    check("traffic that never stops: it never steps into the road", forward(rig) == looks[0]["forward"]
          and w.x > -1.0, f"{forward(rig)} vs {looks[0]['forward']}, x {w.x:.1f}")
    check(f"... reminds the person to keep waiting, and after about {agent.CROSS_WAIT_MAX_S:.0f} s asks whether to"
          " keep waiting (not whether it is safe)", "Still traffic from the left. Keep waiting." in words and q
          and "keep waiting" in q[-1] and "traffic" in q[-1] and nav.ROUTE.get("pending_ok") is None
          and agent.CROSS_WAIT_MAX_S - 5 <= waited <= agent.CROSS_WAIT_MAX_S + 5 and not nav.ROUTE.get("running"),
          f"waited {waited:.0f} s, asked {q}, said {words[-3:]}")
    seen, at = len(looks), forward(rig)
    await rig.call("navigation", action="continue", reply="it's safe, go")
    w.advance()
    check("... 'it's safe, go' while Pupper still sees traffic: it looks again, and doesn't step into the road",
          len(looks) > seen and forward(rig) == at and w.x > -1.0 and len(asked(before)) == 2,
          f"{len(looks) - seen} more looks, {forward(rig) - at} steps, x {w.x:.1f}, asked {len(asked(before))} times")
    answers[:] = [CLEAR]
    await rig.call("navigation", action="continue", reply="keep waiting")
    w.advance()
    check("... and once the traffic has gone, it crosses", w.at(-12, 20) <= agent.ARRIVE_M + 1.0 and not nav.ROUTE,
          f"at ({w.x:.1f}, {w.y:.1f})")
    rig.close()

    # 5. It can't tell (the road is hidden, or no answer): after a few looks it asks the person, as before.
    for name, answer in (("the road is hidden", UNSURE), ("the camera can't be asked", None)):
        rig, w = fresh(road, heading=0.0)
        looks = traffic(rig, w, [answer])
        before = deaf_mode.EVENTS.last_id
        await rig.call("navigate", destination="the stadium")
        w.advance()
        q = asked(before)
        check(f"{name}: no crossing; after {agent.CROSS_FAILS_MAX} looks it asks the person",
              len(looks) == agent.CROSS_FAILS_MAX and forward(rig) == looks[0]["forward"] and q and "road" in q[-1]
              and said(before)[-1].startswith("I can't make sure the road is clear"), f"{len(looks)} looks, asked {q}")
        rig.close()

    # 5b. Then the person's go-ahead opens it, as before. And a look that breaks counts as no look.
    rig, w = fresh(road, heading=0.0)

    async def broken(robot, pause):
        raise RuntimeError("the camera view couldn't be made")

    agent.ASK_TRAFFIC = broken
    before = deaf_mode.EVENTS.last_id
    start = len(rig.records)
    await rig.call("navigate", destination="the stadium")
    w.advance()
    crashed = [r for r in rig.outcomes(start) if "raised" in r]
    check("a look that raises: no crash, no crossing; it asks the person", not crashed and asked(before)
          and w.x > -1.0 and nav.ROUTE.get("pending_ok") == 1, f"{rig.outcomes(start)[-2:]}, asked {asked(before)}")
    await rig.call("navigation", action="continue", reply="it's safe, go")
    w.advance()
    check("... and when Pupper couldn't see, the person's 'it's safe' lets it cross", w.at(-12, 20) <= agent.ARRIVE_M + 1.0
          and not nav.ROUTE, f"at ({w.x:.1f}, {w.y:.1f})")
    rig.close()

    # 6. "Stop" while it waits at the road: the run ends there.
    rig, w = fresh(road, heading=0.0)
    looks = traffic(rig, w, [CARS], on_look=lambda k: nav.ROUTE.clear() if k == 3 else None)
    start = len(rig.records)
    await rig.call("navigate", destination="the stadium")
    w.advance()
    crashed = [r for r in rig.outcomes(start) if "raised" in r or "failed" in r.lower()]
    check("stopped while waiting for traffic: it ends there, no crash, no step", len(looks) == 3 and not crashed
          and forward(rig) == looks[0]["forward"] and not nav.ROUTE, f"{len(looks)} looks, {rig.outcomes(start)[-2:]}")
    rig.close()

    # 7. "Is it safe? Go" while it is still watching: it says it is checking itself, and nothing opens the gate.
    rig, w = fresh(road, heading=0.0)
    replies = []

    def press(k):
        if k == 2:
            replies.append(asyncio.ensure_future(tools.call(rig.ts, "navigation", {"action": "continue", "reply": "go"})))

    looks = traffic(rig, w, [CARS] * 5 + [CLEAR], on_look=press)
    await rig.call("navigate", destination="the stadium")
    w.advance()
    res = replies[0].result() if replies and replies[0].done() else None
    check("'go' while it is watching the traffic: it answers that it is checking, and still waits for the gap",
          res is not None and "checking for traffic" in res.message and len(looks) == 5 + n
          and looks[0]["forward"] == looks[-1]["forward"] and not nav.ROUTE, f"{res and res.message}, {len(looks)} looks")
    rig.close()

    # 8. A step straight across ("Cross Serra St"), and a navigator that asks the person first anyway: their "it's
    #    safe" opens nothing; Pupper still checks for traffic itself.
    across = route(("north", 20, "Head north"), ("north", 12, "Cross Serra St"))
    script = [("ask_person", {"question": "Is it safe to cross?"})]
    posts = []

    def post(body):
        posts.append(1)
        name, args = script[min(len(posts) - 1, len(script) - 1)]
        return {"candidates": [{"content": {"role": "model", "parts": [{"functionCall": {"name": name, "args": args}}]}}]}

    rig, w = fresh(across, heading=0.0)
    agent.make_brain = lambda: agent.GeminiBrain("test-key", post=post)
    looks = traffic(rig, w, [CARS])
    await rig.call("navigate", destination="the stadium")
    w.advance()
    check("a navigator that asks before the road: the question is asked, but no look was needed yet",
          nav.ROUTE.get("question") == "Is it safe to cross?" and nav.ROUTE.get("pending_ok") is None and not looks,
          f"{nav.ROUTE.get('question')}, pending {nav.ROUTE.get('pending_ok')}, {len(looks)} looks")
    script[:] = [("finish", {"arrived": False, "summary": "the person will decide"})]
    at = forward(rig)
    await rig.call("navigation", action="continue", reply="it's safe")
    w.advance()
    check("... and the person's 'it's safe' doesn't open the road: Pupper looks itself, sees traffic, and stays",
          looks and forward(rig) == at and w.y <= 20 + 1.0, f"{len(looks)} looks, {forward(rig) - at} steps, y {w.y:.1f}")
    nav.ROUTE.clear()
    rig.close()
    agent.make_brain = _make_brain

    rig, w = fresh(across, heading=0.0)
    looks = traffic(rig, w, [CARS, CARS, CLEAR])
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="the stadium")
    w.advance()
    check("a step straight across a road: waits for the gap, then crosses and arrives, asking nobody",
          w.at(0, 32) <= agent.ARRIVE_M + 1.0 and not nav.ROUTE and not asked(before) and len(looks) == 2 + n
          and looks[0]["forward"] == looks[-1]["forward"], f"at ({w.x:.1f}, {w.y:.1f}), {len(looks)} looks")
    rig.close()

    # 9. A crossing the camera sees at a junction (the route's words don't say road): checked the same way.
    orig_junction, orig_relocate = agent.ASK_JUNCTION, agent.Pose.relocate
    js = [{"y": 30.0, "side": -1, "crossing": True}]
    rig, w = fresh(route(("north", 30, "Head north"), ("west", 20, "Turn left onto the path")), heading=0.0,
                   obstacles=town(30, js))
    agent.ASK_JUNCTION = fake_vision(w, js)
    looks = traffic(rig, w, [CARS, CLEAR])
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="the cafe")
    w.advance()
    check("a crossing seen at a junction: it waits for the traffic, then goes on by itself and gets there",
          len(looks) == 1 + n and looks[0]["forward"] == looks[-1]["forward"] and w.x < -14.0 and not nav.ROUTE
          and not asked(before) and "We're at a road. Wait here while I check for traffic." in said(before),
          f"{len(looks)} looks, at ({w.x:.1f}, {w.y:.1f}), asked {asked(before)}")
    rig.close()

    rig, w = fresh(route(("north", 30, "Head north"), ("west", 20, "Turn left onto the path")), heading=0.0,
                   obstacles=town(30, js))
    agent.ASK_JUNCTION = fake_vision(w, js)
    answers = [CARS]
    looks = traffic(rig, w, answers)
    before = deaf_mode.EVENTS.last_id
    await rig.call("navigate", destination="the cafe")
    w.advance()
    seen, at = len(looks), forward(rig)
    await rig.call("navigation", action="continue", reply="go")
    w.advance()
    check("... with traffic that doesn't stop: 'go' opens nothing there either; it looks again and stays",
          len(asked(before)) == 2 and len(looks) > seen and forward(rig) == at and w.x > -3.0,
          f"asked {len(asked(before))} times, {len(looks) - seen} more looks, {forward(rig) - at} steps, x {w.x:.1f}")
    answers[:] = [CLEAR]
    await rig.call("navigation", action="continue", reply="keep waiting")
    w.advance()
    check("... and it goes on once it is clear", w.x < -14.0 and not nav.ROUTE, f"at ({w.x:.1f}, {w.y:.1f})")
    rig.close()
    agent.ASK_JUNCTION, agent.Pose.relocate = orig_junction, orig_relocate
    agent.ASK_TRAFFIC = orig_ask


async def haptic_tests() -> None:
    print("Navigation: the haptic leash (cues felt in the handle)")
    import haptic_leash as hl

    check("the tests never buzz the real leash (PUPPER_LEASH=off: cues are only recorded)", not agent.HAPTIC.sender.on)
    side = hl.turn_side
    check("turn side from Google's maneuver: left, right, slight/sharp/fork too; straight on is no cue",
          [side({"maneuver": m}) for m in ("TURN_LEFT", "TURN_SLIGHT_RIGHT", "FORK_LEFT", "TURN_SHARP_RIGHT",
                                            "STRAIGHT", "DEPART", "NAME_CHANGE")]
          == ["left", "right", "left", "right", None, None, None])
    check("... and from the words when there is no maneuver ('Turn left onto ...', but not 'the left sidewalk')",
          side({"instruction": "Turn left onto Serra St"}) == "left" and side({"instruction": "Keep right"}) == "right"
          and side({"instruction": "Head north on the left sidewalk"}) is None)

    class Rec:  # a Sender that only records
        def __init__(self):
            self.history = []

        def cue(self, name):
            self.history.append(name)

    h = hl.NavHaptics(Rec())
    for t in (0.0, 0.3, 0.6):  # something in the way for a moment: no buzz
        h.obstacle(True, False, t)
    h.obstacle(False, True, 0.7)
    check("something in the way for under a second: no cue", h.sender.history == [], str(h.sender.history))
    for t in (1.0, 1.5, 2.0, 2.5):
        h.obstacle(True, False, t)
    check("in the way for a second: STOP, once", h.sender.history == ["stop"], str(h.sender.history))
    h.obstacle(False, False, 3.0)  # the way is open but it isn't walking yet: still waiting
    h.obstacle(False, True, 3.2)
    h.obstacle(True, False, 3.6)  # in the way again before a second of walking: no GO, no second STOP
    h.obstacle(False, True, 4.0)
    h.obstacle(False, True, 4.5)
    check("open again, but walking for under a second (or blocked again meanwhile): no GO yet",
          h.sender.history == ["stop"], str(h.sender.history))
    h.obstacle(False, True, 5.0)
    check("walking with the way open for a second: GO", h.sender.history == ["stop", "go"], str(h.sender.history))
    h = hl.NavHaptics(Rec())
    h.obstacle(True, False, 0.0)  # stopped by something in the way, then turning in place: the view ahead opens
    for t in (0.4, 0.8, 1.2):
        h.obstacle(False, False, t)
    check("stopped by something, then turning in place to find a way: still STOP after a second",
          h.sender.history == ["stop"], str(h.sender.history))
    h = hl.NavHaptics(Rec())
    for t in (0.0, 1.0, 2.0):  # turning in place at a corner, nothing in the way: no STOP
        h.obstacle(False, False, t)
    check("turning in place at a corner (nothing in the way): no cue", h.sender.history == [], str(h.sender.history))
    h = hl.NavHaptics(Rec())
    step = {"maneuver": "TURN_RIGHT", "instruction": "Turn right"}
    h.turn(step), h.turn(step), h.turn({"maneuver": "STRAIGHT"}), h.arrived(), h.arrived()
    check("a turn is felt once per step, straight on not at all, and ARRIVED once", h.sender.history == ["right", "arrived"],
          str(h.sender.history))
    h = hl.NavHaptics(Rec())
    h.road_wait()
    for t in (0.0, 1.0, 2.0, 3.0):  # the person said go (Pupper couldn't tell): it walks on, no GO buzz
        h.obstacle(False, True, t)
    for t in (4.0, 5.0, 6.0):  # ... and a later obstacle still gets its STOP
        h.obstacle(True, False, t)
    check("a road the person gave the go-ahead for: no GO (their call); later obstacles still get STOP",
          h.sender.history == ["stop", "stop"], str(h.sender.history))

    sent, gate = [], __import__("threading").Event()

    class Leash:  # a leash that is slow to answer its first cue
        def send(self, cmd):
            if not sent:
                gate.wait(2.0)
            sent.append(cmd)
            return "OK " + cmd

    s = hl.Sender(Leash())
    s.on, s.lengths = True, {}
    s.cue("left")
    await _real_sleep(0.05)  # LEFT is being sent; RIGHT and GO wait behind it
    s.cue("right"), s.cue("go"), s.cue("stop")
    gate.set()
    for _ in range(100):
        if len(sent) >= 3:
            break
        _real_sleep(0.01)
    _real_sleep(0.05)
    for _ in range(100):
        if len(sent) >= 3:
            break
        await _real_sleep(0.01)
    check("STOP drops a GO still waiting (no longer true), keeps a turn waiting", sent == ["LEFT", "RIGHT", "STOP"], str(sent))

    sent2: list[tuple[str, float]] = []

    class Quick:  # a leash that answers at once
        def send(self, cmd):
            sent2.append((cmd, __import__("time").monotonic()))
            return "OK " + cmd

    s = hl.Sender(Quick())
    s.on, s.lengths = True, {"left": 0.3, "stop": 0.2}
    s.cue("left"), s.cue("stop"), s.cue("go")  # at a road: the turn and the stop come together
    for _ in range(200):
        if len(sent2) >= 3:
            break
        await _real_sleep(0.01)
    gaps = [round(b[1] - a[1], 2) for a, b in zip(sent2, sent2[1:])]
    check("no cue is cut off: LEFT then STOP together at a road, each sent once the one before has played",
          [c for c, _ in sent2] == ["LEFT", "STOP", "GO"] and gaps[0] >= 0.3 + hl.GAP_S - 0.02
          and gaps[1] >= 0.2 + hl.GAP_S - 0.02, f"{sent2} gaps {gaps}")

    def felt() -> list[str]:
        return agent.HAPTIC.sender.history

    # A walk: north 60 m, left 20 m. LEFT at the corner, then ARRIVED at the end, each once.
    rig, w = fresh(route(("north", 60, "Head north on Lomita Mall"), ("west", 20, "Turn left onto the path")), heading=0.0)
    felt().clear()
    where: list[tuple[str, float, float]] = []
    orig_cue = agent.HAPTIC.sender.cue
    agent.HAPTIC.sender.cue = lambda name: (where.append((name, w.x, w.y)), orig_cue(name))
    await rig.call("navigate", destination="Green Library")
    w.advance()
    agent.HAPTIC.sender.cue = orig_cue
    check("a walk with a left turn: LEFT, then ARRIVED, each once", felt() == ["left", "arrived"], str(felt()))
    check("... LEFT at the corner, ARRIVED at the end", len(where) == 2 and math.hypot(where[0][1], where[0][2] - 60) <= 6
          and math.hypot(where[1][1] + 20, where[1][2] - 60) <= agent.ARRIVE_M + 1.0,
          str([(n, round(x, 1), round(y, 1)) for n, x, y in where]))
    rig.close()

    # A road: STOP as it stops to check for traffic, GO when it saw the road clear (after the turn onto it).
    rig, w = fresh(route(("north", 20, "Head north"), ("west", 12, "Turn left onto Serra St")), heading=0.0)
    orig_ask = agent.ASK_TRAFFIC
    traffic(rig, w, [CARS] * 2 + [CLEAR])
    felt().clear()
    await rig.call("navigate", destination="the stadium")
    w.advance()
    agent.ASK_TRAFFIC = orig_ask
    check("a road: LEFT, STOP at the road, GO once it is clear, ARRIVED", felt() == ["left", "stop", "go", "arrived"],
          str(felt()))
    rig.close()

    # A wall across the way: STOP as it stands at the wall (turning in place to find a way around counts as
    # standing). Feeling its way along the wall it walks a few seconds, then stands again: GO and STOP, each
    # true when felt, alternating, and never a flurry.
    fetch = lambda k, lat, lon, dest: route(("north", 30, "Head north"))  # noqa: E731
    rig, w = fresh(fetch, heading=0.0, obstacles=wall(10.0, -30.0, 30.0))
    felt().clear()
    when: list[tuple[str, float, float]] = []
    orig_cue = agent.HAPTIC.sender.cue
    agent.HAPTIC.sender.cue = lambda name: (when.append((name, rig.clock.monotonic(), w.y)), orig_cue(name))
    await rig.call("navigate", destination="the cafe")
    await walk_until_idle(rig, w)
    agent.HAPTIC.sender.cue = orig_cue
    check("something in the way: STOP first, at the wall", felt()[:1] == ["stop"] and when and when[0][2] > 8.0,
          str([(n, round(y, 1)) for n, _, y in when]))
    check("... then STOP and GO alternate (never twice the same), at least 5 s apart (no flurry in the handle)",
          all(a[0] != b[0] and b[1] - a[1] >= 5.0 for a, b in zip(when, when[1:])),
          str([(n, round(t, 1)) for n, t, _ in when]))
    await rig.call("navigation", action="stop")
    rig.close()


async def main() -> int:
    await haptic_tests()
    await unit_tests()
    await tool_tests()
    await agent_tests()
    await narration_tests()
    await human_nav_tests()
    await compass_tests()
    await no_pause_tests()
    await junction_tests()
    await seamless_tests()
    await crossing_tests()
    print(f"\n{tt.PASS} passed, {tt.FAIL} failed")
    return 1 if tt.FAIL else 0


if __name__ == "__main__":
    import asyncio

    sys.exit(asyncio.run(main()))
