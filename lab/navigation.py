"""Navigation: Pupper walks a person to a place, by Google Maps walking directions.

Two tools:

  navigate(destination)   "take me to Green Library". Pupper asks Google's Routes API for a walking
                          route from where it is (GPS) to there, says how far it is, and walks the
                          first step of it.
  navigation(action)      "continue" walks the next step; "status" says where Pupper is on the
                          route; "stop" ends the route.

How it walks. A route is Google's list of steps ("Head north on Lomita Mall, 120 m", "Turn left
onto Serra St"). Pupper walks one step at a time and stops at the end of each, says the next
instruction and waits for the person to say "continue": the person, not Pupper, decides when to
turn and when it is safe to cross a street. A long step also stops every CHECKPOINT_M. Within a
step Pupper steers by pure pursuit: from its GPS position it aims at the point LOOKAHEAD_M further
along the step's line, and turns toward it by its compass (the IMU's heading, NORTH_YAW_DEG). It
walks at NAV_SPEED, turns in place when it faces more than TURN_IN_PLACE_DEG off, and checks blind
mode's obstacle rule (vision.path_blocked) on every tick: anything close ahead and it stands still,
and gives up after OBSTACLE_WAIT_S. It stops (and says why) when GPS is lost or too rough, when it
is more than OFF_ROUTE_M off the route, at the step's time limit, and on stop or the e-stop.

Where it is. GPS fixes come from an NMEA source the robot server reads (start_gps: a USB receiver
such as a VK-162 at /dev/ttyACM0, or an iPhone running GPS2IP at tcp://<phone>:<port>; set
PUPPER_GPS), or from POST /gps (a phone page, or by hand). Consumer GPS is good to a few metres in
the open, so Pupper keeps to the route's line, not to the sidewalk's edge: the person and the
obstacle rule do that. Collapse watch is held off while a step is walked (people sit and lie on
lawns).

Keys and settings, all outside the repo: the Google Maps Platform key (Routes API enabled, billing
on) in ~/.config/gemini-pupper/maps_api_key or $GOOGLE_MAPS_API_KEY; the compass's north in
~/.config/gemini-pupper/heading.json ({"north_yaw_deg": -44}).
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import collapse_watch
import vision
from blind_mode import GREEN, ORANGE, announce
from part3_follow import prepare_to_move
from robot_api import FELL_MESSAGE, LLM_CMD_RATE, LOCOMOTION, LOCOMOTION_CONTROLLER, Result, Robot, with_note
from tool_registry import Param, tool

log = logging.getLogger("navigation")

CONFIG = Path.home() / ".config" / "gemini-pupper"

# The compass: the IMU's rotation vector is magnetometer-fused, so its yaw points the same way each
# time. Measured on the robot (robot/imu_heading.py, 2026-11-30, against an iPhone compass, lying and
# standing): yaw -44 deg faces north, a clockwise turn lowers the yaw, and every direction was within
# about 10 deg. heading.json overrides it.
NORTH_YAW_DEG = -44.0
HEADING_FRESH_S = 1.0  # an IMU reading older than this is no compass

# GPS
# GPS2IP Lite on an iPhone sends a new fix only every 5-6 s (and repeats the old one in between: the
# reader counts a fix only when its NMEA time changes), so a fix up to 8 s old still counts.
GPS_STALE_S = 8.0  # a fix older than this: stand still and wait for a new one
GPS_LOST_S = 20.0  # ... this long without one: stop the step
MAX_ACC_M = 15.0  # a fix rougher than this (its accuracy radius): stand still and wait
ROUGH_WAIT_S = 15.0  # ... this long with only rough fixes: stop the step
START_ACC_M = 20.0  # navigate needs a fix at least this good to ask for a route

# The walk
NAV_SPEED = 0.4  # m/s, the default walking speed
LOOKAHEAD_M = 6.0  # pure pursuit aims this far along the line (more than GPS's few metres of noise)
ARRIVE_M = 5.0  # within this of a step's end (about GPS's accuracy): the step is done
OFF_ROUTE_M = 20.0  # farther than this from the step's line: stop
TURN_IN_PLACE_DEG = 35.0  # facing farther off than this: turn in place first
STEER_GAIN = 1.5  # deg/s of turn per degree off, while walking
MAX_STEER_DEG_S = 30.0  # the sharpest curve while walking
OBSTACLE_WAIT_S = 10.0  # something close ahead this long (not someone walking past): stop
CHECKPOINT_M = 150.0  # a long step stops this often so the person can check in
STEP_MAX_S = 600.0  # no step job runs longer than this
MAX_ROUTE_M = 2000.0  # a route longer than this is refused (probably the wrong place)

R_EARTH = 6371000.0

GPS: dict = {"lat": None, "lon": None, "acc_m": None, "time": 0.0, "source": ""}
GPS_SOURCE: dict = {"source": "", "state": "off", "error": ""}
ROUTE: dict = {}  # the route being walked: destination, steps, index, origin, id ({} when none)
_route_ids = 0


# ============================================================ what the robot does: where it is
def update_gps(lat: float, lon: float, acc_m: float | None, source: str, now: float | None = None) -> bool:
    """A new GPS fix (from the NMEA reader or POST /gps). ``now`` is on the robot's clock
    (time.monotonic, the same as robot.now()). False if the fix makes no sense."""
    try:
        lat, lon = float(lat), float(lon)
        acc = None if acc_m is None else max(0.0, float(acc_m))
    except (TypeError, ValueError):
        return False
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0) or (lat == 0.0 and lon == 0.0):
        return False
    GPS.update(lat=lat, lon=lon, acc_m=acc, time=time.monotonic() if now is None else now, source=str(source)[:20])
    return True


def gps_fix(robot: Robot) -> tuple[dict | None, str]:
    """The latest fix if it is fresh, else None and why not."""
    if GPS["lat"] is None:
        src = GPS_SOURCE["source"] or "none"
        return None, (f"I have no GPS position (source: {src}, {GPS_SOURCE['state']}"
                      + (f": {GPS_SOURCE['error']}" if GPS_SOURCE["error"] else "") + "). GPS needs open sky")
    age = robot.now() - GPS["time"]
    if age > GPS_STALE_S:
        return None, f"my last GPS position is {age:.0f} s old"
    return dict(GPS), ""


def north_yaw() -> float:
    try:
        return float(json.loads((CONFIG / "heading.json").read_text())["north_yaw_deg"])
    except (OSError, ValueError, KeyError, TypeError):
        return NORTH_YAW_DEG


def heading_deg(robot: Robot) -> float | None:
    """The way Pupper faces, as a compass reads it: 0 north, 90 east. None without a fresh IMU reading."""
    yaw = getattr(robot, "yaw_deg", None)
    if yaw is None or robot.now() - getattr(robot, "yaw_time", 0.0) > HEADING_FRESH_S:
        return None
    return (north_yaw() - yaw) % 360.0  # the IMU's yaw is counter-clockwise; a compass turns clockwise


def compass_word(deg: float) -> str:
    return ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"][int((deg + 22.5) % 360 // 45)]


# ---- geometry: a flat map around the route's start (fine over a few kilometres)
def to_xy(lat: float, lon: float, origin: tuple[float, float]) -> tuple[float, float]:
    """Metres east and north of ``origin``."""
    lat0, lon0 = origin
    return (math.radians(lon - lon0) * math.cos(math.radians(lat0)) * R_EARTH, math.radians(lat - lat0) * R_EARTH)


def bearing_to(dx: float, dy: float) -> float:
    """Compass bearing of a vector east dx, north dy."""
    return math.degrees(math.atan2(dx, dy)) % 360.0


def wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


class Line:
    """A step's polyline in metres, with the distance along it."""

    def __init__(self, pts: list[tuple[float, float]]) -> None:
        self.pts = pts if len(pts) >= 2 else pts * 2
        self.cum = [0.0]
        for (x0, y0), (x1, y1) in zip(self.pts, self.pts[1:]):
            self.cum.append(self.cum[-1] + math.hypot(x1 - x0, y1 - y0))
        self.length = self.cum[-1]

    def project(self, x: float, y: float) -> tuple[float, float]:
        """(distance along the line of the nearest point on it, distance from the line)."""
        best = (0.0, float("inf"))
        for i, ((x0, y0), (x1, y1)) in enumerate(zip(self.pts, self.pts[1:])):
            dx, dy = x1 - x0, y1 - y0
            seg = dx * dx + dy * dy
            t = 0.0 if seg == 0 else max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / seg))
            off = math.hypot(x - (x0 + t * dx), y - (y0 + t * dy))
            if off < best[1]:
                best = (self.cum[i] + t * math.sqrt(seg), off)
        return best

    def point_at(self, s: float) -> tuple[float, float]:
        s = max(0.0, min(self.length, s))
        for i in range(len(self.pts) - 1):
            if s <= self.cum[i + 1] or i == len(self.pts) - 2:
                span = self.cum[i + 1] - self.cum[i]
                t = 0.0 if span == 0 else (s - self.cum[i]) / span
                (x0, y0), (x1, y1) = self.pts[i], self.pts[i + 1]
                return x0 + t * (x1 - x0), y0 + t * (y1 - y0)
        return self.pts[-1]


# ============================================================ what the robot does: the route
def maps_key() -> str | None:
    key = os.environ.get("GOOGLE_MAPS_API_KEY", "").strip()
    if key:
        return key
    try:
        return (CONFIG / "maps_api_key").read_text().strip() or None
    except OSError:
        return None


def decode_polyline(text: str) -> list[tuple[float, float]]:
    """Google's encoded polyline -> [(lat, lon), ...]."""
    pts, i, lat, lon = [], 0, 0, 0
    while i < len(text):
        for which in (0, 1):
            shift = result = 0
            while True:
                b = ord(text[i]) - 63
                i += 1
                result |= (b & 0x1F) << shift
                shift += 5
                if b < 0x20:
                    break
            delta = ~(result >> 1) if result & 1 else result >> 1
            if which == 0:
                lat += delta
            else:
                lon += delta
        pts.append((lat / 1e5, lon / 1e5))
    return pts


ROUTES_URL = "https://routes.googleapis.com/directions/v2:computeRoutes"
ROUTES_FIELDS = ("routes.distanceMeters,routes.duration,routes.legs.steps.distanceMeters,"
                 "routes.legs.steps.polyline.encodedPolyline,routes.legs.steps.navigationInstruction")


def google_route(key: str, lat: float, lon: float, destination: str) -> dict:
    """Ask the Routes API for a walking route. {"distance_m", "duration_s", "steps": [{"instruction",
    "maneuver", "distance_m", "points"}]}. Raises ValueError with a reason Gemini can say."""
    body = {"origin": {"location": {"latLng": {"latitude": lat, "longitude": lon}}},
            "destination": {"address": destination}, "travelMode": "WALK", "languageCode": "en-US", "units": "METRIC"}
    req = urllib.request.Request(ROUTES_URL, data=json.dumps(body).encode(), method="POST", headers={
        "Content-Type": "application/json", "X-Goog-Api-Key": key, "X-Goog-FieldMask": ROUTES_FIELDS})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        try:
            why = json.loads(e.read().decode()).get("error", {}).get("message", "")
        except ValueError:
            why = ""
        raise ValueError(f"Google's Routes API said {e.code}: {why or e.reason}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise ValueError(f"couldn't reach Google's Routes API ({e}); is there internet?") from e
    routes = data.get("routes") or []
    if not routes:
        raise ValueError(f"Google found no walking route to '{destination}'")
    route = routes[0]
    steps = []
    for leg in route.get("legs", []):
        for st in leg.get("steps", []):
            nav = st.get("navigationInstruction", {})
            pts = decode_polyline(st.get("polyline", {}).get("encodedPolyline", ""))
            if len(pts) >= 2:
                words = ". ".join(p.strip() for p in str(nav.get("instructions", "")).splitlines() if p.strip())
                steps.append({"instruction": words or "Continue",
                              "maneuver": nav.get("maneuver", ""), "distance_m": float(st.get("distanceMeters", 0)),
                              "points": pts})
    if not steps:
        raise ValueError(f"Google's route to '{destination}' had no steps")
    dur = str(route.get("duration", "0s")).rstrip("s")
    return {"distance_m": float(route.get("distanceMeters", sum(s["distance_m"] for s in steps))),
            "duration_s": float(dur) if dur.replace(".", "", 1).isdigit() else 0.0, "steps": steps}


FETCH_ROUTE = google_route  # the desk tests put a fake here


STAIRS_WORDS = ("stairs", "staircase", "steps", "escalator")  # Google's WALK routes can't avoid them


def has_stairs(step: dict) -> bool:
    words = step["instruction"].lower()
    return any(w in words for w in STAIRS_WORDS)


def step_line(i: int) -> Line:
    return Line([to_xy(la, lo, ROUTE["origin"]) for la, lo in ROUTE["steps"][i]["points"]])


def say_distance(m: float) -> str:
    return f"{m:.0f} m" if m < 1000 else f"{m / 1000:.1f} km"


def step_words(i: int) -> str:
    st = ROUTE["steps"][i]
    return f"step {i + 1} of {len(ROUTE['steps'])}: {st['instruction']} ({say_distance(st['distance_m'])})"


def where_now(robot: Robot) -> tuple[tuple[float, float] | None, float | None, str]:
    """(position in route metres, heading, why not) for the checks before a step."""
    fix, why = gps_fix(robot)
    if fix is None:
        return None, None, why
    if fix["acc_m"] is not None and fix["acc_m"] > START_ACC_M:
        return None, None, f"my GPS is too rough right now (about {fix['acc_m']:.0f} m; I need {START_ACC_M:.0f} m or better)"
    head = heading_deg(robot)
    if head is None:
        return None, None, "my compass (the IMU) isn't reporting; is the robot stack running?"
    origin = ROUTE["origin"] if ROUTE else (fix["lat"], fix["lon"])
    return to_xy(fix["lat"], fix["lon"], origin), head, ""


# ============================================================ what the robot does: walking one step
async def walk_step(robot: Robot) -> Result:
    """Queue a walk along the route's current step (ROUTE["index"]), to its end or the next checkpoint."""
    if not ROUTE:
        return Result(False, "there is no route; ask where to go and call navigate")
    i, route_id = ROUTE["index"], ROUTE["id"]
    if robot.fallen:
        return Result(False, FELL_MESSAGE)
    if has_stairs(ROUTE["steps"][i]):
        return Result(False, f"{step_words(i)}: that takes stairs, and I can't climb stairs. The person can carry me"
                             " to the end of it and then say skip, or ask for another route")
    if not vision.eyes_alive():
        return Result(False, "my eyes service is not running (vision/eyes.py), so I can't see obstacles; I won't walk a"
                             " route blind. Start it and ask again")
    pos, head, why = where_now(robot)
    if pos is None:
        return Result(False, f"can't walk the route: {why}")
    speeds = robot.speeds()
    limits = speeds.limits
    speed = max(limits.vx_min, min(NAV_SPEED, limits.vx_max))
    note = await prepare_to_move(robot)
    vision.wake()
    state = robot.state_after_queue
    walker = robot.walking_controller(state)
    then = state if walker != LOCOMOTION_CONTROLLER else LOCOMOTION
    line = step_line(i)
    start_s, _ = line.project(*pos)
    to_go = max(0.0, line.length - start_s)
    max_s = min(STEP_MAX_S, min(to_go, CHECKPOINT_M) / speed * 2.5 + 60.0)
    last_step = i == len(ROUTE["steps"]) - 1

    def still_ours() -> bool:
        return bool(ROUTE) and ROUTE.get("id") == route_id and ROUTE.get("index") == i

    def done(ok: bool, text: str, for_gemini: str, big: str = "", color: str = GREEN) -> Result:
        robot.send_speed(0, 0, 0)
        if ROUTE:  # (arriving clears the route: don't put a key back in it)
            ROUTE["walking"] = False
        announce("nav", text, f"[navigation, not the person speaking] {for_gemini}", big, text[:120], color)
        return Result(ok, text)

    async def job() -> Result:
        try:
            return await walk()
        finally:  # stop (which cancels the job) or a fall: the route stays, standing, for continue
            if still_ours():
                ROUTE["walking"] = False

    async def walk() -> Result:
        if robot.fallen:
            return Result(False, FELL_MESSAGE)
        res = await robot.switch_to(walker)
        if not res.ok:
            return res
        ROUTE["walking"] = True
        start = robot.now()
        walked = 0.0
        rough_since = blocked_since = None
        while robot.now() - start < max_s:
            if robot.fallen:
                robot.send_speed(0, 0, 0)
                return Result(False, FELL_MESSAGE)
            if not still_ours():
                robot.send_speed(0, 0, 0)
                return Result(False, "the route was ended")
            collapse_watch.hold_off(robot, 3.0)  # someone lying on a lawn is not an emergency here
            vx = wz = 0.0
            fix = GPS if GPS["lat"] is not None else None
            age = robot.now() - GPS["time"] if fix else float("inf")
            head = heading_deg(robot)
            if age > GPS_LOST_S:
                return done(False, f"stopped: lost GPS for {GPS_LOST_S:.0f} s", "You stopped walking because your GPS"
                            " position was lost. Tell the person in one short sentence; when it is back they can say continue.",
                            "GPS LOST", ORANGE)
            if head is None:
                return done(False, "stopped: my compass stopped reporting", "You stopped walking: your compass (IMU)"
                            " stopped reporting. Tell the person in one short sentence.", "NO COMPASS", ORANGE)
            rough = fix["acc_m"] is not None and fix["acc_m"] > MAX_ACC_M
            if age > GPS_STALE_S:  # waiting for a new fix (GPS_LOST_S above ends it)
                pass
            elif rough:
                rough_since = robot.now() if rough_since is None else rough_since
                if robot.now() - rough_since > ROUGH_WAIT_S:
                    acc = f"about {fix['acc_m']:.0f} m" if fix["acc_m"] is not None else "unknown"
                    return done(False, f"stopped: my GPS has been too rough for {ROUGH_WAIT_S:.0f} s ({acc})",
                                "You stopped walking because your GPS is too rough here (buildings or trees block the"
                                " sky). Tell the person in one short sentence; they can say continue to try again.",
                                "GPS WEAK", ORANGE)
            else:
                rough_since = None
                x, y = to_xy(fix["lat"], fix["lon"], ROUTE["origin"])
                s, off = line.project(x, y)
                if off > OFF_ROUTE_M:
                    return done(False, f"stopped: I am about {off:.0f} m off the route", "You stopped walking: you"
                                f" are about {off:.0f} m off the route. Tell the person in one short sentence, and that"
                                " they can ask you to navigate there again for a new route.", "OFF ROUTE", ORANGE)
                if line.length - s <= ARRIVE_M or math.hypot(x - line.pts[-1][0], y - line.pts[-1][1]) <= ARRIVE_M:
                    return step_done(robot, i, done)
                if walked >= CHECKPOINT_M:
                    left = line.length - s
                    return done(True, f"checkpoint: {say_distance(left)} more on {ROUTE['steps'][i]['instruction']}",
                                f"You walked {walked:.0f} m and stopped to check in: {say_distance(left)} more on this"
                                f" step ({ROUTE['steps'][i]['instruction']}). Tell the person in one short sentence and"
                                " that you will go on when they say continue.", "CHECK IN")
                tx, ty = line.point_at(s + LOOKAHEAD_M)
                err = wrap(bearing_to(tx - x, ty - y) - head)  # + : the line is to the right
                if abs(err) > TURN_IN_PLACE_DEG:
                    wz = -math.copysign(speeds.turn, err)  # a right turn is a negative wz
                else:
                    vx = speed
                    wz = max(-MAX_STEER_DEG_S, min(MAX_STEER_DEG_S, -STEER_GAIN * err))
            if vx:
                blocked = vision.path_blocked(vx, 0.0)
                if blocked:
                    vx = wz = 0.0
                    blocked_since = robot.now() if blocked_since is None else blocked_since
                    if robot.now() - blocked_since > OBSTACLE_WAIT_S:
                        return done(False, f"stopped: {blocked}", "You stopped walking because something has been in"
                                    f" your way for {OBSTACLE_WAIT_S:.0f} s ({blocked}). Tell the person in one short"
                                    " sentence; they can move it or guide you around and say continue.", "BLOCKED", ORANGE)
                else:
                    blocked_since = None
            robot.send_speed(vx, 0.0, wz)
            walked += vx / LLM_CMD_RATE
            await robot.sleep(1.0 / LLM_CMD_RATE)
        return done(False, f"stopped: this step took longer than {max_s:.0f} s", "You stopped walking: the step took"
                    " too long. Tell the person in one short sentence; they can say continue.", "STOPPED", ORANGE)

    left = f"{say_distance(to_go)} to the end of this step" + ("" if to_go <= CHECKPOINT_M else
                                                                f", stopping to check in every {CHECKPOINT_M:.0f} m")
    intro = (f"Walking {step_words(i)}; {left}, at {speed:g} m/s. I stop at the end of it"
             + (" (that is the destination)" if last_step else " and wait for the person to say continue")
             + ", and for anything in my way. You will be told how it went.")
    return with_note(f"{note} {intro}", await robot.queue(f"navigate step {i + 1}", job, max_s, then=then))


def step_done(robot: Robot, i: int, done) -> Result:
    """The end of step i: on to the next one (it waits for "continue"), or arrived."""
    ROUTE["index"] = i + 1
    if ROUTE["index"] >= len(ROUTE["steps"]):
        dest = ROUTE["destination"]
        ROUTE.clear()
        return done(True, f"arrived at {dest}", f"You arrived at {dest}. Tell the person in one short sentence.",
                    "ARRIVED")
    nxt = ROUTE["steps"][ROUTE["index"]]
    return done(True, f"step {i + 1} done; next: {nxt['instruction']}",
                f"You finished step {i + 1} and stopped. Next, {step_words(ROUTE['index'])}. Tell the person the next"
                " instruction in one short sentence, and that you will go when they say continue. If it crosses a"
                " street, tell them to check that it is safe first: you can't see traffic."
                + (" It takes stairs, which you can't climb: ask them to carry you to the end of it and say skip."
                   if has_stairs(nxt) else ""),
                nxt["maneuver"].replace("_", " ") or "NEXT")


# ============================================================ what the robot does: the tools
async def navigate(robot: Robot, destination: str) -> Result:
    global _route_ids
    dest = " ".join(str(destination or "").split()).strip(".!? ")
    if not dest:
        return Result(False, "where to? e.g. navigate(destination='Green Library, Stanford')")
    key = maps_key()
    if not key:
        return Result(False, "I have no Google Maps key (~/.config/gemini-pupper/maps_api_key, with the Routes API"
                             " enabled), so I can't get directions")
    if ROUTE.get("walking"):
        return Result(False, f"I'm walking the route to {ROUTE['destination']}; call stop first, then navigate again")
    ROUTE.clear()  # a new destination replaces the old route
    pos, head, why = where_now(robot)
    if pos is None:
        return Result(False, f"can't navigate: {why}")
    fix = dict(GPS)
    try:
        route = await asyncio.to_thread(FETCH_ROUTE, key, fix["lat"], fix["lon"], dest)
    except ValueError as e:
        return Result(False, f"couldn't get a route to {dest}: {e}")
    if route["distance_m"] > MAX_ROUTE_M:
        return Result(False, f"the route Google found to '{dest}' is {say_distance(route['distance_m'])}, more than I"
                             f" walk ({say_distance(MAX_ROUTE_M)}). Is that the right place? Ask for a nearer or more"
                             " exact name")
    _route_ids += 1
    ROUTE.update(destination=dest, steps=route["steps"], index=0, id=_route_ids, walking=False,
                 origin=(fix["lat"], fix["lon"]), distance_m=route["distance_m"], duration_s=route["duration_s"])
    log.info("route to %s: %.0f m, %d steps", dest, route["distance_m"], len(route["steps"]))
    mins = route["duration_s"] / 60.0
    stairs = [str(k + 1) for k, st in enumerate(route["steps"]) if has_stairs(st)]
    head_line = (f"Route to {dest}: {say_distance(route['distance_m'])}, about {mins:.0f} minutes at a person's walking"
                 f" pace (I walk slower), in {len(route['steps'])} steps. I face {compass_word(head)}."
                 + (f" Step {', '.join(stairs)} takes stairs, which I can't climb: someone will have to carry me there."
                    if stairs else ""))
    res = await walk_step(robot)
    if not res.ok:
        return Result(False, f"{head_line} But {res.message}")
    return with_note(head_line, res)


async def navigation(robot: Robot, action: str) -> Result:
    if action == "stop":
        if not ROUTE:
            return Result(True, "there was no route to stop")
        dest = ROUTE["destination"]
        walking = ROUTE.get("walking")
        ROUTE.clear()
        if walking:
            robot.send_speed(0, 0, 0)
        return Result(True, f"route to {dest} ended" + ("; I stopped walking" if walking else ""))
    if not ROUTE:
        return Result(False, "there is no route; ask where to go and call navigate")
    if action == "status":
        fix, why = gps_fix(robot)
        head = heading_deg(robot)
        i = ROUTE["index"]
        parts = [f"going to {ROUTE['destination']}, {step_words(i)}"]
        if fix is not None:
            x, y = to_xy(fix["lat"], fix["lon"], ROUTE["origin"])
            s, off = step_line(i).project(x, y)
            rest = sum(st["distance_m"] for st in ROUTE["steps"][i + 1:])
            parts.append(f"{say_distance(max(0.0, step_line(i).length - s))} left on this step, about"
                         f" {say_distance(max(0.0, step_line(i).length - s) + rest)} to go; {off:.0f} m from the route line"
                         + (f"; GPS good to about {fix['acc_m']:.0f} m" if fix["acc_m"] is not None else ""))
        else:
            parts.append(why)
        if head is not None:
            parts.append(f"facing {compass_word(head)} ({head:.0f} deg)")
        parts.append("walking now" if ROUTE.get("walking") else "standing, waiting for continue")
        return Result(True, "; ".join(parts))
    if action == "continue":
        if ROUTE.get("walking"):
            return Result(True, f"already walking {step_words(ROUTE['index'])}; you will be told when it ends")
        return await walk_step(robot)
    if action == "skip":
        if ROUTE.get("walking"):
            return Result(False, f"I'm walking {step_words(ROUTE['index'])}; call stop first")
        i = ROUTE["index"]
        ROUTE["index"] = i + 1
        if ROUTE["index"] >= len(ROUTE["steps"]):
            dest = ROUTE["destination"]
            ROUTE.clear()
            return Result(True, f"skipped the last step: that was the end of the route to {dest}")
        return Result(True, f"skipped step {i + 1}. Next, {step_words(ROUTE['index'])}. Tell the person, and walk it"
                            " when they say continue")
    return Result(False, f"unknown action '{action}'; it is one of continue, skip, status, stop")


def gps_state(robot: Robot) -> dict:
    """GET /gps: the fix, the compass and the route, for debugging."""
    fix = dict(GPS)
    fix["age_s"] = round(robot.now() - GPS["time"], 1) if GPS["lat"] is not None else None
    head = heading_deg(robot)
    route = {k: v for k, v in ROUTE.items() if k != "steps"}
    if ROUTE:
        route["steps"] = [{k: v for k, v in st.items() if k != "points"} for st in ROUTE["steps"]]
    return {"gps": fix, "source": dict(GPS_SOURCE), "heading_deg": None if head is None else round(head, 1),
            "north_yaw_deg": north_yaw(), "route": route}


# ============================================================ GPS from NMEA (a USB receiver, or GPS2IP)
def nmea_checksum_ok(line: str) -> bool:
    if not line.startswith("$") or "*" not in line:
        return False
    body, _, cs = line[1:].partition("*")
    calc = 0
    for ch in body:
        calc ^= ord(ch)
    try:
        return calc == int(cs[:2], 16)
    except ValueError:
        return False


def parse_gga(line: str) -> tuple[float, float, float] | None:
    """A $..GGA sentence -> (lat, lon, accuracy m) when it has a fix, else None. The accuracy is a
    rough estimate from the HDOP (about 3 m per unit)."""
    line = line.strip()
    if not nmea_checksum_ok(line) or line[3:6] != "GGA":
        return None
    f = line.split("*")[0].split(",")
    try:
        if len(f) < 9 or f[6] in ("", "0"):
            return None
        lat = int(f[2][:2]) + float(f[2][2:]) / 60.0
        lon = int(f[4][:3]) + float(f[4][3:]) / 60.0
        lat = -lat if f[3] == "S" else lat
        lon = -lon if f[5] == "W" else lon
        acc = max(2.0, 3.0 * float(f[8])) if f[8] else None
    except (ValueError, IndexError):
        return None
    return lat, lon, acc


def _read_lines(source: str):
    """Lines from a serial device path, or from tcp://host:port."""
    if source.startswith("tcp://"):
        host, _, port = source[6:].rpartition(":")
        with socket.create_connection((host, int(port)), timeout=10) as s:
            s.settimeout(10)
            for raw in s.makefile("rb"):
                yield raw.decode("ascii", errors="ignore")
    else:
        with open(source, "rb", buffering=0) as f:
            buf = b""
            while True:
                chunk = f.read(256)
                if not chunk:
                    time.sleep(0.1)
                    continue
                buf += chunk
                while b"\n" in buf:
                    raw, buf = buf.split(b"\n", 1)
                    yield raw.decode("ascii", errors="ignore")


_last_stamp = {"utc": ""}


def take_nmea(line: str) -> bool:
    """One NMEA line from the source: store its fix if it is a GGA with a fix whose time is new. GPS2IP
    repeats the last fix between new ones; counting a repeat as fresh would hide a stale position."""
    fix = parse_gga(line)
    if not fix:
        return False
    stamp = line.split(",")[1]
    if stamp == _last_stamp["utc"]:
        return False
    _last_stamp["utc"] = stamp
    return update_gps(*fix, source="nmea")


def _gps_thread(source: str) -> None:
    while True:
        try:
            GPS_SOURCE.update(state="connecting", error="")
            for line in _read_lines(source):
                GPS_SOURCE["state"] = "reading"
                take_nmea(line)
        except Exception as e:  # unplugged, phone gone, ...: try again
            GPS_SOURCE.update(state="retrying", error=f"{type(e).__name__}: {e}"[:120])
            log.warning("GPS source %s: %s; retrying in 5 s", source, e)
        time.sleep(5.0)


def start_gps() -> str:
    """Start reading NMEA from $PUPPER_GPS (a device path or tcp://host:port; 'off' for none), else
    /dev/ttyACM0 if a receiver is plugged in. The robot server calls this once."""
    source = os.environ.get("PUPPER_GPS", "").strip()
    if source == "off":
        GPS_SOURCE.update(source="", state="off (PUPPER_GPS=off)", error="")
        return "GPS off (PUPPER_GPS=off)"
    if not source and os.path.exists("/dev/ttyACM0"):
        source = "/dev/ttyACM0"
    if not source:
        GPS_SOURCE.update(source="", state="no source", error="no receiver at /dev/ttyACM0 and PUPPER_GPS not set")
        return "no GPS source (plug in a USB receiver, set PUPPER_GPS=tcp://<phone>:<port>, or POST /gps)"
    GPS_SOURCE.update(source=source, state="starting")
    threading.Thread(target=_gps_thread, args=(source,), daemon=True, name="gps").start()
    return f"reading GPS from {source}"


# ============================================================ what Gemini reads
@tool(
    "navigate",
    "Walk the person to a place outdoors, by Google Maps walking directions: 'take me to Green Library',"
    " 'walk me to the bookstore'. Pupper gets a route from where it is (GPS) and walks its first step, then"
    " stops at the end of each step and waits for the person to say continue. You are told how each step went."
    " It needs GPS (outdoors), so not for finding things in a room (that is find).",
    destination=Param("string", "Where to, as you would type it into Google Maps: 'Green Library, Stanford'."),
)
async def navigate_tool(robot: Robot, destination: str) -> Result:
    return await navigate(robot, destination)


@tool(
    "navigation",
    "The route being walked. 'continue': walk the next step, when the person says continue, go on, or next"
    " (only once they say so: they decide when it is safe to turn or cross). 'status': where you are on the"
    " route, how far is left, which way you face. 'skip': go on to the next step without walking this one,"
    " when the person says they carried you past it (stairs) or asks to skip it. 'stop': end the route.",
    action=Param("string", "continue, skip, status or stop.", enum=["continue", "skip", "status", "stop"]),
)
async def navigation_tool(robot: Robot, action: str) -> Result:
    return await navigation(robot, action)
