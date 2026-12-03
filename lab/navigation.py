"""Navigation's senses and maps: where Pupper is, which way it faces, and Google's walking routes.

The navigator itself (the agent that plans and drives, its local planner and its safety rules, and the
navigate / navigation tools) is lab/nav_agent.py; this file is what it builds on:

  GPS       fixes (GGA, or RMC when GGA is off) from an NMEA source the robot server reads (start_gps: by default an
            iPhone running GPS2IP, Pupper on its Personal Hotspot, at PHONE_GPS; PUPPER_GPS picks another, e.g. a USB
            receiver such as a VK-162 at /dev/ttyACM1), or from POST /gps. GPS2IP repeats its last fix between new ones; repeats don't count.
  compass   the IMU's magnetometer-fused yaw (robot.yaw_deg), turned into a compass heading by
            NORTH_YAW_DEG (measured on the robot) or ~/.config/gemini-pupper/heading.json.
  routes    Google's Routes API (travel mode WALK): a list of steps, each an instruction and a line.
            The key: ~/.config/gemini-pupper/maps_api_key or $GOOGLE_MAPS_API_KEY.
  geometry  a flat map in metres around the route's start, and polylines with distance along them.
"""

from __future__ import annotations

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

from robot_api import Robot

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
MAX_ROUTE_M = 2000.0  # a route longer than this is refused (probably the wrong place)

R_EARTH = 6371000.0

# The default GPS source: GPS2IP's TCP server on an iPhone whose Personal Hotspot Pupper is on (an iPhone's
# hotspot is always 172.20.10.1). Not /dev/ttyACM0 any more: on this Pupper that is the haptic leash's board,
# and the GPS reader sat on the leash's port. Not reachable (no hotspot, the app closed): the reader retries
# every 5 s, and GET /gps says "not connected".
PHONE_GPS = "tcp://172.20.10.1:11123"

GPS: dict = {"lat": None, "lon": None, "acc_m": None, "time": 0.0, "source": ""}
GPS_SOURCE: dict = {"source": "", "state": "off", "error": ""}
ROUTE: dict = {}  # the navigator's plan (lab/nav_agent.py): destination, steps, waypoint, origin, ... ({} when none)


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


# North from start-up: Pupper starts facing north, and the robot server takes the IMU's yaw then as north.
# The IMU's yaw is not fixed to north across boots: north read -44 deg on one day and +149 deg after a
# later boot (measured on the robot), so a saved offset sent it the opposite way. calibrate_north sets it;
# PUPPER_NORTH_AT_START=off keeps heading.json / NORTH_YAW_DEG instead.
NORTH: dict = {"yaw": None, "source": "", "at": None}
CALIBRATE_S = 1.0  # average the yaw over this long
CALIBRATE_WAIT_S = 180.0  # at start-up, wait this long for the IMU (the robot stack comes up first)


def north_yaw() -> float:
    if NORTH["yaw"] is not None:
        return NORTH["yaw"]
    try:
        return float(json.loads((CONFIG / "heading.json").read_text())["north_yaw_deg"])
    except (OSError, ValueError, KeyError, TypeError):
        return NORTH_YAW_DEG


def north_source() -> str:
    if NORTH["yaw"] is not None:
        return NORTH["source"]
    return "heading.json" if (CONFIG / "heading.json").exists() else "NORTH_YAW_DEG (not calibrated)"


async def calibrate_north(robot: Robot, why: str = "facing north now") -> float | None:
    """Take the IMU's yaw now (its circular mean over CALIBRATE_S) as north. None without IMU readings."""
    samples, end, last = [], robot.now() + CALIBRATE_S, None
    while robot.now() < end:
        t = getattr(robot, "yaw_time", 0.0)
        yaw = getattr(robot, "yaw_deg", None)
        if yaw is not None and robot.now() - t <= HEADING_FRESH_S and t != last:
            samples.append(yaw)
            last = t
        await robot.sleep(0.05)
    if not samples:
        return None
    s = sum(math.sin(math.radians(a)) for a in samples) / len(samples)
    c = sum(math.cos(math.radians(a)) for a in samples) / len(samples)
    yaw = math.degrees(math.atan2(s, c))
    NORTH.update(yaw=yaw, source=why, at=time.time())
    log.info("compass calibrated: yaw %+.1f deg is north (%s, %d samples)", yaw, why, len(samples))
    return yaw


async def calibrate_north_at_start(robot: Robot) -> str:
    """The robot server runs this once: wait for the IMU, then take the yaw as north (Pupper starts facing north)."""
    if os.environ.get("PUPPER_NORTH_AT_START", "on") == "off":
        return f"compass: north from {north_source()} (PUPPER_NORTH_AT_START=off)"
    start = robot.now()
    while robot.now() - start < CALIBRATE_WAIT_S:
        if getattr(robot, "yaw_deg", None) is not None and robot.now() - getattr(robot, "yaw_time", 0.0) <= HEADING_FRESH_S:
            yaw = await calibrate_north(robot, "facing north at start-up")
            if yaw is not None:
                return f"compass: calibrated at start-up, north is yaw {yaw:+.1f} deg (Pupper must start facing north)"
        await robot.sleep(0.5)
    log.warning("compass: no IMU readings in %.0f s; north stays %s", CALIBRATE_WAIT_S, north_source())
    return f"compass: not calibrated (no IMU readings); north from {north_source()}"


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


PLACES_URL = "https://places.googleapis.com/v1/places:searchText"
PLACES_NEAR_M = 3000.0  # the place lookup prefers results this close to where Pupper is (campus, not a namesake)


def _post_google(url: str, key: str, fields: str, body: dict, api: str) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST", headers={
        "Content-Type": "application/json", "X-Goog-Api-Key": key, "X-Goog-FieldMask": fields})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        try:
            why = json.loads(e.read().decode()).get("error", {}).get("message", "")
        except ValueError:
            why = ""
        raise ValueError(f"Google's {api} said {e.code}: {why or e.reason}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise ValueError(f"couldn't reach Google's {api} ({e}); is there internet?") from e


def find_place(key: str, lat: float, lon: float, name: str) -> dict | None:
    """Google Places text search for a name, preferring places near (lat, lon): {"name", "lat", "lon",
    "address"}, or None if it finds nothing. Campus building names ("Shriram Center", "Huang Engineering Quad")
    that the Routes API can't route to as an address are found this way. Raises ValueError (e.g. the key
    doesn't have the Places API (New) enabled)."""
    data = _post_google(PLACES_URL, key, "places.displayName,places.location,places.formattedAddress",
                        {"textQuery": name, "maxResultCount": 1, "locationBias": {"circle": {
                            "center": {"latitude": lat, "longitude": lon}, "radius": PLACES_NEAR_M}}}, "Places API")
    places = data.get("places") or []
    if not places or "location" not in places[0]:
        return None
    p = places[0]
    return {"name": (p.get("displayName") or {}).get("text", name), "lat": p["location"]["latitude"],
            "lon": p["location"]["longitude"], "address": p.get("formattedAddress", "")}


def _routes(key: str, lat: float, lon: float, destination: dict) -> list:
    body = {"origin": {"location": {"latLng": {"latitude": lat, "longitude": lon}}},
            "destination": destination, "travelMode": "WALK", "languageCode": "en-US", "units": "METRIC"}
    return _post_google(ROUTES_URL, key, ROUTES_FIELDS, body, "Routes API").get("routes") or []


def google_route(key: str, lat: float, lon: float, destination: str) -> dict:
    """Ask the Routes API for a walking route. {"distance_m", "duration_s", "steps": [{"instruction",
    "maneuver", "distance_m", "points"}], "place"?}. A name it can't route to as an address is looked up as a
    place near Pupper first (find_place), then routed to by its position ("place" says what was found).
    Raises ValueError with a reason Gemini can say."""
    place = None
    try:
        routes = _routes(key, lat, lon, {"address": destination})
    except ValueError:
        routes = []
    if not routes:
        try:
            place = find_place(key, lat, lon, destination)
        except ValueError as e:
            raise ValueError(f"Google found no walking route to '{destination}' as an address, and the place lookup"
                             f" failed ({e})") from e
        if place is None:
            raise ValueError(f"Google found no walking route to '{destination}', and no place by that name nearby")
        routes = _routes(key, lat, lon, {"location": {"latLng": {"latitude": place["lat"], "longitude": place["lon"]}}})
        if not routes:
            raise ValueError(f"Google found {place['name']} but no walking route to it")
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
    out = {"distance_m": float(route.get("distanceMeters", sum(s["distance_m"] for s in steps))),
           "duration_s": float(dur) if dur.replace(".", "", 1).isdigit() else 0.0, "steps": steps}
    if place is not None:
        out["place"] = place
    return out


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


def gps_status(robot: Robot) -> dict:
    """Is Pupper getting GPS, in a word and a line (the app's Settings shows these).
    state: 'fix' (a fresh position), 'no_fix' (the source is connected but has no fresh position),
    'not_connected' (the source can't be reached) or 'off'."""
    src, st = GPS_SOURCE["source"], GPS_SOURCE["state"]
    if not src:
        return {"state": "off", "text": "GPS is off" + (f" ({st})" if st and st != "off" else "")}
    age = robot.now() - GPS["time"] if GPS["lat"] is not None else None
    if age is not None and age <= GPS_STALE_S:
        acc = f", accurate to about {GPS['acc_m']:.0f} m" if GPS["acc_m"] is not None else ""
        return {"state": "fix", "text": f"Connected to {src}: position {age:.0f} s old{acc}"}
    if st == "reading":
        last = f"last position {age:.0f} s ago" if age is not None else "no position yet"
        return {"state": "no_fix", "text": f"Connected to {src}, but no fresh position ({last}). Needs open sky"}
    err = f": {GPS_SOURCE['error']}" if GPS_SOURCE["error"] else ""
    hint = (" Is Pupper on the iPhone's hotspot, with GPS2IP open (TCP server on, screen on)?"
            if src == PHONE_GPS else "")
    return {"state": "not_connected", "text": f"Not connected to {src} ({st}{err}).{hint}"}


def gps_state(robot: Robot) -> dict:
    """GET /gps: the fix, the compass and the route, for debugging."""
    fix = dict(GPS)
    fix["age_s"] = round(robot.now() - GPS["time"], 1) if GPS["lat"] is not None else None
    head = heading_deg(robot)
    route = {k: v for k, v in ROUTE.items() if k != "steps"}
    if ROUTE:
        route["steps"] = [{k: v for k, v in st.items() if k != "points"} for st in ROUTE["steps"]]
    return {"gps": fix, "source": dict(GPS_SOURCE), "status": gps_status(robot), "heading_deg": None if head is None else round(head, 1),
            "north_yaw_deg": north_yaw(), "north_source": north_source(), "route": route}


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


def parse_rmc(line: str) -> tuple[float, float, None] | None:
    """A $..RMC sentence -> (lat, lon, None) when its status is A (a valid fix), else None. RMC has no
    accuracy figure, so it is unknown (None). GPS2IP can be set to send only RMC."""
    line = line.strip()
    if not nmea_checksum_ok(line) or line[3:6] != "RMC":
        return None
    f = line.split("*")[0].split(",")
    try:
        if len(f) < 7 or f[2] != "A":
            return None
        lat = int(f[3][:2]) + float(f[3][2:]) / 60.0
        lon = int(f[5][:3]) + float(f[5][3:]) / 60.0
        lat = -lat if f[4] == "S" else lat
        lon = -lon if f[6] == "W" else lon
    except (ValueError, IndexError):
        return None
    return lat, lon, None


GGA_PREFERRED_S = 5.0  # a GGA in the last this long: RMC lines are ignored (GGA carries the accuracy)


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


_last_stamp = {"utc": "", "gga_at": -1e9}


def take_nmea(line: str, now: float | None = None) -> bool:
    """One NMEA line from the source: store its fix if it is a GGA (position and accuracy) or, when no GGA
    has come lately, an RMC (position only: GPS2IP can be set to send only RMC), and its time is new.
    GPS2IP repeats the last fix between new ones; counting a repeat as fresh would hide a stale position."""
    now = time.monotonic() if now is None else now
    fix = parse_gga(line)
    if fix:
        _last_stamp["gga_at"] = now
    else:
        fix = parse_rmc(line)
        if not fix or now - _last_stamp["gga_at"] < GGA_PREFERRED_S:
            return False
    stamp = line.split(",")[1]
    if stamp == _last_stamp["utc"]:
        return False
    _last_stamp["utc"] = stamp
    return update_gps(*fix, source="nmea", now=now)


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


def gps_source() -> str:
    """Where start_gps reads from: $PUPPER_GPS (a device path, tcp://host:port, or 'off'), else the phone."""
    return os.environ.get("PUPPER_GPS", "").strip() or PHONE_GPS


def start_gps() -> str:
    """Start reading NMEA from gps_source() in the background. The robot server calls this once."""
    source = gps_source()
    if source == "off":
        GPS_SOURCE.update(source="", state="off (PUPPER_GPS=off)", error="")
        return "GPS off (PUPPER_GPS=off)"
    GPS_SOURCE.update(source=source, state="starting")
    threading.Thread(target=_gps_thread, args=(source,), daemon=True, name="gps").start()
    return f"reading GPS from {source}"
