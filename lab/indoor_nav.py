"""Indoor routes: Pupper learns the way to a place inside a building once, then walks (or leads) a person there,
through rooms and hallways, asking for each closed door to be opened.

Teach and repeat, not a map:

  teach_route(start, name)   "let me show you the way to the bathroom". Pupper starts recording where it walks (its
                             odometry, which counts follow mode and the gamepad too); the person calls follow (or walks
                             it), and at each door says "this is a door" (teach_route door) and at the end "we're here"
                             (teach_route end). The route is saved (PUPPER_ROUTES_FILE): its points relative to where it
                             started and the way it faced, the doors among them.
  go_to_place(place)         "walk me to the bathroom", from where the route was taught, facing the same way. It walks
                             the route's points with navigation's local planner and supervisor (lab/nav_agent.py's
                             drive: curving around people and things, never walking blind), at guide mode's pace and
                             room for the person on the handle (lead=true, the default), saying each turn and buzzing
                             the leash. At each door: it stops short of it, faces through it, and if the depth sense
                             sees it closed, says "Hey! I'm currently at a door, can you open it for me? Tell me when
                             it is open." It waits (asking again now and then); when the person says it is open (door
                             action open) or the depth sense sees the doorway open, it checks the doorway itself,
                             goes through slowly with the door frame's narrower room, and carries on.
  door(action)               "it's open" while Pupper waits at a door; "status" says what it is doing.

Where: dead reckoning drifts, about a metre over a room and more over a long walk. So it follows the taught path
rather than each corner (PathTracker: the point LOOKAHEAD_M on along it, a corner passed once it is behind), skips on
once when stuck, and each door it goes through puts it back where the route says it is, side to side (a doorway is a
narrow, known place). Never stairs, never an elevator.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from pathlib import Path

import blind_mode as blind
import deaf_mode as deaf
import guide_mode
import nav_agent
import vision
from part3_follow import prepare_to_move
from robot_api import FELL_MESSAGE, LLM_CMD_RATE, LOCOMOTION, LOCOMOTION_CONTROLLER, Result, Robot, with_note
from tool_registry import Param, tool

log = logging.getLogger("nav")

ROUTES_FILE = Path(os.environ.get("PUPPER_ROUTES_FILE", str(Path.home() / ".config" / "gemini-pupper" / "routes.json")))
SIMPLIFY_M = 0.3  # a taught walk is kept as the corners that matter: points off a straight line by more than this
MIN_ROUTE_M = 1.0
END_TOL_M = 0.5  # the end of the route is reached this close
DOOR_TOL_M = 0.3  # ... and the place before a door this close (0.5 m to the side, and the doorway was missed)
LOOKAHEAD_M = 1.0  # it steers for the point this far ahead along the taught path (not for each corner in turn:
#                    a corner the odometry put inside a wall or a desk could never be reached, and the walk ended)
PROJECT_BACK_M, PROJECT_AHEAD_M = 0.5, 3.0  # where along the path it is: searched this far back and ahead of the last
SKIP_AFTER_M = 1.0  # stuck: skip on to the next corner, once; again only after this much progress since the last skip
LEAD_SPEED = guide_mode.SPEED_LEVELS[-1]  # m/s with a person on the handle
ALONE_SPEED = 0.4
MIN_WALK = guide_mode.SPEED_LEVELS[0]  # the walking policy barely steps slower than this (drive's min_walk)
# Room to walk, indoors: a direction open at least CLEAR_M, its neighbouring strips at least SIDE_M. Guide mode's (1.2 m,
# 0.8 m: room for the person in the open) refused most hallways and every gap between furniture, so the walk turned in
# place to look and ended "not getting closer". The person is behind Pupper, on the handle, where Pupper has been.
LEAD_CLEAR_M, LEAD_SIDE_M = 0.9, 0.4
ALONE_CLEAR_M, ALONE_SIDE_M = 0.8, 0.35
STOP_MARGIN_M = 0.45  # drive's speed reaches 0 with this much clear ahead (outdoors 0.6): indoors at <= 0.4 m/s
# The doorway: about 0.8-0.9 m wide. The door frame gets less room than the open, and goes slower.
DOOR_CLEAR_M = 0.9
DOOR_SIDE_M = 0.2
DOOR_SPEED = 0.2
DOOR_SHIFT_M = 0.8  # taught following, Pupper is about a metre behind the person: "we're at a door" is said with
#                     Pupper still short of it. The door is put this much further along the walked path (around the
#                     corner, for a door off a hallway that the person turned into).
DOOR_NEAR_M = 1.1  # stop this far from a closed door (a door that opens toward Pupper swings about 0.9 m)
DOOR_BEFORE_M = DOOR_NEAR_M + 0.3  # walk the path to this far before the door, face through it, then:
DOOR_SEEK_M = 2.5  # ... walk up slowly until something is DOOR_NEAR_M ahead (a closed door), or this far (open)
DOOR_THROUGH_M = 1.2  # ... and through it this far past the door, slowly, before the open pace again
DOOR_OPEN_M = DOOR_NEAR_M + 0.6  # straight ahead open this far (standing DOOR_NEAR_M from it): the door is open
DOOR_PARTLY_M = DOOR_NEAR_M + 0.3  # ... this far, once the person said it is open: open enough (it swung away)
DOOR_OPEN_HOLD_S = 1.5  # ... for this long (one frame isn't it)
DOOR_CHECK_S = 2.0  # "it's open": the depth sense has this long to see it open too, before it asks once more
DOOR_ASK_AGAIN_S = 30.0
DOOR_WAIT_S = 180.0
RELOCATE_MAX_M = 1.5  # through a door, the position is put back where the route says, if it was at most this off
TURN_SAY_DEG = 50.0  # a corner sharper than this is said ("Turning left.") and buzzed
TURN_SAY_M = 0.7  # ... this far before it
ASK_DOOR = "Hey! I'm currently at a door, can you open it for me? Tell me when it is open."

ROUTES: dict = {}
TEACH: dict = {"name": "", "start_n": 0, "start": None, "marks": [], "falls": 0}
DOOR: dict = {"waiting": False, "open_said": False, "place": "", "told_open": 0}
GOING: dict = {"place": "", "stops": -1, "leg": "", "doors": 0}


# ============================================================ the routes
def load() -> dict:
    if not ROUTES:
        try:
            ROUTES.update(json.loads(ROUTES_FILE.read_text()))
        except (OSError, ValueError):
            pass
    return ROUTES


def save() -> None:
    try:
        ROUTES_FILE.parent.mkdir(parents=True, exist_ok=True)
        ROUTES_FILE.write_text(json.dumps(ROUTES, indent=1))
    except OSError as e:
        log.warning("couldn't save the routes to %s: %s", ROUTES_FILE, e)


def place_name(what: str) -> str:
    name = blind.thing_name(what)
    for lead in ("way to the ", "way to ", "to the ", "to "):
        if name.startswith(lead):
            name = name[len(lead):]
    return name


def find_route(what: str) -> dict | None:
    name = place_name(what)
    routes = load()
    if name in routes:
        return routes[name]
    near = [r for k, r in routes.items() if name and (name in k or k in name)]
    return near[0] if len(near) == 1 else None


def simplify(points: list, keep: set[int], tol: float = SIMPLIFY_M) -> list[int]:
    """The indices of the points that matter (Douglas-Peucker), always keeping the ends and ``keep`` (the doors)."""
    def dp(i: int, j: int) -> list[int]:
        (x0, y0), (x1, y1) = points[i], points[j]
        L = math.hypot(x1 - x0, y1 - y0) or 1e-9
        best, at = 0.0, None
        for k in range(i + 1, j):
            d = abs((x1 - x0) * (y0 - points[k][1]) - (x0 - points[k][0]) * (y1 - y0)) / L
            if d > best:
                best, at = d, k
        if at is None or best <= tol:
            return [i, j]
        return dp(i, at)[:-1] + dp(at, j)

    pins = sorted({0, len(points) - 1} | {k for k in keep if 0 < k < len(points) - 1})
    out = [0]
    for a, b in zip(pins, pins[1:]):
        out += dp(a, b)[1:]
    return out


def along(pts: list, k: int, metres: float) -> int:
    """The index of the point about ``metres`` further along the path from point k (back, if negative), at most the ends."""
    step = 1 if metres >= 0 else -1
    walked, i = 0.0, k
    while 0 <= i + step < len(pts) and walked < abs(metres):
        walked += math.hypot(pts[i + step][0] - pts[i][0], pts[i + step][1] - pts[i][1])
        i += step
    return i


def to_world(route: dict, start: tuple[float, float, float]) -> list[tuple[float, float]]:
    """The route's points (relative to where it was taught from, facing +x) from a start pose now."""
    x0, y0, h0 = start
    c, s = math.cos(math.radians(h0)), math.sin(math.radians(h0))
    return [(x0 + c * px - s * py, y0 + s * px + c * py) for px, py in route["points"]]


# ============================================================ what the robot does: teaching
def odom(robot: Robot) -> dict:
    return getattr(robot, "odom", None) or {"x": 0.0, "y": 0.0, "heading": 0.0}


def teach(robot: Robot, action: str, name: str = "", note: str = "") -> Result:
    action = (action or "").strip().lower()
    o = odom(robot)
    if action == "list":
        names = sorted(load())
        return Result(True, f"I know the way to: {', '.join(names)}" if names else "I don't know the way anywhere yet:"
                            " teach me one (teach_route start)")
    if action == "start":
        place = place_name(name)
        if not place:
            return Result(False, "where to? e.g. teach_route(action='start', name='the bathroom')")
        TEACH.update(name=place, start_n=o.get("trail_n", 0), start=(o["x"], o["y"], o["heading"]), marks=[],
                     falls=getattr(robot, "falls", 0))
        return Result(True, f"Recording the way to the {place} from here, facing the way I face now (start from this"
                            " same spot, facing the same way, when you want me to take you). Now call follow so I"
                            " follow the person (or walk me there). At each door, the person says so: call teach_route"
                            " with action door. At the end: teach_route with action end")
    if not TEACH["name"]:
        return Result(False, "I'm not learning a route: start with teach_route(action='start', name='the bathroom')")
    if getattr(robot, "falls", 0) != TEACH["falls"] or robot.fallen:
        # Fallen, then stood up (or carried) somewhere: the odometry no longer knows where Pupper is on the way.
        place = TEACH["name"]
        TEACH.update(name="", marks=[])
        return Result(False, f"I fell over while learning the way to the {place}, so I lost track of where we are:"
                             " nothing saved. Put me back where we started, facing the same way, and start again"
                             f" (teach_route start, name '{place}')")
    if action in ("door", "landmark"):
        TEACH["marks"].append({"kind": action, "n": o.get("trail_n", 0), "at": (o["x"], o["y"]), "note": note[:80]})
        doors = sum(m["kind"] == "door" for m in TEACH["marks"])
        return Result(True, f"Noted a {action} here ({doors} door{'s' if doors != 1 else ''} so far). Keep going;"
                            " teach_route with action end at the place")
    if action == "cancel":
        TEACH.update(name="", marks=[])
        return Result(True, "Stopped learning the route; nothing saved")
    if action != "end":
        return Result(False, f"unknown action '{action}'; one of: start, door, landmark, end, cancel, list")
    trail = list(o.get("trail") or [])
    n_new = o.get("trail_n", 0) - TEACH["start_n"]
    pts = [(TEACH["start"][0], TEACH["start"][1])] + [(x, y) for x, y, _ in trail[len(trail) - n_new:]] if n_new > 0 \
        else [(TEACH["start"][0], TEACH["start"][1])]
    if (o["x"], o["y"]) != pts[-1]:
        pts.append((o["x"], o["y"]))
    length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))
    if length < MIN_ROUTE_M:
        return Result(False, f"I've only walked {length:.1f} m since we started: walk me there (follow mode, or move)"
                             " first, then end it")
    # Each mark at the point nearest where it was said (a door DOOR_SHIFT_M further on along the path, where the
    # person was); keep those points; the rest simplified to its corners.
    marks = []
    for m in TEACH["marks"]:
        k = min(range(len(pts)), key=lambda i: math.hypot(pts[i][0] - m["at"][0], pts[i][1] - m["at"][1]))
        if m["kind"] == "door":
            k = max(1, along(pts, k, DOOR_SHIFT_M)) if len(pts) > 1 else k
        marks.append((k, m))
    keep = simplify(pts, {k for k, _ in marks})
    x0, y0, h0 = TEACH["start"]
    c, s = math.cos(math.radians(-h0)), math.sin(math.radians(-h0))
    rel = [((pts[i][0] - x0) * c - (pts[i][1] - y0) * s, (pts[i][0] - x0) * s + (pts[i][1] - y0) * c) for i in keep]

    def mark(k: int, m: dict) -> dict:
        out = {"kind": m["kind"], "i": keep.index(k), "note": m["note"]}
        if m["kind"] == "door":  # which way the path went through it (the metre after it), relative to the start
            a, b = pts[k], pts[along(pts, k, 1.0)]
            if (a[0], a[1]) != (b[0], b[1]):
                out["dir"] = round((math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) - h0 + 180.0) % 360.0 - 180.0, 1)
        return out

    route = {"name": TEACH["name"], "points": [[round(px, 2), round(py, 2)] for px, py in rel],
             "marks": [mark(k, m) for k, m in marks],
             "length_m": round(length, 1), "taught": time.time()}
    load()[route["name"]] = route
    save()
    TEACH.update(name="", marks=[])
    doors = sum(m["kind"] == "door" for m in route["marks"])
    return Result(True, f"Saved the way to the {route['name']}: {length:.0f} m, {len(route['points']) - 1} legs,"
                        f" {doors} door{'s' if doors != 1 else ''}. Say 'take me to the {route['name']}' from where we"
                        " started, facing the same way. You can call follow with enabled false now")


# ============================================================ what the robot does: going there
class OdomPose:
    """navigation's Pose, indoors: the odometry (robot_api's odom), with a correction where a door put it back."""

    def __init__(self, robot: Robot) -> None:
        self.robot, self.dx, self.dy = robot, 0.0, 0.0
        self.update(0.0, None)

    def update(self, vx: float, heading: float | None) -> None:
        o = odom(self.robot)
        self.x, self.y = o["x"] + self.dx, o["y"] + self.dy

    def fix_age(self) -> float:
        return 0.0  # no GPS indoors: never "lost"

    def relocate(self, x: float, y: float) -> float:
        moved = math.hypot(x - self.x, y - self.y)
        self.dx, self.dy = self.dx + x - self.x, self.dy + y - self.y
        self.update(0.0, None)
        return moved


class PathTracker:
    """Where Pupper is along a taught path, and the point LOOKAHEAD_M ahead of that to steer for (pure pursuit).
    Progress only goes forward, and is searched near where it was, so a path that doubles back on itself isn't
    skipped. A corner counts as passed once Pupper is past it along the path, however far to its side."""

    def __init__(self, pts: list) -> None:
        self.pts = [tuple(p) for p in pts]
        self.cum = [0.0]
        for a, b in zip(self.pts, self.pts[1:]):
            self.cum.append(self.cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        self.length = self.cum[-1]
        self.s = 0.0

    def at(self, s: float) -> tuple[float, float]:
        s = max(0.0, min(self.length, s))
        for i in range(1, len(self.pts)):
            if s <= self.cum[i] or i == len(self.pts) - 1:
                L = (self.cum[i] - self.cum[i - 1]) or 1e-9
                f = max(0.0, min(1.0, (s - self.cum[i - 1]) / L))
                (x0, y0), (x1, y1) = self.pts[i - 1], self.pts[i]
                return x0 + f * (x1 - x0), y0 + f * (y1 - y0)
        return self.pts[-1]

    def update(self, x: float, y: float) -> None:
        best = None
        for i in range(1, len(self.pts)):
            if self.cum[i] < self.s - PROJECT_BACK_M or self.cum[i - 1] > self.s + PROJECT_AHEAD_M:
                continue
            (x0, y0), (x1, y1) = self.pts[i - 1], self.pts[i]
            ex, ey = x1 - x0, y1 - y0
            L2 = ex * ex + ey * ey
            f = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((x - x0) * ex + (y - y0) * ey) / L2))
            d = math.hypot(x - (x0 + f * ex), y - (y0 + f * ey))
            s = self.cum[i - 1] + f * math.sqrt(L2)
            if s > self.s + PROJECT_AHEAD_M:
                continue
            if best is None or d < best[0] - 1e-9:
                best = (d, s)
        if best is not None:
            self.s = max(self.s, best[1])

    def carrot(self) -> tuple[float, float]:
        return self.at(self.s + LOOKAHEAD_M)

    def remaining(self) -> float:
        return max(0.0, self.length - self.s)

    def skip(self) -> bool:
        """On to the next corner (or SKIP_AFTER_M on, on the last stretch). False if there is nothing left to skip."""
        nxt = [c for c in self.cum[1:-1] if c > self.s + 0.3]
        to = nxt[0] if nxt else self.s + SKIP_AFTER_M
        if to >= self.length - END_TOL_M:
            return False
        self.s = to
        return True


def compass(robot: Robot) -> float:
    """The odometry's heading as navigation's compass reads it (0 along +y, clockwise): drive's frame."""
    return (90.0 - odom(robot)["heading"]) % 360.0


def say(text: str) -> None:
    guide_mode.say(text)


def tell_gemini(text: str, for_gemini: str) -> None:
    blind.announce("route", text, f"[robot, not the person speaking] {for_gemini}")


def ahead_open_m() -> float:
    """How far straight ahead is open (0 without a depth sense)."""
    return nav_agent.local_ranges().get(0.0, 0.0)


def turn_word(a: tuple, b: tuple, c: tuple) -> str:
    """'left' or 'right' for a corner at b sharper than TURN_SAY_DEG, else ''."""
    h1 = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    h2 = math.degrees(math.atan2(c[1] - b[1], c[0] - b[0]))
    d = (h2 - h1 + 180.0) % 360.0 - 180.0
    return "" if abs(d) < TURN_SAY_DEG else ("left" if d > 0 else "right")


async def go_to_place(robot: Robot, place: str, lead: bool = True) -> Result:
    route = find_route(place)
    if route is None:
        names = sorted(load())
        return Result(False, f"I don't know the way to the {place_name(place) or place}"
                             + (f" (I know: {', '.join(names)})" if names else "") + ". Teach me once: teach_route start")
    if GOING["place"] and GOING["stops"] == robot.stops and (robot.current is not None or not robot.commands.empty()):
        return Result(True, f"already on the way to the {GOING['place']}; to go somewhere else, call stop first")
    from part2_walk import check_move

    speeds = robot.speeds()
    spd = min(LEAD_SPEED if lead else ALONE_SPEED, speeds.limits.vx_max)
    refused = check_move(spd, 0.0, speeds.turn, 1.0, speeds.limits)
    if refused:
        return Result(False, f"can't walk there: {refused}{speeds.where}")
    note = await prepare_to_move(robot)
    if robot.fallen:
        return Result(False, FELL_MESSAGE)
    if not vision.eyes_alive():
        return Result(False, "I can't walk you there without my eyes: the eyes service (vision/eyes.py) isn't running")
    vision.wake()
    state = robot.state_after_queue
    walker = robot.walking_controller(state)
    then = state if walker != LOCOMOTION_CONTROLLER else LOCOMOTION
    o = odom(robot)
    pts = to_world(route, (o["x"], o["y"], o["heading"]))
    start_heading = o["heading"]
    doors = {m["i"]: m for m in route["marks"] if m["kind"] == "door"}
    name = route["name"]
    stops = robot.stops
    GOING.update(place=name, stops=stops, leg="", doors=0)
    nav_agent.HAPTIC.reset()

    def ended(ok: bool, text: str, for_gemini: str = "") -> Result:
        robot.send_speed(0, 0, 0)
        GOING.update(place="", leg="")
        DOOR.update(waiting=False, open_said=False)
        tell_gemini(text, for_gemini or f"The walk to the {name} ended: {text}. Tell the person in one short sentence.")
        return Result(ok, text)

    def drive_to(pose: OdomPose, goal, tol: float, *, door_frame: bool = False, to_go=None, on_tick=None,
                 max_s: float = 90.0):
        return nav_agent.drive(
            robot, pose, goal, speed=DOOR_SPEED if door_frame else spd, max_s=max_s, tol=tol, line=None,
            still_ours=lambda: robot.stops == stops, heading=compass, to_go=to_go, on_tick=on_tick,
            clear_m=DOOR_CLEAR_M if door_frame else (LEAD_CLEAR_M if lead else ALONE_CLEAR_M),
            side_m=DOOR_SIDE_M if door_frame else (LEAD_SIDE_M if lead else ALONE_SIDE_M),
            speed_window_deg=10.0 if door_frame else 30.0, stop_margin_m=STOP_MARGIN_M, min_walk=MIN_WALK)

    async def follow_path(pose: OdomPose, path: list, tol: float, what: str) -> str | None:
        """Walk a stretch of the taught path to its end (pure pursuit on PathTracker, through drive's planner and
        supervisor). Stuck: skip on to the next corner once (it may be in a wall: the odometry drifts), and again
        only after progress. None when there, else why not."""
        tr = PathTracker(path)
        said: set[int] = set()

        def tick() -> None:
            tr.update(pose.x, pose.y)
            for i in range(1, len(tr.pts) - 1):
                if i not in said and tr.s >= tr.cum[i] - TURN_SAY_M:
                    said.add(i)
                    w = turn_word(tr.pts[i - 1], tr.pts[i], tr.pts[i + 1])
                    if w and lead:
                        say(f"Turning {w}.")
                        nav_agent.HAPTIC.sender.cue(w)

        def goal() -> tuple[float, float]:
            tr.update(pose.x, pose.y)
            return tr.carrot()

        skipped_at = None
        while True:
            GOING["leg"] = f"{what}, {tr.remaining():.0f} m to go"
            out = await drive_to(pose, goal, tol, to_go=tr.remaining, on_tick=tick,
                                 max_s=tr.remaining() / max(MIN_WALK, min(spd, 0.3)) * 3.0 + 60.0)
            if out["outcome"] == "reached":
                return None
            detail = out.get("detail", out["outcome"])
            if out["outcome"] != "stuck" or (skipped_at is not None and tr.s - skipped_at < SKIP_AFTER_M):
                return detail
            if not tr.skip():
                return detail
            skipped_at = tr.s
            log.info("indoor route: stuck (%s); skipping on along the path to %.1f m of %.1f", detail, tr.s, tr.length)
            if lead:
                say("Something is in my way. I'll try a little further along.")

    async def stand(seconds: float) -> None:
        end = robot.now() + seconds
        while robot.now() < end - 1e-6:
            robot.send_speed(0.0, 0.0, 0.0)
            await robot.sleep(1.0 / LLM_CMD_RATE)

    async def face(pose: OdomPose, toward: tuple) -> None:
        """Turn in place to face a point (turning in place is always allowed)."""
        for _ in range(int(20 * LLM_CMD_RATE)):
            pose.update(0.0, None)
            want = math.degrees(math.atan2(toward[1] - pose.y, toward[0] - pose.x))
            d = (want - odom(robot)["heading"] + 180.0) % 360.0 - 180.0
            if abs(d) < 4.0 or robot.fallen:
                break
            robot.send_speed(0.0, 0.0, math.copysign(min(speeds.turn, max(10.0, abs(d) * 2)), d))
            await robot.sleep(1.0 / LLM_CMD_RATE)
        robot.send_speed(0, 0, 0)

    async def walk_up_to_door() -> float:
        """Slowly straight ahead until something is DOOR_NEAR_M away (the door) or DOOR_SEEK_M walked. Metres walked."""
        await stand(0.6)  # the depth sense settles
        walked = 0.0
        while walked < DOOR_SEEK_M and not robot.fallen and robot.stops == stops:
            if ahead_open_m() <= DOOR_NEAR_M or vision.path_blocked(DOOR_SPEED, 0.0):
                break
            robot.send_speed(DOOR_SPEED, 0.0, 0.0)
            await robot.sleep(1.0 / LLM_CMD_RATE)
            walked += DOOR_SPEED / LLM_CMD_RATE
        robot.send_speed(0, 0, 0)
        await stand(0.4)
        return walked

    async def door_wait(k: int) -> str | None:
        """At a door: wait until it is open (the person says so, or the depth sense sees it). None: go on; else why not."""
        open_since = check_until = None
        DOOR.update(waiting=True, open_said=False, place=name, told_open=0)
        say(ASK_DOOR)
        nav_agent.HAPTIC.sender.cue("stop")
        tell_gemini("asked for the door to be opened", f"I'm at a closed door on the way to the {name} and asked the person"
                    " to open it (I said it out loud: don't repeat it). When they say it is open, call door with action"
                    " open. Until then just wait.")
        asked_at = started = robot.now()
        try:
            while robot.now() - started < DOOR_WAIT_S:
                if robot.fallen:
                    return FELL_MESSAGE
                if robot.stops != stops:
                    return "a person stopped me"
                robot.send_speed(0.0, 0.0, 0.0)
                await robot.sleep(1.0 / LLM_CMD_RATE)
                is_open = ahead_open_m() >= DOOR_OPEN_M
                open_since = (open_since if open_since is not None else robot.now()) if is_open else None
                if DOOR["open_said"] and check_until is None:
                    check_until = robot.now() + DOOR_CHECK_S  # the depth sense a moment to see it too
                if check_until is not None:
                    # Said open: open enough is enough (a door that swung away, part open), and the second time they
                    # say so it is believed: the person holding it, or standing in the doorway, closes the view
                    # (the detector's person counts as 0.5 m), and it would never have gone. The door frame's drive
                    # still stops for anything close.
                    if is_open or ahead_open_m() >= DOOR_PARTLY_M or DOOR["told_open"] >= 2:
                        DOOR["open_said"], check_until = False, None
                        say("Thanks! Going through the door.")
                        return None
                    if robot.now() >= check_until:
                        DOOR["open_said"], check_until = False, None
                        say("I still see the door closed in front of me, or someone in the doorway. Is it open all"
                            " the way? If you're in the doorway, please hold the door and step to the side, then tell"
                            " me again.")
                        asked_at = robot.now()
                elif open_since is not None and robot.now() - open_since >= DOOR_OPEN_HOLD_S:
                    say("Thanks! The door is open. Going through.")
                    return None
                if robot.now() - asked_at >= DOOR_ASK_AGAIN_S:
                    say("I'm still waiting at the door. Can you open it for me, and tell me when it is open?")
                    asked_at = robot.now()
            return f"the door stayed closed for {DOOR_WAIT_S:.0f} s"
        finally:
            DOOR.update(waiting=False, open_said=False)

    async def job() -> Result:
        try:
            if robot.fallen:
                return ended(False, FELL_MESSAGE)
            res = await robot.switch_to(walker)
            if not res.ok:
                return ended(False, res.message)
            pose = OdomPose(robot)
            if lead:
                say(f"Let's go to the {name}.")
                nav_agent.HAPTIC.sender.cue("go")
            cur = 0  # the stretch of the path from here
            for d in sorted(k for k in doors if k >= 1) + [None]:
                if robot.stops != stops:
                    return ended(False, "a person stopped me")
                if d is None:  # the last stretch: to the end of the route
                    why = await follow_path(pose, [(pose.x, pose.y)] + pts[cur + 1:], END_TOL_M, "the last stretch") \
                        if cur < len(pts) - 1 else None
                    if why:
                        return ended(False, f"stopped on the way to the {name}: {why}",
                                     f"The walk to the {name} stopped: {why}. Ask the person what to do (clear the way"
                                     " and call go_to_place again, or stop).")
                    break
                # A door: the path to just before it, face through it (the way the taught path went through), walk
                # up to it; closed: ask, wait until it is open, then through slowly with the door frame's room.
                door_pt = pts[d]
                dirw = doors[d].get("dir")
                if dirw is None:  # (a route taught before doors had a direction: the way the path came to it)
                    p = pts[d - 1]
                    dirw = math.degrees(math.atan2(door_pt[1] - p[1], door_pt[0] - p[0]))
                else:
                    dirw = dirw + start_heading
                ux, uy = math.cos(math.radians(dirw)), math.sin(math.radians(dirw))
                before = (door_pt[0] - ux * DOOR_BEFORE_M, door_pt[1] - uy * DOOR_BEFORE_M)
                # the path's points up to the door, less those within DOOR_BEFORE_M of it (they'd lead past "before")
                way = [q for q in pts[cur + 1:d] if math.hypot(q[0] - door_pt[0], q[1] - door_pt[1]) > DOOR_BEFORE_M]
                n_door = GOING["doors"] + 1
                if math.hypot(before[0] - pose.x, before[1] - pose.y) > DOOR_TOL_M:
                    why = await follow_path(pose, [(pose.x, pose.y)] + way + [before], DOOR_TOL_M, f"to door {n_door}")
                    if why:
                        return ended(False, f"I couldn't get to the door: {why}")
                await face(pose, (door_pt[0] + ux * 1.0, door_pt[1] + uy * 1.0))  # the doorway, from wherever it stands
                GOING["leg"] = f"at door {n_door}"
                crept = await walk_up_to_door()
                closed = ahead_open_m() < DOOR_OPEN_M
                if closed:
                    why = await door_wait(d)
                    if why:
                        return ended(False, f"I'm stopped at a door: {why}",
                                     f"I'm stopped at a door on the way to the {name}: {why}. Ask the person what to"
                                     " do: open it and call go_to_place again, or stop.")
                GOING["leg"] = f"through door {n_door}"
                pose.update(0.0, None)
                ahead = DOOR_NEAR_M if closed or crept < DOOR_SEEK_M - 0.05 else 0.0  # how far the door still is
                # Through it, onto the taught line: how far along it as Pupper stands (the odometry's distance is the
                # uncertain one), side to side where the taught path went through.
                along_m = (pose.x - door_pt[0]) * ux + (pose.y - door_pt[1]) * uy + ahead + DOOR_THROUGH_M
                through = (door_pt[0] + ux * along_m, door_pt[1] + uy * along_m)
                if lead:
                    say("We're going through a doorway now. It's narrow: stay right behind me.")
                out = await drive_to(pose, lambda: through, 0.35, door_frame=True)
                if out["outcome"] != "reached":
                    return ended(False, f"I couldn't get through the door: {out.get('detail', out['outcome'])}")
                # Through a doorway Pupper is where the taught route went through it, side to side: put the
                # position back onto the route's line there (how far along it is left as dead reckoning has it).
                e = (pose.x - door_pt[0]) * -uy + (pose.y - door_pt[1]) * ux
                if abs(e) <= RELOCATE_MAX_M:
                    pose.relocate(pose.x + uy * e, pose.y - ux * e)
                    if abs(e) > 0.05:
                        log.info("through the door: position put back %.2f m onto the route", abs(e))
                GOING["doors"] += 1
                if lead:
                    say("We're through the door.")
                cur = d
            robot.send_speed(0, 0, 0)
            nav_agent.HAPTIC.arrived()
            text = f"We're at the {name}."
            if lead:
                say(text)
            return ended(True, f"arrived at the {name} ({route['length_m']:g} m, {GOING['doors']} doors)",
                         f"You arrived at the {name} (you said '{text}' out loud already). Ask if they need anything else.")
        except Exception:
            GOING.update(place="", leg="")
            DOOR.update(waiting=False, open_said=False)
            raise

    queued = await robot.queue(f"go to {name}", job, route["length_m"] / spd + 60.0 * (1 + len(doors)), then=then)
    if not queued.ok:
        GOING.update(place="")
    n_doors = len(doors)
    return with_note(f"{note} Taking you to the {name}: {route['length_m']:g} m the way you showed me,"
                     f" {n_doors} door{'s' if n_doors != 1 else ''} on the way (I'll ask for each closed one to be"
                     " opened). From where we started teaching it, facing the same way. You will be told when we"
                     " arrive.", queued)


def door(robot: Robot, action: str) -> Result:
    action = (action or "").strip().lower()
    if action == "open":
        if not DOOR["waiting"]:
            return Result(False, "I'm not waiting at a door" + (f" (I'm {GOING['leg']} on the way to the {GOING['place']})"
                                                                 if GOING["place"] else ""))
        DOOR["open_said"] = True
        DOOR["told_open"] = DOOR.get("told_open", 0) + 1
        return Result(True, "Thanks: I'm checking the doorway myself, then going through. Don't say anything else yet")
    if action == "status":
        if DOOR["waiting"]:
            return Result(True, f"waiting at a closed door on the way to the {DOOR['place']}")
        if GOING["place"]:
            return Result(True, f"on the way to the {GOING['place']}: {GOING['leg']}, {GOING['doors']} doors so far")
        return Result(True, "not walking a route")
    return Result(False, f"unknown action '{action}'; one of: open, status")


# ============================================================ what Gemini reads
@tool(
    "teach_route",
    "Indoor routes: learn the way to a place in the building once ('let me show you the way to the bathroom'), so"
    " later go_to_place can take a person there through rooms, hallways and doors. action start (with name) begins"
    " recording, then call follow so Pupper follows the person; door when the person says they are at a door;"
    " landmark for a corner worth noting; end when they say you've arrived (it saves); cancel; list says which places"
    " it knows.",
    action=Param("string", "One of: start, door, landmark, end, cancel, list."),
    name=Param("string", "The place, for start: 'the bathroom', 'room 104'.", required=False),
    note=Param("string", "For door or landmark: a few words about it ('the glass door').", required=False),
)
async def teach_route_tool(robot: Robot, action: str, name: str = "", note: str = "") -> Result:
    return teach(robot, action, name, note)


@tool(
    "go_to_place",
    "Indoor routes: walk a person to a place in the building that teach_route learnt ('walk me to the bathroom',"
    " 'take me to room 104'), through rooms and hallways, from where the route was taught, facing the same way. At a"
    " closed door Pupper asks out loud for it to be opened and waits. lead=true (default) for a person holding the"
    " handle. For a thing in this room use guide or take_me_to; outdoors use navigate.",
    place=Param("string", "The place: 'the bathroom'."),
    lead=Param("boolean", "true (default): lead the person on the handle; false: walk there alone.", required=False),
)
async def go_to_place_tool(robot: Robot, place: str, lead: bool = True) -> Result:
    return await go_to_place(robot, place, True if lead is None else bool(lead))


@tool(
    "door",
    "Indoor routes: while Pupper waits at a closed door, call with action open as soon as the person says the door is"
    " open ('it's open', 'go ahead'); Pupper checks the doorway itself before going through. action status: what it is"
    " doing on the way.",
    action=Param("string", "One of: open, status."),
)
async def door_tool(robot: Robot, action: str) -> Result:
    return door(robot, action)
