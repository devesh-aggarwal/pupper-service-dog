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

Where: dead reckoning drifts, about a metre over a room and more over a long walk. The planner slides along walls to
the next opening (it heads for the next point through whatever is open), and each door it goes through puts it back
where the route says it is (a doorway is a narrow, known place). Never stairs, never an elevator.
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
POINT_TOL_M = 0.6  # a point of the route is passed this close
END_TOL_M = 0.5
LEG_MAX_S = 90.0  # one leg (point to point) at most this long, standing included
LEAD_SPEED = guide_mode.SPEED_LEVELS[-1]  # m/s with a person on the handle
ALONE_SPEED = 0.4
LEAD_CLEAR_M, LEAD_SIDE_M = guide_mode.CLEAR_M, guide_mode.SIDE_M  # room for the person (guide mode's)
# The doorway: about 0.8-0.9 m wide. Guide mode's room for the person refuses it, so the door frame gets less, slower.
DOOR_CLEAR_M = 0.9
DOOR_SIDE_M = 0.2
DOOR_SPEED = 0.2
DOOR_BEFORE_M = 0.5  # walk to this far before where the door was noted (taught following, Pupper is ~1 m behind
#                      the person, so the door itself is about a metre past its mark), face through it, then:
DOOR_NEAR_M = 0.7  # ... walk up slowly until something is this close straight ahead (a closed door),
DOOR_SEEK_M = 2.5  # ... or this far (then it was open: nothing stopped it)
DOOR_THROUGH_M = 1.2  # ... and through it this far past the door, slowly, before the open pace again
DOOR_OPEN_M = 1.3  # straight ahead open this far (standing DOOR_NEAR_M from it): the door is open
DOOR_OPEN_HOLD_S = 1.5  # ... for this long (one frame isn't it)
DOOR_CHECK_S = 2.0  # "it's open": the depth sense has this long to see it open too, before "I still see it closed"
DOOR_ASK_AGAIN_S = 30.0
DOOR_WAIT_S = 180.0
RELOCATE_MAX_M = 1.5  # through a door, the position is put back where the route says, if it was at most this off
TURN_SAY_DEG = 50.0  # a corner sharper than this is said ("Turning left.") and buzzed
ASK_DOOR = "Hey! I'm currently at a door, can you open it for me? Tell me when it is open."

ROUTES: dict = {}
TEACH: dict = {"name": "", "start_n": 0, "start": None, "marks": []}
DOOR: dict = {"waiting": False, "open_said": False, "place": ""}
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
        TEACH.update(name=place, start_n=o.get("trail_n", 0), start=(o["x"], o["y"], o["heading"]), marks=[])
        return Result(True, f"Recording the way to the {place} from here, facing the way I face now (start from this"
                            " same spot, facing the same way, when you want me to take you). Now call follow so I"
                            " follow the person (or walk me there). At each door, the person says so: call teach_route"
                            " with action door. At the end: teach_route with action end")
    if not TEACH["name"]:
        return Result(False, "I'm not learning a route: start with teach_route(action='start', name='the bathroom')")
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
    # Each mark at the point nearest where it was said; keep those points; the rest simplified to its corners.
    marks = []
    for m in TEACH["marks"]:
        k = min(range(len(pts)), key=lambda i: math.hypot(pts[i][0] - m["at"][0], pts[i][1] - m["at"][1]))
        marks.append((k, m))
    keep = simplify(pts, {k for k, _ in marks})
    x0, y0, h0 = TEACH["start"]
    c, s = math.cos(math.radians(-h0)), math.sin(math.radians(-h0))
    rel = [((pts[i][0] - x0) * c - (pts[i][1] - y0) * s, (pts[i][0] - x0) * s + (pts[i][1] - y0) * c) for i in keep]
    route = {"name": TEACH["name"], "points": [[round(px, 2), round(py, 2)] for px, py in rel],
             "marks": [{"kind": m["kind"], "i": keep.index(k), "note": m["note"]} for k, m in marks],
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

    async def leg(pose: OdomPose, goal: tuple, tol: float, *, door_frame: bool = False) -> dict:
        return await nav_agent.drive(
            robot, pose, lambda: goal, speed=DOOR_SPEED if door_frame else spd, max_s=LEG_MAX_S, tol=tol, line=None,
            still_ours=lambda: robot.stops == stops, heading=compass,
            clear_m=DOOR_CLEAR_M if door_frame else (LEAD_CLEAR_M if lead else nav_agent.CLEAR_M),
            side_m=DOOR_SIDE_M if door_frame else (LEAD_SIDE_M if lead else nav_agent.SIDE_M),
            speed_window_deg=10.0 if door_frame else 30.0)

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
        DOOR.update(waiting=True, open_said=False, place=name)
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
                    if is_open:
                        DOOR["open_said"], check_until = False, None
                        say("Thanks! Going through the door.")
                        return None
                    if robot.now() >= check_until:
                        DOOR["open_said"], check_until = False, None
                        say("I still see the door closed in front of me. Is it open all the way?")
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
            for k in range(1, len(pts)):
                if robot.stops != stops:
                    return ended(False, "a person stopped me")
                p, q = pts[k - 1], pts[k]
                if k in doors:
                    # The door: walk to just before where it was noted, face through it, walk up to it; closed: ask, wait
                    # until it is open, then through slowly with the door frame's narrower room.
                    GOING["leg"] = f"to door {GOING['doors'] + 1}"
                    L = math.hypot(q[0] - p[0], q[1] - p[1]) or 1e-9
                    ux, uy = (q[0] - p[0]) / L, (q[1] - p[1]) / L
                    if L > DOOR_BEFORE_M:
                        out = await leg(pose, (q[0] - ux * DOOR_BEFORE_M, q[1] - uy * DOOR_BEFORE_M), POINT_TOL_M)
                        if out["outcome"] != "reached":
                            return ended(False, f"I couldn't get to the door: {out.get('detail', out['outcome'])}")
                    await face(pose, (pose.x + ux * 3.0, pose.y + uy * 3.0))
                    crept = await walk_up_to_door()
                    closed = ahead_open_m() < DOOR_OPEN_M
                    if closed:
                        why = await door_wait(k)
                        if why:
                            return ended(False, f"I'm stopped at a door: {why}",
                                         f"I'm stopped at a door on the way to the {name}: {why}. Ask the person what to"
                                         " do: open it and call go_to_place again, or stop.")
                    GOING["leg"] = f"through door {GOING['doors'] + 1}"
                    pose.update(0.0, None)
                    ahead = DOOR_NEAR_M if closed or crept < DOOR_SEEK_M - 0.05 else 0.0  # how far the door still is
                    through = (pose.x + ux * (ahead + DOOR_THROUGH_M), pose.y + uy * (ahead + DOOR_THROUGH_M))
                    if lead:
                        say("We're going through a doorway now. It's narrow: stay right behind me.")
                    out = await leg(pose, through, 0.35, door_frame=True)
                    if out["outcome"] != "reached":
                        return ended(False, f"I couldn't get through the door: {out.get('detail', out['outcome'])}")
                    # Through a doorway Pupper is where the taught route went through it, side to side: put the
                    # position back onto the route's line there (how far along it is left as dead reckoning has it).
                    e = (pose.x - q[0]) * -uy + (pose.y - q[1]) * ux
                    if abs(e) <= RELOCATE_MAX_M:
                        pose.relocate(pose.x + uy * e, pose.y - ux * e)
                        if abs(e) > 0.05:
                            log.info("through the door: position put back %.2f m onto the route", abs(e))
                    GOING["doors"] += 1
                    if lead:
                        say("We're through the door.")
                    continue
                if lead and k >= 2:
                    w = turn_word(pts[k - 2], p, q)
                    if w:
                        say(f"Turning {w}.")
                        nav_agent.HAPTIC.sender.cue(w)
                GOING["leg"] = f"leg {k} of {len(pts) - 1}"
                last = k == len(pts) - 1
                out = await leg(pose, q, END_TOL_M if last else POINT_TOL_M)
                if out["outcome"] != "reached":
                    detail = out.get("detail", out["outcome"])
                    return ended(False, f"stopped on the way to the {name}: {detail}",
                                 f"The walk to the {name} stopped: {detail}. Ask the person what to do (clear the way and"
                                 " call go_to_place again, or stop).")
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
