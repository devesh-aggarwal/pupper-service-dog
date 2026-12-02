"""The navigator: an agent that walks a person to a place outdoors, and replans when the way is blocked.

    navigate(destination)        "take me to Green Library": get Google's walking route and start walking
    navigation(action, reply)    continue / status / skip / stop, and the person's answer to a question

Google's route is the agent's *plan*, not its commands. Three layers drive the robot:

  NAVIGATOR AGENT   an LLM (Gemini, function calling) that decides every few seconds, and whenever the
                    layer below reports something: follow the route to the next waypoint, detour to one
                    side, reroute from where it is, look at the camera and ask about what it sees, wait,
                    or ask the person. It never sends a speed: it sets subgoals. (Without Gemini, or when
                    a call fails, RuleBrain makes the same kind of decision by fixed rules.)
  LOCAL PLANNER     deterministic, 20 Hz: steers toward the subgoal through whatever is open, by the eyes
                    service's depth strips and the detector's boxes (choose_heading), so a person or a bin
                    in the way is walked around, not waited on. When nothing is open for STUCK_S it stops
                    and reports "stuck", and the agent decides what next.
  SAFETY SUPERVISOR always on, below the agent, in code (the agent can't talk its way past it): the move
                    limits, blind mode's obstacle stop (vision.path_blocked, which follows robot/start.sh's
                    PUPPER_DEPTH_OBSTACLES), falls and the e-stop, lost or rough GPS, a geofence around the
                    route (GEOFENCE_M), never walking a stairs step, the crossing gate: a step onto or
                    across a road needs the person's OK first (they see traffic; Pupper can't), and the
                    sidewalk rule: it walks only where the eyes service's segmenter sees sidewalk
                    (vision.sidewalk_seen; PUPPER_SIDEWALK_ONLY=off turns it off), except on a road step the
                    person approved. A direction that isn't sidewalk is closed to the planner, so it steers
                    back onto the sidewalk; no sidewalk ahead for NO_SIDEWALK_S: it stops and reports
                    "no_sidewalk". No surface data (no model, stale posts): the rule stays out of the way.

Where it is between GPS fixes (an iPhone's GPS2IP sends one every 5-6 s): dead reckoning from the
speeds sent and the IMU's compass, pulled toward each new fix (Pose).

One navigation is one queued job, so stop and the e-stop end it like any motion. When the agent asks
the person something, the job ends and the plan waits; navigation(action="continue", reply="...")
carries their answer back and starts the agent again where it was.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import os
import re
import urllib.error
import urllib.request

import collapse_watch
import nav_intent
import nav_narration
import navigation as nav
import vision
from blind_mode import GREEN, ORANGE, SECTORS, announce, bearing_deg, sector_ranges
from part3_follow import prepare_to_move
from robot_api import FELL_MESSAGE, LLM_CMD_RATE, LOCOMOTION, LOCOMOTION_CONTROLLER, Result, Robot, with_note
from tool_registry import Param, tool

log = logging.getLogger("navigation")

# ---- the local planner
NAV_SPEED = 0.4  # m/s, the default walking speed
SLOW_SPEED = 0.25  # m/s, for detours and when something is close
FOLLOW_AHEAD_M = 20.0  # follow_path aims this far along the way it means to go (a direction, not a point)
CORRECT_M = 8.0  # follow_path: GPS more than this off the route's line nudges the direction back toward it
CORRECT_MAX_DEG = 20.0  # ... by at most this much (under CORRECT_M, GPS is within its own error: ignored)
OFF_COURSE_M = 25.0  # follow_path: farther than this from the line: stop and say so
DIVERGE_DEG = 60.0  # follow_path: walking more than this off the intended direction ...
DIVERGE_M = 10.0  # ... for this far: the path goes somewhere else; stop and say so
SPEED_LEVELS = [0.25, 0.32, 0.4, 0.5]  # "slower" / "faster" step through these (above ~0.5 the policy runs)
LOOKAHEAD_M = 6.0  # following the route: aim this far along its line (more than GPS's few metres of noise)
ARRIVE_M = 5.0  # within this of a waypoint (about GPS's accuracy): reached
DETOUR_ARRIVE_M = 1.0  # a detour's subgoal is reached by dead reckoning, so closer
CLEAR_M = 1.0  # a direction open less than this is not walked into
SIDE_M = 0.5  # ... nor one whose neighbouring strips are closer than this (room for the body)
TURN_IN_PLACE_DEG = 35.0  # facing farther off than this: turn in place first
STEER_GAIN = 1.5  # deg/s of turn per degree off, while walking
MAX_STEER_DEG_S = 30.0  # the sharpest curve while walking
STUCK_S = 8.0  # nothing open (or the supervisor's stop) this long: report stuck
PROGRESS_M, PROGRESS_S = 0.5, 15.0  # not this much closer to the subgoal in this long: report stuck
SEGMENT_S = 120.0  # one follow_path / follow_route call walks at most this long, then the agent looks again
GPS_BLEND = 0.35  # how far a new fix pulls the dead-reckoned position toward itself

# ---- the supervisor
GEOFENCE_M = 40.0  # farther than this from the route's line: stop, the agent must reroute or ask
DETOUR_MAX_M = 15.0  # one detour subgoal at most this far
REROUTES_MAX = 5  # per navigation
JOB_MAX_S = 900.0  # one run of the agent (until it asks the person or finishes)
TURNS_MAX = 40  # agent decisions per run
WAIT_MAX_S = 20.0
SIDEWALK_ONLY = os.environ.get("PUPPER_SIDEWALK_ONLY", "on") != "off"
NOT_SIDEWALK_M = 0.6  # a strip that isn't sidewalk reads this open: under CLEAR_M (never walked into), over
#                       SIDE_M (a lawn beside a narrow sidewalk still leaves room for the body)
NO_SIDEWALK_S = 5.0  # no sidewalk in any strip ahead this long: stop and report no_sidewalk
# The road check: a step needs the person's OK when it crosses something, or turns onto a named road.
# Google names the street every step is on ("Head south on North-South Axis toward Jane Stanford Way"),
# so matching road words anywhere asked at every step of a campus route (seen on the robot); only
# "cross ..." and "... onto <a road>" count. Paths, malls and axes are not roads.
CROSS_WORDS = re.compile(r"\b(cross|crosses|crossing|crosswalk)\b", re.I)
ROAD_SUFFIX = (r"(st|street|ave|avenue|rd|road|blvd|boulevard|hwy|highway|dr|drive|way|ln|lane|pkwy|parkway|"
               r"expy|expressway|ct|court|pl|place)")
ONTO_ROAD = re.compile(r"\bonto\s+(?:[A-Z0-9][\w.'-]*\s+){0,4}?" + ROAD_SUFFIX + r"\b\.?(?=$|[\s/.,])", re.I)

# ---- the agent's model
AGENT_MODEL = os.environ.get("PUPPER_NAV_MODEL", "gemini-3.5-flash-lite")
VISION_MODEL = os.environ.get("PUPPER_VISION_MODEL", "gemini-3.5-flash-lite")
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
LLM_TIMEOUT_S = 15.0

# ---- the battery (the same script the robot server's /system/status runs)
BATTERY_SCRIPT = "/home/pi/pupperv3-monorepo/robot/utils/check_batt_voltage.py"
START_MIN_PCT = 30.0  # navigate refuses below this
STOP_PCT = 20.0  # a walk stops (and asks the person) below this
DRAIN_PCT_PER_MIN = 2.0  # walking, roughly (it fell 76% -> 24% in about 40 min of mostly standing on the robot)
RESERVE_PCT = 15.0  # what should be left at the end, for the walk's estimate
BATTERY_EVERY_S = 10.0  # the walk reads the battery this often

AGENT: dict = {"brain": None, "history": [], "task": None}  # what isn't JSON: kept out of nav.ROUTE
_route_ids = 0


# ============================================================ where Pupper is between fixes
class Pose:
    """Position in route metres: dead reckoning from the speeds sent along the compass heading, pulled
    toward each new GPS fix by GPS_BLEND."""

    def __init__(self, robot: Robot) -> None:
        self.robot = robot
        fix = nav.GPS
        self.x, self.y = nav.to_xy(fix["lat"], fix["lon"], nav.ROUTE["origin"])
        self.fix_time = fix["time"]
        self.last = robot.now()

    def update(self, vx: float, heading: float | None) -> None:
        now = self.robot.now()
        dt, self.last = now - self.last, now
        if heading is not None and vx and dt > 0:
            h = math.radians(heading)
            self.x += vx * dt * math.sin(h)
            self.y += vx * dt * math.cos(h)
        if nav.GPS["lat"] is not None and nav.GPS["time"] != self.fix_time:
            self.fix_time = nav.GPS["time"]
            fx, fy = nav.to_xy(nav.GPS["lat"], nav.GPS["lon"], nav.ROUTE["origin"])
            self.x += GPS_BLEND * (fx - self.x)
            self.y += GPS_BLEND * (fy - self.y)

    def fix_age(self) -> float:
        return self.robot.now() - nav.GPS["time"] if nav.GPS["lat"] is not None else float("inf")


# ============================================================ the local planner
def local_ranges() -> dict[float, float]:
    """How far each direction is open, metres, by its bearing from straight ahead (+ right): the depth
    strips, with any close named thing the detector sees closing its direction."""
    strips = vision.fresh_freespace()
    named = sector_ranges(strips)
    ranges = {b: (named[n] if strips is not None else 2.0) for n, b in SECTORS}
    for d in vision.fresh() or []:
        if not vision.is_close(d):
            continue
        b = bearing_deg(d["box"])
        nearest = min(ranges, key=lambda s: abs(s - b))
        ranges[nearest] = min(ranges[nearest], 0.5)
    return ranges


def sidewalk_ranges(ranges: dict[float, float]) -> dict[float, float]:
    """The sidewalk rule on the planner's ranges: a strip whose ground ahead isn't sidewalk is closed
    (NOT_SIDEWALK_M). Strips without surface data are left as they are."""
    fr = vision.surface_strips() or {}
    out = dict(ranges)
    for n, b in SECTORS:
        if n in fr and fr[n] < vision.SIDEWALK_MIN:
            out[b] = min(out[b], NOT_SIDEWALK_M)
    return out


NO_SURFACE_WARNED = {"done": False}


def no_sidewalk(robot: Robot, why: str, walked: float) -> dict:
    """Stop, and the outcome the agent gets when the sidewalk rule is what stops the walk."""
    robot.send_speed(0, 0, 0)
    return {"outcome": "no_sidewalk", "detail": f"{why}: I only walk on sidewalk I can see (grass, a road or a"
            " parking lot isn't)", "sidewalk_by_strip": {n: round(f, 2) for n, f in (vision.surface_strips() or {}).items()},
            "walked_m": round(walked, 1)}


def sidewalk_toward(choice: float) -> bool | None:
    """Is the strip a walk toward choice (deg, + right) would step onto sidewalk? None: no surface data."""
    fr = vision.surface_strips()
    if fr is None:
        return None
    name = min(SECTORS, key=lambda nb: abs(nb[1] - choice))[0]
    return None if name not in fr else fr[name] >= vision.SIDEWALK_MIN


def choose_heading(goal_rel: float, ranges: dict[float, float], side: float = 0.0,
                   prefer: dict[float, float] | None = None) -> float | None:
    """Which way to walk, relative to straight ahead (+ right), to make progress toward a goal at goal_rel
    through what is open; None when nothing is. Straight at the goal when that is open; otherwise the open
    direction that leads closest to it. side (+1 right, -1 left): going around something on that side
    already, keep to it while it is open (else turning one way, then the other, rocks it in place)."""
    if abs(goal_rel) > 75.0:  # the goal is behind: turn toward it in place first (the strips only see ahead)
        return goal_rel

    def room(b: float) -> bool:
        """Open ahead that way, and room for the body on both sides of it (the next strips over)."""
        near = [r for s, r in ranges.items() if 0 < abs(s - b) <= 30.0]
        return ranges[b] >= CLEAR_M and all(r >= SIDE_M for r in near)

    nearest = min(ranges, key=lambda s: abs(s - goal_rel))
    if room(nearest) and abs(nearest - goal_rel) <= 20.0:
        return goal_rel
    sides = [b for b in ranges if room(b) and side and b * side > 0]
    best = None
    for b, r in ranges.items():
        if not room(b) or (sides and b not in sides):
            continue
        score = min(r, 2.0) / 2.0 * (1.0 + math.cos(math.radians(b - goal_rel))) / 2.0
        if prefer and b in prefer:  # more of it sidewalk: more likely the path that goes on (not a dead-end plaza)
            score *= 0.5 + 0.5 * prefer[b]
        if best is None or score > best[0]:
            best = (score, b)
    return None if best is None or best[0] < 0.15 else best[1]


async def drive(robot: Robot, pose: Pose, goal, *, speed, max_s: float, tol: float,
                line: nav.Line | None, still_ours, to_go=None, on_tick=None, sidewalk_only: bool = False,
                until=None) -> dict:
    """Walk toward goal() -> (x, y) until within tol, through the local planner, under the supervisor.
    speed: m/s, or a function giving it (read every tick, so "slower" takes effect at once). line: the
    route's line, for the geofence (None: no geofence). to_go() -> metres left, for the progress watchdog
    (default: the distance to goal()). on_tick(): called every tick (the narrator). sidewalk_only: walk
    only onto sidewalk the eyes see (the sidewalk rule; off on an approved road step). until(heading) -> an
    outcome dict to stop with, or None to go on (follow_path's end conditions). An outcome dict."""
    speeds = robot.speeds()
    limits = speeds.limits
    start = robot.now()
    stuck_since = None
    walked = 0.0
    vx = 0.0
    side = 0.0  # going around something: +1 on the right, -1 on the left
    battery_at = -1e9  # when the battery was last read
    battery_read = None  # the read in progress (a background thread), or None
    best_dist, progress_at = float("inf"), robot.now()  # the watchdog: closer by PROGRESS_M every PROGRESS_S
    no_sidewalk_since = None
    held_at = -1e9  # when the sidewalk rule last changed what the planner or the supervisor did
    while robot.now() - start < max_s:
        if robot.fallen:
            return {"outcome": "fell", "detail": FELL_MESSAGE}
        if not still_ours():
            return {"outcome": "ended", "detail": "the navigation was ended"}
        collapse_watch.hold_off(robot, 3.0)  # someone lying on a lawn is not an emergency here
        head = nav.heading_deg(robot)
        pose.update(vx, head)
        if head is None:
            return {"outcome": "no_compass", "detail": "the compass (IMU) stopped reporting"}
        # The supervisor: never walk on a nearly flat battery. The read (a script, 0.5-2 s on the Pi) runs in
        # the background: waiting for it here sent no speed for that long, and cmd_vel_mux stops the legs after
        # 0.5 s without one, so Pupper halted every BATTERY_EVERY_S (walk, stop, walk).
        if battery_read is None and robot.now() - battery_at >= BATTERY_EVERY_S:
            battery_at = robot.now()
            battery_read = asyncio.ensure_future(asyncio.to_thread(BATTERY))
        if battery_read is not None and battery_read.done():
            try:
                pct = battery_read.result()
            except Exception:
                pct = None
            battery_read = None
            if pct is not None and pct < STOP_PCT:
                robot.send_speed(0, 0, 0)
                return {"outcome": "battery_low", "detail": f"my battery is at {pct:.0f}% (I stop below"
                        f" {STOP_PCT:.0f}%): I need charging before I walk any further"}
        spd = max(limits.vx_min, min(speed() if callable(speed) else speed, limits.vx_max))
        if on_tick is not None:
            on_tick()
        if until is not None:
            done = until(head)
            if done is not None:
                robot.send_speed(0, 0, 0)
                done.setdefault("walked_m", round(walked, 1))
                return done
        if pose.fix_age() > nav.GPS_LOST_S:
            return {"outcome": "gps_lost", "detail": f"no GPS fix for {pose.fix_age():.0f} s"}
        if line is not None:
            _, off = line.project(pose.x, pose.y)
            if off > GEOFENCE_M:
                return {"outcome": "geofence", "detail": f"{off:.0f} m from the route's line (the limit is"
                        f" {GEOFENCE_M:.0f} m): reroute from here or ask the person"}
        gx, gy = goal()
        dist = math.hypot(gx - pose.x, gy - pose.y)
        if dist <= tol:
            return {"outcome": "reached", "walked_m": round(walked, 1)}
        togo = to_go() if to_go is not None else dist  # following a route: what is left of it, not the moving aim point
        if togo < best_dist - PROGRESS_M:
            best_dist, progress_at = togo, robot.now()
        elif robot.now() - progress_at > PROGRESS_S:
            if robot.now() - held_at < STUCK_S:  # not getting closer because the way there isn't sidewalk
                return no_sidewalk(robot, "no sidewalk toward where I'm going", walked)
            robot.send_speed(0, 0, 0)
            return {"outcome": "stuck", "detail": f"not getting closer for {PROGRESS_S:.0f} s ({dist:.0f} m to go)",
                    "open_m": {f"{b:+.0f}deg": round(r, 1) for b, r in local_ranges().items()}, "walked_m": round(walked, 1)}
        rel = nav.wrap(nav.bearing_to(gx - pose.x, gy - pose.y) - head)
        ranges = local_ranges()
        seen = vision.sidewalk_seen() if sidewalk_only else None
        if sidewalk_only and seen is None and not NO_SURFACE_WARNED["done"]:
            NO_SURFACE_WARNED["done"] = True  # once until surface data comes back
            log.warning("sidewalk rule: no surface data from the eyes service; walking without it")
        elif seen is not None:
            NO_SURFACE_WARNED["done"] = False
        if seen is False:
            no_sidewalk_since = robot.now() if no_sidewalk_since is None else no_sidewalk_since
            if robot.now() - no_sidewalk_since > NO_SIDEWALK_S:
                return no_sidewalk(robot, f"no sidewalk ahead for {NO_SIDEWALK_S:.0f} s", walked)
        else:
            no_sidewalk_since = None
        plan_ranges = sidewalk_ranges(ranges) if sidewalk_only else ranges
        fr = vision.surface_strips() if sidewalk_only else None
        prefer = {b: fr[n] for n, b in SECTORS if n in fr} if fr else None
        choice = choose_heading(rel, plan_ranges, side, prefer)
        if sidewalk_only and choice != choose_heading(rel, ranges, side):  # the rule changed the way it walks
            held_at = robot.now()
        if choice is None or choice == rel:
            side = 0.0  # the way to the goal is open (or nothing is): no side to keep to
        elif not side and choice:
            side = math.copysign(1.0, choice)
        vx = wz = 0.0
        why = ""
        if choice is None:
            why = "nothing open ahead"
        elif abs(choice) > TURN_IN_PLACE_DEG:
            wz = -math.copysign(speeds.turn, choice)  # a right turn is a negative wz
        else:
            close = min(ranges.values()) < 1.5
            vx = max(limits.vx_min, min(SLOW_SPEED, spd)) if close else spd
            wz = max(-MAX_STEER_DEG_S, min(MAX_STEER_DEG_S, -STEER_GAIN * choice))
        if vx and sidewalk_only and sidewalk_toward(choice) is False:  # the supervisor: never step off the sidewalk
            vx, why, held_at = 0.0, "no sidewalk that way", robot.now()
        elif vx and sidewalk_only and sidewalk_toward(0.0) is False:
            # A step goes where it faces now, not where it is turning to: curving toward sidewalk on one side while
            # facing lawn walked onto the lawn (seen in the desk tests). Turn in place toward the sidewalk first.
            vx, held_at = 0.0, robot.now()
            turn_to = choice if choice else 0.0
            if side and turn_to * side < 0:  # keep to the side it is already going around (else it rocks in place)
                turn_to = side
            wz = -math.copysign(speeds.turn, turn_to) if turn_to else 0.0
            if not side and turn_to:
                side = math.copysign(1.0, turn_to)
        if vx:
            blocked = vision.path_blocked(vx, 0.0)  # the supervisor: whatever the planner chose
            if blocked:  # no step forward; turning in place toward the open way is still allowed (it frees a wedge)
                vx, why = 0.0, blocked
                wz = -math.copysign(speeds.turn / 2, choice) if choice else 0.0
        if why:
            stuck_since = robot.now() if stuck_since is None else stuck_since
            if robot.now() - stuck_since > STUCK_S:
                if robot.now() - held_at < 1.0:
                    return no_sidewalk(robot, "no sidewalk toward where I'm going", walked)
                robot.send_speed(0, 0, 0)
                return {"outcome": "stuck", "detail": why, "open_m": {f"{b:+.0f}deg": round(r, 1) for b, r in plan_ranges.items()},
                        "walked_m": round(walked, 1)}
        else:
            stuck_since = None
        robot.send_speed(vx, 0.0, wz)
        walked += vx / LLM_CMD_RATE
        await robot.sleep(1.0 / LLM_CMD_RATE)
    robot.send_speed(0, 0, 0)
    return {"outcome": "segment_done", "walked_m": round(walked, 1), "left_m": round(dist, 1)}


# ============================================================ the supervisor's route rules
def needs_ok(step: dict) -> bool:
    """A step across something or onto a road: the person must say it is safe (Pupper can't see traffic)."""
    words = step["instruction"]
    return bool(CROSS_WORDS.search(words) or ONTO_ROAD.search(words))


def plan_summary() -> dict:
    """The plan as the agent sees it."""
    R = nav.ROUTE
    i = R["waypoint"]
    steps = []
    for k, st in enumerate(R["steps"]):
        if k < i - 1 or k > i + 3:
            continue
        steps.append({"index": k, "instruction": st["instruction"], "metres": round(st["distance_m"]),
                      "done": k < i, "stairs": nav.has_stairs(st), "needs_person_ok": needs_ok(st),
                      "approved": k in R["approved"]})
    return {"destination": R["destination"], "current_step": i, "steps_total": len(R["steps"]),
            "metres_left": round(sum(st["distance_m"] for st in R["steps"][i:])), "nearby_steps": steps,
            "reroutes_left": REROUTES_MAX - R["reroutes"]}


# ============================================================ the agent's tools
AGENT_TOOLS = [
    {"name": "get_status", "description": "Where you are, which way you face, how good GPS is, and the plan: the current"
     " step and the next few (stairs? needs the person's OK?).", "parameters": {"type": "OBJECT", "properties": {}}},
    {"name": "surroundings", "description": "What is around you right now: how far each direction ahead is open (metres,"
     " by bearing from straight ahead, + right), what the object detector names, and how much of the ground ahead in"
     " each strip is sidewalk (0..1; null: no surface sense).", "parameters": {"type": "OBJECT", "properties": {}}},
    {"name": "look", "description": "Ask a question about your camera's view (wide, about 220 degrees): 'is the path ahead"
     " blocked?', 'is there a way around on the left?', 'is this a street crossing?'.",
     "parameters": {"type": "OBJECT", "properties": {"question": {"type": "STRING"}}, "required": ["question"]}},
    {"name": "follow_path", "description": "Walk the current step the way a person would: along the sidewalk you"
     " can see, roughly in the step's direction, curving with the path (GPS only keeps you near the route)."
     " Returns when the turn is close (approaching_turn), at the end of a straight-on step, after about a minute,"
     " or when the path goes elsewhere (path_diverges), you are off course, or stuck.",
     "parameters": {"type": "OBJECT", "properties": {"slow": {"type": "BOOLEAN", "description": "walk slowly (crowded)"}}}},
    {"name": "follow_route", "description": "Walk the current step of the route toward its end (the local planner steers"
     " around small obstacles). Returns when the step's end is reached, after about a minute, or when stuck.",
     "parameters": {"type": "OBJECT", "properties": {"slow": {"type": "BOOLEAN", "description": "walk slowly (crowded)"}}}},
    {"name": "detour", "description": f"Walk to a point beside or ahead of you to get around something: a compass-free"
     f" direction relative to straight ahead (-90 left ... 90 right) and a distance (at most {DETOUR_MAX_M:g} m).",
     "parameters": {"type": "OBJECT", "properties": {"bearing_deg": {"type": "NUMBER"}, "metres": {"type": "NUMBER"}},
                    "required": ["bearing_deg", "metres"]}},
    {"name": "reroute", "description": "Ask Google for a new walking route to the destination from where you are now"
     " (when the route is blocked or you are far off it).", "parameters": {"type": "OBJECT", "properties": {}}},
    {"name": "wait", "description": f"Stand still for a few seconds (at most {WAIT_MAX_S:g}), e.g. for people to pass.",
     "parameters": {"type": "OBJECT", "properties": {"seconds": {"type": "NUMBER"}}, "required": ["seconds"]}},
    {"name": "say", "description": "Tell the person something short (what you are doing, what you see).",
     "parameters": {"type": "OBJECT", "properties": {"text": {"type": "STRING"}}, "required": ["text"]}},
    {"name": "ask_person", "description": "Stop and ask the person something, e.g. whether a street is safe to cross or"
     " which way to go. You wait for their answer.",
     "parameters": {"type": "OBJECT", "properties": {"question": {"type": "STRING"}}, "required": ["question"]}},
    {"name": "finish", "description": "End the navigation: arrived, or giving up (say why).",
     "parameters": {"type": "OBJECT", "properties": {"arrived": {"type": "BOOLEAN"}, "summary": {"type": "STRING"}},
                    "required": ["arrived", "summary"]}},
]

AGENT_PROMPT = """You are the navigator inside Pupper, a small robot dog guiding a person (often blind or low vision)
to a place outdoors. You decide; a local planner walks; a safety layer can refuse.

- Keep Pupper walking: don't spend calls on say or get_status before walking (your body says the route and the
  turns itself); call them only when something needs it.
- Google's route is your plan, not a line to trace. Call follow_path to walk the current step: it follows the
  sidewalk you see in the step's direction. When it says approaching_turn, call follow_route to walk the last
  metres to the corner (it ends the step there). path_diverges or off_course: look, then reroute or ask_person.
- follow_route walks a step straight along Google's line to its end; use it for the last metres to a turn. The local planner already steers around
  small things; you only act when it reports a problem.
- When follow_route says "stuck": call surroundings and/or look to see why, then choose: wait (people passing),
  detour a few metres to the open side and then follow_route again, reroute (the way is truly blocked), or ask_person.
- A step marked needs_person_ok goes onto or across a road. You can't see traffic: before it, ask_person whether
  it is safe, and only go on once they approve (follow_route refuses until they do).
- A step with stairs: you can't climb them. Reroute once; if the new route has them too, ask_person to carry you
  past (they will say skip).
- You walk only on sidewalk you can see; follow_route and detour enforce it (except on an approved road step).
  "no_sidewalk" means none is visible ahead: call surroundings (sidewalk_by_strip) or look, then detour toward the
  side with sidewalk, reroute, or ask_person to guide you back onto it. Never try to walk on grass or a road.
- If follow_route says battery_low, don't try to walk again: ask_person whether to stop here.
- If GPS is lost or weak, wait a little, then ask_person. Keep messages to the person short. When follow_route says
  the destination is reached, call finish with arrived true.
- Make one tool call at a time and use the results; don't invent positions."""


class RuleBrain:
    """The navigator by fixed rules: what the agent does without Gemini (or when a call fails)."""

    def __init__(self) -> None:
        self.detours = 0
        self.rerouted_for_stairs = False
        self.no_sidewalk = 0

    async def decide(self, last: dict | None) -> tuple[str, dict]:
        if last is None:
            return "follow_path", {}
        out = last.get("outcome", "")
        if out == "arrived":
            return "finish", {"arrived": True, "summary": "arrived"}
        if out == "approaching_turn":
            return "follow_route", {}  # the last metres to the corner (milestone 2: look for the turn instead)
        if out in ("reached", "segment_done", "rerouted", "waited", "said"):
            if out == "reached":
                self.detours = self.no_sidewalk = 0
            return "follow_path", {}
        if out == "detoured":
            return "follow_path", {}
        if out in ("path_diverges", "off_course"):
            if last.get("reroutes_left", 0) > 0:
                return "reroute", {}
            return "ask_person", {"question": f"I've lost the way: {last.get('detail', out)}. Can you point me back"
                                              " onto the route?"}
        if out == "needs_person_ok":
            return "ask_person", {"question": f"The next step is: {last.get('instruction', '')}. It goes onto or"
                                              " across a road, and I can't see traffic. Tell me when it is safe."}
        if out == "stairs":
            if not self.rerouted_for_stairs and last.get("reroutes_left", 0) > 0:
                self.rerouted_for_stairs = True
                return "reroute", {}
            return "ask_person", {"question": "The route takes stairs, which I can't climb. Please carry me to the top"
                                              " (or bottom), then say skip."}
        if out == "no_sidewalk":  # once: turn toward the side with more sidewalk and look again; then the person
            self.no_sidewalk += 1
            if self.no_sidewalk == 1:
                fr = last.get("sidewalk_by_strip") or {}
                left = sum(fr.get(n, 0.0) for n in vision.LEFT)
                right = sum(fr.get(n, 0.0) for n in vision.RIGHT)
                return "detour", {"bearing_deg": 60.0 if right > left else -60.0, "metres": 1.5}
            return "ask_person", {"question": "I can't see sidewalk ahead, and I only walk on sidewalk. Can you guide"
                                              " me back onto it, then say continue?"}
        if out == "stuck":
            self.detours += 1
            if self.detours <= 4:
                side = -60.0 if self.detours % 2 else 60.0
                return "detour", {"bearing_deg": side, "metres": 2.0 + 2.0 * ((self.detours - 1) // 2)}
            if self.detours == 5 and last.get("reroutes_left", 0) > 0:
                return "reroute", {}
            return "ask_person", {"question": "I can't find a way past what is in front of me. Can you guide me"
                                              " around it, or should we go another way?"}
        if out == "detour_stuck":  # counts like any other attempt: then a reroute, then the person
            self.detours += 1
            if self.detours <= 4:
                return "detour", {"bearing_deg": -last.get("bearing_deg", 60.0), "metres": 3.0}
            if self.detours == 5 and last.get("reroutes_left", 0) > 0:
                return "reroute", {}
            return "ask_person", {"question": "I can't find a way past what is in front of me. Can you guide me"
                                              " around it, or should we go another way?"}
        if out == "battery_low":
            return "ask_person", {"question": f"I have to stop: {last.get('detail', 'my battery is low')}. Can you"
                                              " carry me the rest of the way, or should we stop here?"}
        if out in ("gps_lost", "no_compass", "geofence", "reroute_failed"):
            return "ask_person", {"question": f"I stopped: {last.get('detail', out)}. Should I try again?"}
        return "ask_person", {"question": f"Something went wrong ({out}: {last.get('detail', '')}). What should I do?"}


class GeminiBrain:
    """The navigator as Gemini with function calling: AGENT_TOOLS, AGENT_PROMPT, the conversation so far."""

    def __init__(self, key: str, model: str = AGENT_MODEL, post=None) -> None:
        self.key, self.model = key, model
        self.post = post or self._post
        self.contents: list[dict] = []
        self.pending: str | None = None  # the name of the call we owe a response to

    def _post(self, body: dict) -> dict:
        req = urllib.request.Request(GEMINI_URL.format(model=self.model), data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "x-goog-api-key": self.key})
        with urllib.request.urlopen(req, timeout=LLM_TIMEOUT_S) as r:
            return json.loads(r.read().decode())

    def tell(self, text: str) -> None:
        """Something the agent should know before its next decision (the person's reply, a new start)."""
        if self.contents and self.contents[-1].get("role") == "user":  # one user turn, not two in a row
            self.contents[-1]["parts"].append({"text": text})
        else:
            self.contents.append({"role": "user", "parts": [{"text": text}]})

    async def decide(self, last: dict | None) -> tuple[str, dict]:
        if last is not None and self.pending:
            self.contents.append({"role": "user", "parts": [{"functionResponse": {"name": self.pending, "response": last}}]})
        elif last is not None:
            self.tell(json.dumps(last))
        self.pending = None
        body = {"systemInstruction": {"parts": [{"text": AGENT_PROMPT}]}, "contents": self.contents[-60:],
                "tools": [{"functionDeclarations": AGENT_TOOLS}],
                "toolConfig": {"functionCallingConfig": {"mode": "ANY"}}}
        reply = await asyncio.to_thread(self.post, body)
        content = (reply.get("candidates") or [{}])[0].get("content") or {}
        calls = [p["functionCall"] for p in content.get("parts", []) if "functionCall" in p]
        if not calls:
            raise ValueError(f"Gemini made no tool call: {json.dumps(reply)[:200]}")
        self.contents.append(content)  # as it came (thought signatures included)
        call = calls[0]
        self.pending = call["name"]
        return call["name"], dict(call.get("args") or {})


def make_brain() -> RuleBrain | GeminiBrain:
    if os.environ.get("PUPPER_NAV_BRAIN", "gemini") != "rules":
        sys_path_vision()
        from gemini_vision import api_key  # the Gemini key collapse watch uses
        key = api_key()
        if key:
            return GeminiBrain(key)
    return RuleBrain()


def sys_path_vision() -> None:
    import sys
    from pathlib import Path
    p = str(Path(__file__).resolve().parent.parent / "vision")
    if p not in sys.path:
        sys.path.insert(0, p)


async def ask_camera(robot: Robot, question: str) -> str:
    """The camera's view (as Gemini Live sees it) and a question, to Gemini: a short answer."""
    jpeg = collapse_watch.latest_frame(robot)
    if not jpeg:
        return "no camera frame"
    undistort = getattr(robot, "gemini_view", None)
    if undistort is not None:
        jpeg = await asyncio.to_thread(undistort, jpeg) or jpeg
    try:
        sys_path_vision()
        from gemini_vision import api_key, shrink
    except ImportError:
        return "can't ask about the camera here"
    key = api_key()
    if not key:
        return "no Gemini key"
    small = shrink(jpeg)
    body = {"contents": [{"role": "user", "parts": [
        {"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(small).decode()}},
        {"text": "This is the wide (about 220 degree) view from a small robot dog's camera, about 20 cm above the"
                 f" ground, outdoors. Answer in one or two short sentences: {question}"}]}]}

    def post() -> str:
        req = urllib.request.Request(GEMINI_URL.format(model=VISION_MODEL), data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "x-goog-api-key": key})
        with urllib.request.urlopen(req, timeout=LLM_TIMEOUT_S) as r:
            d = json.loads(r.read().decode())
        return "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"]).strip()

    try:
        return await asyncio.to_thread(post)
    except Exception as e:
        return f"couldn't ask about the camera ({type(e).__name__})"


ASK_CAMERA = ask_camera  # the desk tests put a fake here


def battery_pct() -> float | None:
    """The battery's charge, percent, from the robot's own script; None where there is none (a laptop)."""
    import subprocess
    from pathlib import Path

    if not Path(BATTERY_SCRIPT).exists():
        return None
    try:
        out = subprocess.run(["python3", BATTERY_SCRIPT, "--percentage_only"], capture_output=True, text=True,
                             timeout=3).stdout
        return float(out.strip())
    except (subprocess.SubprocessError, ValueError, OSError):
        return None


BATTERY = battery_pct  # the desk tests put a fake here


# ============================================================ one run of the agent
async def run_agent(robot: Robot, route_id: int) -> Result:
    R = nav.ROUTE
    brain = AGENT["brain"]
    pose = Pose(robot)

    def still_ours() -> bool:
        return bool(nav.ROUTE) and nav.ROUTE.get("id") == route_id

    def step_line(i: int) -> nav.Line:
        return nav.Line([nav.to_xy(la, lo, R["origin"]) for la, lo in R["steps"][i]["points"]])

    async def tool_call(name: str, args: dict) -> tuple[dict, str | None]:
        """Run one of the agent's tools: (result for the agent, a reason to end this run or None)."""
        i = R["waypoint"]
        if name == "get_status":
            head = nav.heading_deg(robot)
            pose.update(0.0, head)
            lat, lon = nav.GPS["lat"], nav.GPS["lon"]
            line = step_line(i) if i < len(R["steps"]) else None
            s, off = line.project(pose.x, pose.y) if line else (0.0, 0.0)
            return {"outcome": "status", "heading_deg": None if head is None else round(head),
                    "facing": None if head is None else nav.compass_word(head), "gps_accuracy_m": nav.GPS["acc_m"],
                    "gps_age_s": round(pose.fix_age(), 1), "position": [lat, lon],
                    "metres_left_on_step": round(max(0.0, line.length - s)) if line else 0,
                    "metres_off_route_line": round(off, 1), **plan_summary()}, None
        if name == "surroundings":
            ranges = local_ranges()
            named = [{"label": d["label"], "bearing_deg": round(bearing_deg(d["box"])), "close": vision.is_close(d)}
                     for d in (vision.fresh() or [])]
            return {"outcome": "surroundings", "open_m_by_bearing": {f"{b:+.0f}": round(r, 1) for b, r in ranges.items()},
                    "detected": named, "depth_sense": vision.fresh_freespace() is not None,
                    "sidewalk_by_strip": vision.surface_strips()}, None
        if name == "look":
            return {"outcome": "looked", "answer": await ASK_CAMERA(robot, str(args.get("question", "what is ahead?")))}, None
        if name == "follow_route":
            if i >= len(R["steps"]):
                return {"outcome": "arrived"}, None
            st = R["steps"][i]
            if nav.has_stairs(st):
                return {"outcome": "stairs", "instruction": st["instruction"], "reroutes_left": REROUTES_MAX - R["reroutes"]}, None
            if needs_ok(st) and i not in R["approved"]:
                return {"outcome": "needs_person_ok", "instruction": st["instruction"],
                        "detail": "ask the person whether it is safe; follow_route refuses until they approve"}, None
            line = step_line(i)
            end = line.pts[-1]

            def goal():
                s, _ = line.project(pose.x, pose.y)
                return end if line.length - s <= LOOKAHEAD_M else line.point_at(s + LOOKAHEAD_M)

            narrator = AGENT.get("narrator")
            after = sum(st["distance_m"] for st in R["steps"][i + 1:])

            def tick() -> None:
                if narrator is not None:
                    s, _ = line.project(pose.x, pose.y)
                    left = max(0.0, line.length - s)
                    narrator.tick(R["steps"], i, left, left + after)

            out = await drive(robot, pose, goal, max_s=SEGMENT_S, tol=0.5, line=line, still_ours=still_ours,
                              speed=lambda: min(SLOW_SPEED, R.get("speed", NAV_SPEED)) if args.get("slow")
                              else R.get("speed", NAV_SPEED),
                              to_go=lambda: math.hypot(end[0] - pose.x, end[1] - pose.y), on_tick=tick,
                              sidewalk_only=SIDEWALK_ONLY and not needs_ok(st))  # a road step (approved): off the sidewalk
            if out["outcome"] in ("segment_done", "reached", "stuck", "no_sidewalk") and math.hypot(end[0] - pose.x, end[1] - pose.y) <= ARRIVE_M:
                R["waypoint"] = i + 1
                if R["waypoint"] >= len(R["steps"]):
                    if narrator is not None:
                        narrator.on_arrived(R["destination"])
                    return {"outcome": "arrived", "detail": f"at {R['destination']}"}, None
                nxt = R["steps"][R["waypoint"]]
                if narrator is not None and not needs_ok(nxt):  # a road: on_gate says it, at the stop
                    narrator.on_waypoint(nxt)
                return {"outcome": "reached", "detail": f"end of step {i + 1}", "next_instruction": nxt["instruction"],
                        "next_needs_person_ok": needs_ok(nxt), "next_has_stairs": nav.has_stairs(nxt)}, None
            if out["outcome"] == "stuck":
                out["reroutes_left"] = REROUTES_MAX - R["reroutes"]
            return out, ("ended" if out["outcome"] in ("ended", "fell") else None)
        if name == "follow_path":
            if i >= len(R["steps"]):
                return {"outcome": "arrived"}, None
            st = R["steps"][i]
            if nav.has_stairs(st):
                return {"outcome": "stairs", "instruction": st["instruction"], "reroutes_left": REROUTES_MAX - R["reroutes"]}, None
            if needs_ok(st) and i not in R["approved"]:
                return {"outcome": "needs_person_ok", "instruction": st["instruction"],
                        "detail": "ask the person whether it is safe; follow_path refuses until they approve"}, None
            intent = nav_intent.intents(R["steps"])[i]
            line = step_line(i)
            last_step = i == len(R["steps"]) - 1
            narrator = AGENT.get("narrator")
            after = sum(x["distance_m"] for x in R["steps"][i + 1:])
            diverged = {"from": None}  # where walking well off the intended direction began

            def where() -> tuple[float, float, float]:
                return nav_intent.signed_offset(line, pose.x, pose.y)

            def direction() -> float:
                """The way it means to go: the route's direction here, nudged toward the line only when GPS
                is well off it (within CORRECT_M it is within GPS's own error)."""
                _, off, seg_bearing = where()
                over = abs(off) - CORRECT_M
                if over <= 0:
                    return seg_bearing
                nudge = min(CORRECT_MAX_DEG, 2.0 * over)
                return (seg_bearing - math.copysign(nudge, off)) % 360.0  # right of the line (+): turn left

            def goal():
                b = math.radians(direction())
                return pose.x + FOLLOW_AHEAD_M * math.sin(b), pose.y + FOLLOW_AHEAD_M * math.cos(b)

            def left_on_step() -> float:
                along, _, _ = where()
                return max(0.0, line.length - along)

            def until(head: float):
                along, off, _ = where()
                left = max(0.0, line.length - along)
                if abs(off) > OFF_COURSE_M:
                    return {"outcome": "off_course", "detail": f"about {abs(off):.0f} m from the route's line"}
                if intent.turn in ("straight", "end"):
                    if left <= ARRIVE_M:
                        return {"outcome": "step_end", "metres_left": round(left, 1)}
                elif left <= intent.decision_zone_m:
                    nxt = R["steps"][i + 1]
                    return {"outcome": "approaching_turn", "metres_to_turn": round(left), "turn": intent.turn,
                            "turn_words": intent.turn_words, "next_needs_person_ok": needs_ok(nxt),
                            "next_has_stairs": nav.has_stairs(nxt)}
                if abs(nav.wrap(head - direction())) > DIVERGE_DEG:
                    if diverged["from"] is None:
                        diverged["from"] = (pose.x, pose.y)
                    elif math.hypot(pose.x - diverged["from"][0], pose.y - diverged["from"][1]) > DIVERGE_M:
                        return {"outcome": "path_diverges", "detail": f"the path I can walk on leads"
                                f" {nav.compass_word(head)}, not {nav.compass_word(direction())} as the route goes"}
                else:
                    diverged["from"] = None
                return None

            def tick() -> None:
                if narrator is not None:
                    left = left_on_step()
                    narrator.tick(R["steps"], i, left, left + after)

            out = await drive(robot, pose, goal, max_s=SEGMENT_S, tol=0.0, line=line, still_ours=still_ours,
                              speed=lambda: min(SLOW_SPEED, R.get("speed", NAV_SPEED)) if args.get("slow")
                              else R.get("speed", NAV_SPEED),
                              to_go=left_on_step, on_tick=tick, until=until,
                              sidewalk_only=SIDEWALK_ONLY and not needs_ok(st))
            if out["outcome"] == "step_end":
                R["waypoint"] = i + 1
                if last_step:
                    if narrator is not None:
                        narrator.on_arrived(R["destination"])
                    return {"outcome": "arrived", "detail": f"at {R['destination']}"}, None
                nxt = R["steps"][R["waypoint"]]
                if narrator is not None and not needs_ok(nxt):
                    narrator.on_waypoint(nxt)
                return {"outcome": "reached", "detail": f"end of step {i + 1} (straight on)",
                        "next_instruction": nxt["instruction"], "next_needs_person_ok": needs_ok(nxt),
                        "next_has_stairs": nav.has_stairs(nxt)}, None
            if out["outcome"] == "segment_done":
                out["metres_left_on_step"] = round(left_on_step())
            if out["outcome"] == "stuck":
                out["reroutes_left"] = REROUTES_MAX - R["reroutes"]
            if out["outcome"] in ("off_course", "path_diverges"):
                out["reroutes_left"] = REROUTES_MAX - R["reroutes"]
            return out, ("ended" if out["outcome"] in ("ended", "fell") else None)
        if name == "detour":
            try:
                b = max(-120.0, min(120.0, float(args.get("bearing_deg", 0.0))))
                m = max(0.5, min(DETOUR_MAX_M, float(args.get("metres", 2.0))))
            except (TypeError, ValueError):
                return {"outcome": "error", "detail": "detour needs numbers: bearing_deg, metres"}, None
            head = nav.heading_deg(robot)
            if head is None:
                return {"outcome": "no_compass", "detail": "the compass (IMU) isn't reporting"}, None
            pose.update(0.0, head)
            h = math.radians(head + b)
            target = (pose.x + m * math.sin(h), pose.y + m * math.cos(h))
            line = step_line(min(i, len(R["steps"]) - 1))
            if AGENT.get("narrator") is not None:
                AGENT["narrator"].on_detour(b)
            out = await drive(robot, pose, lambda: target, speed=lambda: min(SLOW_SPEED, R.get("speed", NAV_SPEED)),
                              max_s=m / SLOW_SPEED * 3 + 10,
                              tol=DETOUR_ARRIVE_M, line=line, still_ours=still_ours,
                              sidewalk_only=SIDEWALK_ONLY and not (i < len(R["steps"]) and needs_ok(R["steps"][i])))
            if out["outcome"] == "reached":
                return {"outcome": "detoured", "detail": f"walked {m:g} m at {b:+.0f} deg"}, None
            if out["outcome"] == "stuck":
                return {**out, "outcome": "detour_stuck", "bearing_deg": b, "reroutes_left": REROUTES_MAX - R["reroutes"]}, None
            return out, ("ended" if out["outcome"] in ("ended", "fell") else None)
        if name == "reroute":
            if R["reroutes"] >= REROUTES_MAX:
                return {"outcome": "reroute_failed", "detail": f"already rerouted {REROUTES_MAX} times"}, None
            key = nav.maps_key()
            lat, lon = nav.GPS["lat"], nav.GPS["lon"]
            if AGENT.get("narrator") is not None:
                AGENT["narrator"].on_reroute()
            try:
                new = await asyncio.to_thread(nav.FETCH_ROUTE, key, lat, lon, R["destination"])
            except ValueError as e:
                return {"outcome": "reroute_failed", "detail": str(e)}, None
            R["reroutes"] += 1
            R.update(steps=new["steps"], waypoint=0, approved=[], distance_m=new["distance_m"])
            if AGENT.get("narrator") is not None:
                AGENT["narrator"].reset_steps()
            log.info("rerouted to %s: %.0f m, %d steps", R["destination"], new["distance_m"], len(new["steps"]))
            return {"outcome": "rerouted", "metres": round(new["distance_m"]), **plan_summary()}, None
        if name == "wait":
            try:
                s = max(0.0, min(WAIT_MAX_S, float(args.get("seconds", 3.0))))
            except (TypeError, ValueError):
                s = 3.0
            if AGENT.get("narrator") is not None:
                AGENT["narrator"].on_wait(s)
            end = robot.now() + s
            while robot.now() < end:
                if not still_ours() or robot.fallen:
                    return {"outcome": "ended"}, "ended"
                robot.send_speed(0, 0, 0)
                collapse_watch.hold_off(robot, 3.0)
                await robot.sleep(1.0 / LLM_CMD_RATE)
            return {"outcome": "waited", "seconds": s}, None
        if name == "say":
            text = str(args.get("text", ""))[:200]
            if AGENT.get("narrator") is not None:  # the body's own voice, as the turn-by-turn cues
                AGENT["narrator"].say(text, "turn")
            else:
                announce("nav", text, f"[navigation, not the person speaking] Say this to the person, briefly: {text}")
            return {"outcome": "said"}, None
        if name == "ask_person":
            q = str(args.get("question", "What should I do?"))[:300]
            R["question"] = q
            R["pending_ok"] = i if (i < len(R["steps"]) and needs_ok(R["steps"][i])) else None
            then = (" When they answer, call navigation with action continue and their answer as reply (or skip, if"
                    " they carried you past stairs; or stop).")
            if R["pending_ok"] is not None and AGENT.get("narrator") is not None:  # a road: the body asks it aloud
                AGENT["narrator"].on_gate(R["steps"][i])
                announce("nav", f"asking: {q}", "[navigation, not the person speaking] You reached a road and your body"
                         " already asked the person aloud to check for traffic and say when it is safe. Don't repeat"
                         f" the question; wait for their answer.{then} Only continue once they say it is safe.",
                         "QUESTION", q[:120], ORANGE, 30)
            else:
                announce("nav", f"asking: {q}", f"[navigation, not the person speaking] Ask the person: {q}{then}",
                         "QUESTION", q[:120], ORANGE, 30)
            return {"outcome": "asked"}, "asked"
        if name == "finish":
            arrived = bool(args.get("arrived"))
            summary = str(args.get("summary", ""))[:200]
            return {"outcome": "finished", "arrived": arrived, "summary": summary}, "finished"
        return {"outcome": "error", "detail": f"unknown tool {name}"}, None

    last: dict | None = None
    start = robot.now()
    for turn in range(TURNS_MAX):
        if not still_ours():
            return Result(False, "the navigation was ended")
        # No decision needed (it would stand still for a Gemini call, 1-3 s or more): walk the step at the start
        # of a run (the route's first cue is already said), and keep walking after a segment that just ran out of
        # time with nothing new. The brain hears the result with its next decision.
        # (Not after the person said something: their words go to the brain first.)
        auto = (last is None and R.pop("auto_start", False) and R["waypoint"] < len(R["steps"])) or \
               (last is not None and last.get("outcome") == "segment_done" and last.get("tool") == "follow_path")
        if auto and robot.now() - start <= JOB_MAX_S:
            log.info("navigator: follow_path {} (no decision needed)")
            last, end = await tool_call("follow_path", {})
            last["tool"] = "follow_path"
            if end == "ended":
                return Result(False, last.get("detail", "ended"))
            continue
        if robot.now() - start > JOB_MAX_S:
            last = {"outcome": "time", "detail": f"this run took over {JOB_MAX_S:.0f} s"}
            name, args = "ask_person", {"question": "We've been going a long time. Should I keep going?"}
        else:
            try:
                name, args = await brain.decide(last)
            except Exception as e:  # Gemini unreachable or confused: the rules decide this turn
                log.warning("navigator brain failed (%s); deciding by the rules this turn", e)
                AGENT.setdefault("fallback", RuleBrain())
                name, args = await AGENT["fallback"].decide(last)
                if isinstance(brain, GeminiBrain):
                    brain.pending = None
                    brain.tell(f"(You were unavailable; by the fixed rules I called {name} {json.dumps(args)}.)")
        if not still_ours():  # stopped or replaced while the brain was deciding (a Gemini call can take a while)
            robot.send_speed(0, 0, 0)
            return Result(False, "the navigation was ended")
        log.info("navigator: %s %s", name, json.dumps(args)[:160])
        robot.send_speed(0, 0, 0)
        last, end = await tool_call(name, args)
        last["tool"] = name
        if end == "asked":
            if isinstance(brain, GeminiBrain):
                brain.contents.append({"role": "user", "parts": [{"functionResponse": {"name": name, "response": last}}]})
                brain.pending = None
            return Result(True, f"asked the person: {R['question']}")
        if end == "finished":
            dest = R["destination"]
            nav.ROUTE.clear()
            arrived = last["arrived"]
            narrator = AGENT.get("narrator")
            if arrived and narrator is not None and not narrator.last_text.startswith("We've arrived"):
                narrator.on_arrived(dest)
            text = f"arrived at {dest}" if arrived else f"stopped navigating to {dest}: {last['summary']}"
            told = " Your body already said so aloud: don't repeat it." if arrived else " Tell the person in one short sentence."
            announce("nav", text, f"[navigation, not the person speaking] {'You arrived' if arrived else 'You stopped'}"
                     f" ({last['summary'] or dest}).{told}",
                     "ARRIVED" if arrived else "STOPPED", text[:120], GREEN if arrived else ORANGE)
            return Result(arrived, text)
        if end == "ended":
            return Result(False, last.get("detail", "ended"))
    R["question"] = "I've made many decisions without getting there. Should I keep going?"
    announce("nav", R["question"], f"[navigation, not the person speaking] Ask the person: {R['question']}")
    return Result(False, "too many decisions in one run")


async def start_run(robot: Robot, intro: str, opening=None) -> Result:
    """Queue one run of the agent (until it finishes or asks the person). opening(narrator): what the body
    says out loud as the run starts (the route's first cue, the turn the person just approved, ...)."""
    R = nav.ROUTE
    if robot.fallen:
        return Result(False, FELL_MESSAGE)
    if not vision.eyes_alive():
        return Result(False, "my eyes service is not running (vision/eyes.py), so I can't see obstacles; I won't walk a"
                             " route blind. Start it and ask again")
    pos, head, why = nav.where_now(robot)
    if pos is None:
        return Result(False, f"can't walk the route: {why}")
    note = await prepare_to_move(robot)
    vision.wake()
    state = robot.state_after_queue
    walker = robot.walking_controller(state)
    then = state if walker != LOCOMOTION_CONTROLLER else LOCOMOTION
    route_id = R["id"]
    R["question"] = ""

    async def job() -> Result:
        if robot.fallen:
            return Result(False, FELL_MESSAGE)
        res = await robot.switch_to(walker)
        if not res.ok:
            return res
        R["running"] = True
        if opening is not None and AGENT.get("narrator") is not None:
            opening(AGENT["narrator"])
        try:
            return await run_agent(robot, route_id)
        finally:
            robot.send_speed(0, 0, 0)
            if nav.ROUTE and nav.ROUTE.get("id") == route_id:
                nav.ROUTE["running"] = False

    queued = await robot.queue(f"navigate to {R['destination']}", job, JOB_MAX_S, then=then)
    if queued.ok:
        R["running"] = True  # from now, not from when the job starts: a second continue must not queue another run
    return with_note(f"{note} {intro}", queued)


# ============================================================ the tools Gemini Live calls
async def navigate(robot: Robot, destination: str) -> Result:
    global _route_ids
    dest = " ".join(str(destination or "").split()).strip(".!? ")
    if not dest:
        return Result(False, "where to? e.g. navigate(destination='Green Library, Stanford')")
    key = nav.maps_key()
    if not key:
        return Result(False, "I have no Google Maps key (~/.config/gemini-pupper/maps_api_key, with the Routes API"
                             " enabled), so I can't get directions")
    battery = await asyncio.to_thread(BATTERY)
    if battery is not None and battery < START_MIN_PCT:
        return Result(False, f"my battery is at {battery:.0f}%, and I need at least {START_MIN_PCT:.0f}% to start a"
                             " walk. Please charge me first")
    if nav.ROUTE.get("running"):
        return Result(False, f"I'm navigating to {nav.ROUTE['destination']}; call navigation with action stop first")
    nav.ROUTE.clear()
    pos, head, why = nav.where_now(robot)
    if pos is None:
        return Result(False, f"can't navigate: {why}")
    fix = dict(nav.GPS)
    try:
        route = await asyncio.to_thread(nav.FETCH_ROUTE, key, fix["lat"], fix["lon"], dest)
    except ValueError as e:
        return Result(False, f"couldn't get a route to {dest}: {e}")
    if route["distance_m"] > nav.MAX_ROUTE_M:
        return Result(False, f"the route Google found to '{dest}' is {nav.say_distance(route['distance_m'])}, more than I"
                             f" walk ({nav.say_distance(nav.MAX_ROUTE_M)}). Is that the right place? Ask for a nearer or"
                             " more exact name")
    _route_ids += 1
    nav.ROUTE.update(destination=dest, steps=route["steps"], waypoint=0, id=_route_ids, running=False, question="",
                     origin=(fix["lat"], fix["lon"]), distance_m=route["distance_m"], approved=[], reroutes=0,
                     pending_ok=None, speed=AGENT.get("speed", NAV_SPEED), auto_start=True)
    AGENT.update(brain=make_brain(), history=[],
                 narrator=nav_narration.Narrator(robot, needs_ok, AGENT.get("level", nav_narration.DEFAULT_LEVEL)))
    AGENT.pop("fallback", None)
    brain = AGENT["brain"]
    if isinstance(brain, GeminiBrain):
        brain.tell(f"Take the person to {dest}. Google's route: {json.dumps(plan_summary())}")
    log.info("route to %s: %.0f m, %d steps; navigator: %s", dest, route["distance_m"], len(route["steps"]),
             type(brain).__name__)
    walk_min = route["distance_m"] / NAV_SPEED / 60.0
    short = (battery is not None and battery < walk_min * DRAIN_PCT_PER_MIN + RESERVE_PCT)
    stairs = [str(k + 1) for k, st in enumerate(route["steps"]) if nav.has_stairs(st)]
    roads = [str(k + 1) for k, st in enumerate(route["steps"]) if needs_ok(st)]
    intro = (f"Route to {dest}: {nav.say_distance(route['distance_m'])} in {len(route['steps'])} steps. First: "
             f"{route['steps'][0]['instruction']}. I walk it myself, steering around things in the way, and tell you"
             " how it goes; I ask the person before any road" + (f" (steps {', '.join(roads)})" if roads else "")
             + (f", and step {', '.join(stairs)} takes stairs, which I can't climb" if stairs else "") + "."
             + (f" Warning: my battery is at {battery:.0f}% and this is about {walk_min:.0f} minutes of walking for me;"
                f" it probably won't last the whole way. I'll stop and tell you if it gets below {STOP_PCT:.0f}%."
                if short else ""))
    return await start_run(robot, intro, lambda n: n.on_start(nav.ROUTE["steps"], 0))


def where_sentence(robot: Robot) -> str:
    """Where we are, as one or two sentences for someone who can't see: the street, the way we face, the next
    turn and how far to go, in steps."""
    R = nav.ROUTE
    say = nav_narration
    i = min(R["waypoint"], len(R["steps"]) - 1)
    st = R["steps"][i]
    head = nav.heading_deg(robot)
    street = say.street_of(st)
    out = ("We're on " + street if street else "We're") + (f", heading {nav.compass_word(head)}" if head is not None else "") + "."
    fix, why = nav.gps_fix(robot)
    left = st["distance_m"]
    if fix is not None:
        line = nav.Line([nav.to_xy(la, lo, R["origin"]) for la, lo in st["points"]])
        s, _ = line.project(*nav.to_xy(fix["lat"], fix["lon"], R["origin"]))
        left = max(0.0, line.length - s)
    if i + 1 < len(R["steps"]):
        when = say.steps_phrase(left)
        turn = say.turn_phrase(R["steps"][i + 1])
        out += f" We {turn} now." if when == "now" else f" {say.sentence(when)[:-1]} we {turn}."
    else:
        out += " " + say.sentence(f"{R['destination']} is {say.steps_phrase(left).replace('now', 'right here')}")
    total = left + sum(x["distance_m"] for x in R["steps"][i + 1:])
    out += f" About {int(round(total / say.STEP_M / 10.0) * 10)} steps to go."
    if fix is None:
        out += f" ({why}.)"
    elif fix["acc_m"] is not None and fix["acc_m"] > 10:
        out += f" My GPS is rough here, about {fix['acc_m']:.0f} metres."
    if not R.get("running") and R.get("question"):
        out += f" I'm waiting for you: {R['question']}"
    return out


async def navigation(robot: Robot, action: str, reply: str = "") -> Result:
    R = nav.ROUTE
    narrator = AGENT.get("narrator") if R else None
    if action in ("slower", "faster"):  # settings: fine mid-walk (the planner reads them every tick)
        now = R.get("speed", AGENT.get("speed", NAV_SPEED)) if R else AGENT.get("speed", NAV_SPEED)
        k = min(range(len(SPEED_LEVELS)), key=lambda j: abs(SPEED_LEVELS[j] - now))
        k = max(0, k - 1) if action == "slower" else min(len(SPEED_LEVELS) - 1, k + 1)
        AGENT["speed"] = SPEED_LEVELS[k]
        if R:
            R["speed"] = SPEED_LEVELS[k]
        edge = (" (that's my slowest)" if k == 0 and action == "slower" else
                " (that's my fastest for guiding)" if k == len(SPEED_LEVELS) - 1 and action == "faster" else "")
        return Result(True, f"walking {'slower' if action == 'slower' else 'faster'} now, at {SPEED_LEVELS[k]:g} m/s{edge}."
                            " Confirm in a few words")
    if action == "facing_north":  # "you're facing north now": the compass is set from here (moves nothing)
        yaw = await nav.calibrate_north(robot, "the person said it faces north")
        if yaw is None:
            return Result(False, "I can't set my compass: my IMU isn't reporting (is the robot stack running?)")
        return Result(True, "compass set: I'm facing north now. Confirm in a few words")
    if action in ("quieter", "more_detail"):
        level = AGENT.get("level", nav_narration.DEFAULT_LEVEL)
        k = nav_narration.LEVELS.index(level) + (-1 if action == "quieter" else 1)
        level = nav_narration.LEVELS[max(0, min(len(nav_narration.LEVELS) - 1, k))]
        AGENT["level"] = level
        if narrator is not None:
            narrator.level = level
        what = {"quiet": "only turns, roads and arriving", "normal": "turns, arriving, detours and things close by",
                "detailed": "everything, with a reminder of where we are every 50 metres or so"}[level]
        return Result(True, f"narration is now {level}: I'll say {what}. Confirm in a few words")
    if action == "stop":
        if not R:
            return Result(True, "there was no route to stop")
        dest = R["destination"]
        running = R.get("running")
        R.clear()  # the running job sees it on its next tick and stands still
        if running:
            robot.send_speed(0, 0, 0)
        return Result(True, f"route to {dest} ended" + ("; I stopped walking" if running else ""))
    if not R:
        return Result(False, "there is no route; ask where to go and call navigate")
    if action == "status":
        return Result(True, f"Say this to the person: {where_sentence(robot)}")
    if R.get("running"):
        return Result(True, "I'm already navigating; you will be told how it goes")
    brain = AGENT["brain"]
    if action == "skip":
        i = R["waypoint"]
        R["waypoint"] = i + 1
        if R["waypoint"] >= len(R["steps"]):
            dest = R["destination"]
            R.clear()
            return Result(True, f"skipped the last step: that was the end of the route to {dest}")
        if isinstance(brain, GeminiBrain):
            brain.tell(f"The person carried you past step {i + 1} (or asked to skip it); you are now at step {i + 2}.")
        k = R["waypoint"]
        return await start_run(robot, f"Skipped step {i + 1}. Going on: {R['steps'][k]['instruction']}.",
                               lambda n: n.on_start(nav.ROUTE["steps"], k))
    if action == "continue":
        words = " ".join(str(reply or "").split())[:300]
        opening = None
        if R.get("pending_ok") is not None:  # the person said go: the road step is approved
            k = R["pending_ok"]
            R["approved"].append(k)
            R["pending_ok"] = None
            opening = lambda n: n.on_waypoint(nav.ROUTE["steps"][k])  # noqa: E731  "turn left now onto Serra Street"
        if isinstance(brain, GeminiBrain):
            brain.tell(f"The person answered: {words or 'continue'}")
        plain = not words or re.fullmatch(r"(?i)\W*(yes|yeah|ok(ay)?|go( on| ahead)?|continue|it'?s (safe|clear)( to cross)?|"
                                          r"safe|clear|all clear|you can go|let'?s go)\W*(,?\s*(go|now|please))?\W*", words)
        R["auto_start"] = bool(plain)  # a plain go-ahead: walk at once; anything else: the brain reads it first
        return await start_run(robot, "Going on" + (f" (the person said: {words})" if words else "") + ".", opening)
    return Result(False, f"unknown action '{action}'; it is one of continue, skip, status, slower, faster, quieter,"
                         " more_detail, stop")


@tool(
    "navigate",
    "Walk the person to a place outdoors: 'take me to Green Library', 'walk me to the bookstore'. You get Google's"
    " walking route and walk it yourself, steering around things in the way and rerouting if it is blocked. You"
    " are told how it goes, and asked before any road (you can't see traffic). It needs GPS (outdoors), so not"
    " for finding things in a room (that is find).",
    destination=Param("string", "Where to, as you would type it into Google Maps: 'Green Library, Stanford'."),
)
async def navigate_tool(robot: Robot, destination: str) -> Result:
    return await navigate(robot, destination)


@tool(
    "navigation",
    "The navigation in progress. 'continue': go on after you asked the person something; pass their answer as"
    " reply (for a road: only once they say it is safe). 'skip': they carried you past a step (stairs). 'status':"
    " 'where are we?', 'how far is it?': gives a sentence to say. 'slower' / 'faster': walking speed (works while"
    " walking). 'quieter' / 'more_detail': how much you say along the way ('talk less', 'more detail')."
    " 'facing_north': the person says you are facing north now (sets your compass; works with no route)."
    " 'stop': end it.",
    action=Param("string", "continue, skip, status, slower, faster, quieter, more_detail, facing_north or stop.",
                 enum=["continue", "skip", "status", "slower", "faster", "quieter", "more_detail", "facing_north",
                       "stop"]),
    reply=Param("string", "What the person said, for continue: 'it's safe, go', 'go left around the bench'.", required=False),
)
async def navigation_tool(robot: Robot, action: str, reply: str = "") -> Result:
    return await navigation(robot, action, reply)
