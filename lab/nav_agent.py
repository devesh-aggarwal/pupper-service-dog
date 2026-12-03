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
                    route (GEOFENCE_M), never walking a stairs step, the crossing gate: before a step onto
                    or across a road Pupper stops, facing the road, and watches for traffic itself
                    (crossing_gate: the camera sees both ways at once), tells the person to wait while there
                    is any, and crosses only after CLEAR_LOOKS clear looks in a row; when it can't see the
                    road well enough to tell, it asks the person as before. The grass rule: it never steps
                    onto grass the eyes service's segmenter sees (vision.grass_strips; PUPPER_GRASS=off turns
                    it off; "the grass is fine" lifts it until the next turn; lifted on a road step that was
                    checked clear or the person approved). Grass at the feet closes that way to the planner,
                    grass ahead is a soft wall; only grass ahead: "grass_ahead". No surface data (no model,
                    stale posts): the rule stays out of the way. And "arrived" only near the route's end.
                    (The old sidewalk-only rule is still there, off unless PUPPER_SIDEWALK_ONLY=on.)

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
import fisheye_geom
import haptic_leash
import nav_intent
import nav_narration
import navigation as nav
import vision
from blind_mode import GREEN, OPEN_M, ORANGE, SECTORS, announce, bearing_deg, sector_ranges
from part3_follow import prepare_to_move
from robot_api import FELL_MESSAGE, LLM_CMD_RATE, LOCOMOTION, LOCOMOTION_CONTROLLER, Result, Robot, with_note
from tool_registry import Param, tool

log = logging.getLogger("navigation")

# ---- the local planner
NAV_SPEED = 0.5  # m/s, the default walking speed (1.0 m/s ran into a wall on 2026-12-01 with stale depth:
#                   back to 0.5 until fresh depth is proven in the field; "faster" still goes up to 1.0)
SLOW_SPEED = 0.5  # m/s, for detours, the walk up to a corner, and "walk slowly (crowded)"
CRAWL_SPEED = 0.3  # m/s, the least it walks at while it walks at all (something close in the way it goes)
FOLLOW_AHEAD_M = 20.0  # follow_path aims this far along the way it means to go (a direction, not a point)
CORRECT_M = 8.0  # follow_path: GPS more than this off the route's line nudges the direction back toward it
CORRECT_MAX_DEG = 20.0  # ... by at most this much (under CORRECT_M, GPS is within its own error: ignored)
OFF_COURSE_M = 25.0  # follow_path: farther than this from the line: stop and say so
DIVERGE_DEG = 60.0  # follow_path: walking more than this off the intended direction ...
DIVERGE_M = 10.0  # ... for this far: the path goes somewhere else; stop and say so
# ---- junctions: finding the turn by what it sees (approach_turn, inspect_junction, take_turn, continue_past)
WALL_M = 3.0  # approach_turn: a side strip this close is a wall, hedge or building line beside the path ...
GAP_M = 3.5  # ... and one this open, after a wall, is an opening (a path going off that way) ...
GAP_RUN_M = 0.4  # ... when it stays open for this far of walking (a 3 m path is open in the strip for under 1 m:
#                   the strip is the nearest of three rays across 24 deg; measured in the desk tests' streets)
SIDE_RANGE_CAP_M = 10.0  # side ranges are read uncapped (the planner's are capped at 2 m) up to this
CORNER_M = 3.0  # within this of the step's end by GPS, with no opening seen: look anyway (at_gps_corner)
MISSED_M = 15.0  # this far past the step's end without a turn: missed it
TURN_GPS_M = 8.0  # inspect_junction: a path on the expected side counts as the turn only this close to it by GPS
CONFIDENT = 0.6  # ... and the vision model's confidence in it at least this
CONTINUE_M = 5.0  # "not this one": walk on this far, then look again ...
JUNCTION_TRIES = 3  # ... at most this many times per turn
CONTINUE_MAX_M = 15.0  # continue_past walks at most this far
TURN_TOL_DEG = 10.0  # take_turn: turned when facing within this of the new step's direction
TURN_MAX_S = 10.0  # ... or gives up after this long
LOOK_AROUND_DEG = 45.0  # inspect_junction: for a turn sharper than 60 deg, turn this far toward it to look
# Looking while walking: within JUNCTION_LOOK_M of the turn by GPS, approach_turn asks the camera about the junction
# every LOOK_EVERY_S without stopping (each answer takes 1-4 s), so inspect_junction usually has an answer at
# hand (at most VIEW_FRESH_S old) and needn't stand still for one. A path the camera says starts right beside it
# is an opening, like a gap in the wall.
JUNCTION_LOOK_M = 12.0
LOOK_EVERY_S = 3.0
VIEW_FRESH_S = 4.0
GPS_CORNER_WALK_M = 2.0  # take_turn at a corner only GPS found (no gap, no camera): walk this much further first
RELOCATE_WEIGHT = 0.7  # take_turn: how far a confirmed corner pulls the position (and the GPS-error estimate)
PATH_KINDS = {"sidewalk", "path", "crosswalk"}  # what the vision model calls a way to walk (not road, driveway, stairs)
SPEED_LEVELS = [0.3, 0.4, 0.5, 0.65, 0.8, 1.0]  # "slower" / "faster" step through these (1.0: the fastest for guiding)
LOOKAHEAD_M = 6.0  # following the route: aim this far along its line (more than GPS's few metres of noise)
ARRIVE_M = 5.0  # within this of a waypoint (about GPS's accuracy): reached
ARRIVE_END_M = 3.0  # ... and of the destination itself (the walk's end: "we've arrived" 5 m short was too early)
ARRIVE_DEST_M = 15.0  # finish(arrived) is refused farther than this from the route's end
DETOUR_ARRIVE_M = 1.0  # a detour's subgoal is reached by dead reckoning, so closer
CLEAR_M = 1.0  # a direction open less than this is not walked into
SIDE_M = 0.5  # ... nor one whose neighbouring strips are closer than this (room for the body)
TURN_IN_PLACE_DEG = 70.0  # facing farther off than this: turn in place first (less: curve while walking;
#                          at 35 deg, noisy depth flipping the best way stopped it to turn again and again)
STEER_GAIN = 1.5  # deg/s of turn per degree off, while walking
MAX_STEER_DEG_S = 45.0  # the sharpest curve while walking
STEER_SMOOTH = 0.3  # the way it steers follows the planner's choice this much per tick (a noisy choice doesn't jerk it)
STOP_MARGIN_M = 0.6  # the walking speed scales from 0 at this much clear space ahead to full at OPEN_M
REACT_S = 0.5  # ... and never faster than what is clear, less the margin, over (the depth frame's age + this)
# Seeing: the walk fails closed. On 2026-12-01 a depth summary too old to use counted as "every way 2 m open", and
# Pupper walked into a wall at 0.6 m/s with no depth at all (34 of its 60 walking seconds were blind). Now:
DEPTH_SLOW_AGE_S = 2.0  # a depth frame older than this: crawl at most (CRAWL_SPEED) ...
DEPTH_STALE_S = 2.5  # ... older than this (vision.FREESPACE_FRESH_S), or none: no step forward, only turning in place
BLIND_S = 5.0  # no usable depth this long: stop and report no_depth (the navigator waits, then asks the person)
TURNED_SINCE_DEG = 25.0  # turned more than this since the depth frame was taken: its strips point elsewhere now, so
#                          crawl at most until a new one comes
ACCEL = 1.0  # m/s per second, speeding up (slowing down is at once)
STUCK_S = 15.0  # nothing open (or the supervisor's stop) this long: report stuck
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
REASK_S = 20.0  # a question to the person nobody answers is asked once more after this long
# The old sidewalk rule (walk only where the segmenter sees sidewalk): off unless PUPPER_SIDEWALK_ONLY=on. It
# kept Pupper off campus's brick, plazas and dirt paths too; the grass rule below is what it was for.
SIDEWALK_ONLY = os.environ.get("PUPPER_SIDEWALK_ONLY", "off") == "on"
NOT_SIDEWALK_M = 0.6  # a strip that isn't sidewalk reads this open: under CLEAR_M (never walked into), over
#                       SIDE_M (a lawn beside a narrow sidewalk still leaves room for the body)
NO_SIDEWALK_S = 5.0  # no sidewalk in any strip ahead this long: stop and report no_sidewalk
# The grass rule (on unless PUPPER_GRASS=off): never step onto grass; any other surface is fine. Grass at the
# feet closes that way (GRASS_CLOSED_M: never walked into); grass 1-3 m ahead is a soft wall (GRASS_SOFT_M:
# open, but the planner prefers ways without it), so it curves away from a lawn while still walking.
NO_GRASS = os.environ.get("PUPPER_GRASS", "on") != "off"
GRASS_CLOSED_M = 0.6
GRASS_SOFT_M = 1.2
GRASS_AHEAD_S = 5.0  # only grass ahead this long: stop and report grass_ahead (the person can say it's fine)
AUTO_DETOURS = 2  # stuck: this many sidesteps by the rules, with no Gemini call and no stop, before it is asked
# The crossing gate: at a road Pupper watches for traffic itself, and crosses when it is clear (crossing_gate).
CROSS_FRAME_GAP_S = 0.7  # one look is two camera frames this far apart: moving and parked look alike in one
CROSS_LOOK_GAP_S = 0.5  # between two looks
CLEAR_LOOKS = 3  # this many looks in a row must say clear before it crosses ...
CLEAR_CONFIDENCE = 0.7  # ... each at least this sure ...
LOOK_FRESH_S = 4.0  # ... and answered within this of its second frame (an older answer is about a road that was)
CROSS_FAILS_MAX = 3  # looks in a row with no answer, or an unsure one: stop trying and ask the person
CROSS_WAIT_MAX_S = 120.0  # no gap in the traffic this long: ask the person whether to keep waiting (not to cross)
TRAFFIC_SAY_S = 10.0  # "still traffic, keep waiting" this often
TRAFFIC_PX = 768  # the long side sent for a traffic look: the whole undistorted view (700 px wide), where the
#                   other camera questions shrink to 512 (cross traffic is small, at the far left and right)
# The road check: a step is a road step when it crosses something, or turns onto a named road.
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
HAPTIC = haptic_leash.NavHaptics()  # the cues felt in the leash handle (turns, roads, things in the way, arrival)
_route_ids = 0


class NavLog:
    """What a walk did, for reading after a field test: one JSON line a second while walking (speed sent, heading,
    GPS, how old the depth sense is, the depth ranges, the grass, and why it slowed or stopped), one per
    navigator call with its outcome, the junction decisions with what was seen, and a camera frame every
    FRAME_EVERY_S. Written to $PUPPER_NAV_LOG_DIR (robot/start.sh sets ~/pupper-logs, which survives a reboot);
    off when that isn't set (the desk tests)."""

    FRAME_EVERY_S = 2.0
    MAX_FRAMES = 3000  # a day's frames at most (about 60 MB at SNAP_PX)
    SNAP_PX = 480  # frames saved this wide, the detector's boxes drawn on (the stream's 1400 px was about 50 KB each)

    def __init__(self) -> None:
        d = os.environ.get("PUPPER_NAV_LOG_DIR", "")
        self.dir = os.path.expanduser(d) if d else ""
        self.on = bool(self.dir)
        self.frame_at = -1e9
        self.frames = 0
        self.snap_at: dict[str, float] = {}

    def write(self, kind: str, **fields) -> None:
        if not self.on:
            return
        import time as _time

        try:
            os.makedirs(self.dir, exist_ok=True)
            rec = {"t": round(_time.time(), 2), "kind": kind, **fields}
            with open(os.path.join(self.dir, f"nav-{_time.strftime('%Y%m%d')}.jsonl"), "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
        except OSError as e:
            log.warning("nav log off: %s", e)
            self.on = False

    def tick(self, robot, pose, *, vx, wz, head, goal_rel, choice, ranges, grass, why) -> None:
        R = nav.ROUTE
        age = vision.freespace_age()
        self.write("walk", tool=R.get("tool_now"), step=R.get("waypoint"), vx=round(vx, 2), wz=round(wz, 1),
                   head=None if head is None else round(head), goal_rel=round(goal_rel), choice=None if choice is None
                   else round(choice), x=round(pose.x, 1), y=round(pose.y, 1), gps=[nav.GPS["lat"], nav.GPS["lon"]],
                   fix_age=round(pose.fix_age(), 1), depth_age=None if age == float("inf") else round(age, 2),
                   ranges={f"{b:+.0f}": round(r, 1) for b, r in ranges.items()}, grass=grass, why=why)
        if robot.now() - self.frame_at >= self.FRAME_EVERY_S and self.frames < self.MAX_FRAMES:
            self.frame_at = robot.now()
            jpeg = collapse_watch.latest_frame(robot)
            if jpeg:
                import time as _time

                name = f"{_time.strftime('%Y%m%d-%H%M%S')}-{self.frames:04d}.jpg"
                self.frames += 1
                asyncio.ensure_future(asyncio.to_thread(self._save, name, jpeg, vision.fresh() or []))
                self.write("frame", file=f"frames/{name}", grass=grass, ranges={f"{b:+.0f}": round(r, 1) for b, r in ranges.items()})

    def snap(self, robot, kind: str, every: float = 0.0, **fields) -> None:
        """For guide mode and the fall watch: a line of ``kind`` with ``fields``, and the camera frame now (its
        name in the line's "file"); at most one of each kind every ``every`` seconds."""
        if not self.on or robot.now() - self.snap_at.get(kind, -1e9) < every:
            return
        self.snap_at[kind] = robot.now()
        jpeg = collapse_watch.latest_frame(robot) if self.frames < self.MAX_FRAMES else None
        if jpeg:
            import time as _time

            name = f"{_time.strftime('%Y%m%d-%H%M%S')}-{self.frames:04d}-{kind}.jpg"
            self.frames += 1
            fields["file"] = f"frames/{name}"
            asyncio.ensure_future(asyncio.to_thread(self._save, name, jpeg, vision.fresh() or []))
        self.write(kind, **fields)

    def _save(self, name: str, jpeg: bytes, boxes: list = ()) -> None:
        path = os.path.join(self.dir, "frames", name)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            try:  # SNAP_PX wide, with the detector's boxes and labels on it
                import io

                from PIL import Image, ImageDraw

                im = Image.open(io.BytesIO(jpeg)).convert("RGB")
                im.thumbnail((self.SNAP_PX, self.SNAP_PX))
                draw, (w, h) = ImageDraw.Draw(im), im.size
                for d in boxes:
                    x, y, bw, bh = d["box"]
                    draw.rectangle([x * w, y * h, (x + bw) * w, (y + bh) * h], outline=(255, 64, 0), width=2)
                    draw.text((x * w + 2, y * h + 1), f"{d['label']} {d['score']:.2f}", fill=(255, 255, 0))
                im.save(path, "JPEG", quality=70)
            except Exception:  # no PIL, or a frame PIL can't read: the frame as it came
                with open(path, "wb") as f:
                    f.write(jpeg)
        except OSError:
            pass


NAV_LOG = NavLog()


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
        self.bias = (0.0, 0.0)  # how far GPS reads off the truth (east, north), learnt at confirmed corners

    def gps_xy(self) -> tuple[float, float] | None:
        """The latest fix in route metres, less the GPS-error estimate."""
        if nav.GPS["lat"] is None:
            return None
        fx, fy = nav.to_xy(nav.GPS["lat"], nav.GPS["lon"], nav.ROUTE["origin"])
        return fx - self.bias[0], fy - self.bias[1]

    def relocate(self, x: float, y: float, weight: float = RELOCATE_WEIGHT) -> float:
        """At a confirmed landmark (a corner Pupper turned at): we are about at (x, y). Pull the position there,
        and learn how far GPS reads off, so later fixes don't drag it back. The correction, metres."""
        moved = math.hypot(x - self.x, y - self.y) * weight
        self.x += weight * (x - self.x)
        self.y += weight * (y - self.y)
        raw = self.gps_xy()
        if raw is not None:
            gx, gy = raw[0] + self.bias[0], raw[1] + self.bias[1]  # the fix as it came
            self.bias = (self.bias[0] + weight * (gx - self.bias[0] - x), self.bias[1] + weight * (gy - self.bias[1] - y))
        return moved

    def update(self, vx: float, heading: float | None) -> None:
        now = self.robot.now()
        dt, self.last = now - self.last, now
        if heading is not None and vx and dt > 0:
            h = math.radians(heading)
            self.x += vx * dt * math.sin(h)
            self.y += vx * dt * math.cos(h)
        if nav.GPS["lat"] is not None and nav.GPS["time"] != self.fix_time:
            self.fix_time = nav.GPS["time"]
            fx, fy = self.gps_xy()
            self.x += GPS_BLEND * (fx - self.x)
            self.y += GPS_BLEND * (fy - self.y)

    def fix_age(self) -> float:
        return self.robot.now() - nav.GPS["time"] if nav.GPS["lat"] is not None else float("inf")


# ============================================================ the local planner
def local_ranges() -> dict[float, float]:
    """How far each direction is open, metres, by its bearing from straight ahead (+ right): the depth
    strips, with any close named thing the detector sees closing its direction. With no fresh depth summary every
    direction is 0: unknown is not open (it used to read 2 m open, and Pupper walked into a wall that way)."""
    strips = vision.fresh_freespace()
    named = sector_ranges(strips)
    ranges = {b: (named[n] if strips is not None else 0.0) for n, b in SECTORS}  # no depth: nothing is known open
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


def grass_ranges(ranges: dict[float, float], grass: dict | None) -> dict[float, float]:
    """The grass rule on the planner's ranges: grass at the feet closes that way, grass ahead makes it a soft wall."""
    if not grass:
        return ranges
    out = dict(ranges)
    for n, b in SECTORS:
        g = grass.get(n) or {}
        if g.get("feet", 0.0) >= vision.GRASS_MIN:
            out[b] = min(out[b], GRASS_CLOSED_M)
        elif g.get("ahead", 0.0) >= vision.GRASS_MIN:
            out[b] = min(out[b], GRASS_SOFT_M)
    return out


def grass_out(robot: Robot, grass: dict | None, walked: float, why: str) -> dict:
    """Stop, and the outcome the agent gets when the grass rule is what stops the walk."""
    robot.send_speed(0, 0, 0)
    return {"outcome": "grass_ahead", "detail": f"{why}: I don't walk on grass (the person can say the grass is fine)",
            "walked_m": round(walked, 1),
            "grass_by_strip": {n: g.get("feet", g.get("ahead")) for n, g in (grass or {}).items()}}


def grass_toward(grass: dict | None, choice: float) -> bool:
    """Would a step toward choice (deg, + right) land on grass (the strip's ground at the feet)?"""
    if not grass:
        return False
    name = min(SECTORS, key=lambda nb: abs(nb[1] - choice))[0]
    return (grass.get(name) or {}).get("feet", 0.0) >= vision.GRASS_MIN


def walked_since(ranges: dict[float, float], metres: float) -> dict[float, float]:
    """The depth strips as they are now, not when their frame was taken: Pupper has walked `metres` straight on since,
    so a thing that far ahead is that much nearer (straight ahead fully, a strip b degrees off by cos b). An open
    strip shrinks too: "nothing within 2 m" a metre ago is only "nothing within 1 m" now."""
    if metres <= 0:
        return ranges
    return {b: max(0.0, r - metres * max(0.0, math.cos(math.radians(b)))) for b, r in ranges.items()}


def side_ranges(max_age_s: float = 4.0) -> dict[float, float] | None:
    """How far each strip is open, metres, by bearing (+ right), uncapped up to SIDE_RANGE_CAP_M (the planner's
    ranges stop at 2 m, too short to tell a wall beside the path from an opening): for finding side paths.
    None without a depth summary at most max_age_s old (looking sideways, an older one still says where a wall
    is; the field test's 1 Hz depth was often past the planner's 2.5 s, and junctions never got any)."""
    strips = vision.fresh_freespace(max_age_s)
    if strips is None:
        return None
    out = {}
    for n, b in SECTORS:
        st = next((x for x in strips if x["name"] == n), None)
        if st is None:
            continue
        if st.get("closest_m") is not None:
            out[b] = min(SIDE_RANGE_CAP_M, st["closest_m"])
        elif st.get("nearness") is not None:  # Lab 5's row of the nearest base -> metres (the measured camera)
            out[b] = min(SIDE_RANGE_CAP_M, fisheye_geom.floor_m(st["nearness"]))
    return out or None


def choose_heading(goal_rel: float, ranges: dict[float, float], side: float = 0.0,
                   prefer: dict[float, float] | None = None, *, clear: float = CLEAR_M,
                   side_m: float = SIDE_M, unknown: frozenset | set = frozenset()) -> float | None:
    """Which way to walk, relative to straight ahead (+ right), to make progress toward a goal at goal_rel
    through what is open; None when nothing is. Straight at the goal when that is open; otherwise the open
    direction that leads closest to it. side (+1 right, -1 left): going around something on that side
    already, keep to it while it is open (else turning one way, then the other, rocks it in place). clear,
    side_m: how open a direction and its neighbours must be (guide mode asks for more: a person follows). unknown:
    the bearings nothing has looked at (vision.unknown_strips: the sides, while the phone's LiDAR is the depth sense).
    Never walked toward, but beside a direction that is open they leave room for the body: a step toward +30 deg
    turns Pupper that way, so the phone sees the side before the body gets there (the supervisor still stops a
    step at anything close ahead)."""
    if abs(goal_rel) > 75.0:  # the goal is behind: turn toward it in place first (the strips only see ahead)
        return goal_rel

    def room(b: float) -> bool:
        """Open ahead that way, and room for the body on both sides of it (the next strips over)."""
        near = [r for s, r in ranges.items() if 0 < abs(s - b) <= 30.0 and s not in unknown]
        return b not in unknown and ranges[b] >= clear and all(r >= side_m for r in near)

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
                no_grass: bool = False, until=None, heading=None, clear_m: float = CLEAR_M,
                side_m: float = SIDE_M, speed_window_deg: float = 30.0, stop_margin_m: float = STOP_MARGIN_M,
                min_walk: float = 0.0) -> dict:
    """Walk toward goal() -> (x, y) until within tol, through the local planner, under the supervisor.
    speed: m/s, or a function giving it (read every tick, so "slower" takes effect at once). line: the
    route's line, for the geofence (None: no geofence). to_go() -> metres left, for the progress watchdog
    (default: the distance to goal()). on_tick(): called every tick (the narrator). sidewalk_only: walk
    only onto sidewalk the eyes see (the old sidewalk rule). no_grass: never step onto grass (the grass rule;
    off on an approved road step, or where the person said the grass is fine). until(heading) -> an outcome
    dict to stop with, or None to go on (follow_path's end conditions). An outcome dict.

    It walks like a person: the speed follows how much is clear in the way it goes (and how old the depth
    sense's last look is), it curves around things while walking and turns in place only for a sharp change of
    direction, and one noisy depth frame doesn't stop it. Reaching the goal, a segment's time and until()'s
    outcomes don't stop the legs: the next walking tool takes over within a tick (the run loop stops it before
    any decision that takes time). heading(robot) -> compass degrees (default: the IMU's, nav.heading_deg; indoors
    lab/indoor_nav.py gives the odometry's). clear_m, side_m: how open a way and its sides must be (indoors, leading a
    person through a doorway asks for less at the door frame, more in the open). speed_window_deg: what is within this
    of the way it steers sets the speed (a doorway: only straight ahead, or the frame beside it would stop it; the
    supervisor's stop still sees the frame if it comes close). stop_margin_m: the clear space ahead at which the
    speed reaches 0 (indoors, at a person's walking pace, less than outdoors). min_walk: a step is at least this fast,
    or none (the walking policy barely moves below about 0.2 m/s); 0 leaves the speed law as it is."""
    speeds = robot.speeds()
    limits = speeds.limits
    start = robot.now()
    dt = 1.0 / LLM_CMD_RATE
    stuck_since = None
    walked = 0.0
    vx = 0.0
    steer = None  # the direction it steers, relative to straight ahead: the planner's choice, smoothed
    side = 0.0  # going around something: +1 on the right, -1 on the left
    battery_at = -1e9  # when the battery was last read
    battery_read = None  # the read in progress (a background thread), or None
    best_dist, progress_at = float("inf"), robot.now()  # the watchdog: closer by PROGRESS_M every PROGRESS_S
    no_sidewalk_since = None
    held_at = -1e9  # when the sidewalk rule last changed what the planner or the supervisor did
    grass_since = None  # only grass ahead since then
    grass_held_at = -1e9  # when the grass rule last changed the way it walks, or stopped a step
    blind_since = None  # no usable depth since then
    logged_at = -1e9
    moved: list[tuple[float, float, float]] = []  # (when, metres walked that tick, heading): to age the depth frame
    while robot.now() - start < max_s:
        if robot.fallen:
            return {"outcome": "fell", "detail": FELL_MESSAGE}
        if not still_ours():
            return {"outcome": "ended", "detail": "the navigation was ended"}
        collapse_watch.hold_off(robot, 3.0)  # someone lying on a lawn is not an emergency here
        head = (heading or nav.heading_deg)(robot)
        pose.update(vx, head)
        if head is None:
            robot.send_speed(0, 0, 0)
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
                done.setdefault("walked_m", round(walked, 1))
                return done
        if pose.fix_age() > nav.GPS_LOST_S:
            robot.send_speed(0, 0, 0)
            return {"outcome": "gps_lost", "detail": f"no GPS fix for {pose.fix_age():.0f} s"}
        if line is not None:
            _, off = line.project(pose.x, pose.y)
            if off > GEOFENCE_M:
                robot.send_speed(0, 0, 0)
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
            if robot.now() - grass_held_at < 2.0:  # ... or because the way there is grass
                return grass_out(robot, grass, walked, f"not getting closer for {PROGRESS_S:.0f} s: the way there is grass")
            robot.send_speed(0, 0, 0)
            return {"outcome": "stuck", "detail": f"not getting closer for {PROGRESS_S:.0f} s ({dist:.0f} m to go)",
                    "open_m": {f"{b:+.0f}deg": round(r, 1) for b, r in local_ranges().items()}, "walked_m": round(walked, 1)}
        rel = nav.wrap(nav.bearing_to(gx - pose.x, gy - pose.y) - head)
        age = vision.freespace_age()
        if age > DEPTH_STALE_S:  # blind: never a step forward; turning in place (toward the way on) is still safe
            blind_since = robot.now() if blind_since is None else blind_since
            if robot.now() - blind_since > BLIND_S:
                robot.send_speed(0, 0, 0)
                return {"outcome": "no_depth", "detail": f"my depth sense has given me nothing new for over"
                        f" {DEPTH_STALE_S + BLIND_S:.0f} s, so I can't see what is ahead: I won't walk blind",
                        "walked_m": round(walked, 1)}
            vx = 0.0
            wz = -math.copysign(speeds.turn / 2, rel) if abs(rel) > TURN_TOL_DEG else 0.0
            robot.send_speed(0.0, 0.0, wz)
            if NAV_LOG.on and robot.now() - logged_at >= 1.0:
                logged_at = robot.now()
                NAV_LOG.tick(robot, pose, vx=0.0, wz=wz, head=head, goal_rel=rel, choice=None, ranges={},
                             grass=None, why=f"no depth sense (last frame {age:.1f} s old): not stepping")
            await robot.sleep(dt)
            continue
        blind_since = None
        # Age the depth frame by what Pupper did since it was taken: subtract the metres walked since then, and if it
        # has turned since, the strips point elsewhere now (crawl at most until a new frame comes).
        now = robot.now()
        # Each strip by its own look's age: with the phone's LiDAR (fresh, the middle three) beside the fisheye's
        # depth (older, the sides), each comes off by what was walked since it was seen (vision.strip_ages).
        sa = vision.strip_ages()
        keep = min(10.0, max([a for a in sa.values() if a != float("inf")] + [max(age, 0.0)]))
        moved = [m for m in moved if now - m[0] <= keep + 1.0]
        since = [m for m in moved if m[0] >= now - max(age, 0.0)]
        turned = max((abs(nav.wrap(head - m[2])) for m in since), default=0.0)

        def gone_in(a: float) -> float:
            return sum(m[1] for m in moved if m[0] >= now - max(0.0, min(a, keep)))

        raw = local_ranges()
        ranges = {b: max(0.0, raw[b] - gone_in(sa.get(n, age)) * max(0.0, math.cos(math.radians(b)))) for n, b in SECTORS}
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
        if sidewalk_only and choose_heading(rel, plan_ranges, side, prefer) != choose_heading(rel, ranges, side):
            held_at = robot.now()  # the sidewalk rule changed the way it walks
        grass = vision.grass_strips() if no_grass else None
        if grass:
            plan_ranges = grass_ranges(plan_ranges, grass)
            prefer = {b: (prefer or {}).get(b, 1.0) * (1.0 - (grass.get(n) or {}).get("ahead", 0.0))
                      for n, b in SECTORS}
        unknown = {b for n, b in SECTORS if n in vision.unknown_strips()}
        choice = choose_heading(rel, plan_ranges, side, prefer, unknown=unknown, clear=clear_m, side_m=side_m)
        if grass and choice != choose_heading(rel, grass_ranges(ranges, None), side):
            grass_held_at = robot.now()
        if grass and choice is None and choose_heading(rel, ranges, side) is not None:  # only grass is open
            grass_since = robot.now() if grass_since is None else grass_since
            if robot.now() - grass_since > GRASS_AHEAD_S:
                return grass_out(robot, grass, walked, f"only grass ahead for {GRASS_AHEAD_S:.0f} s")
        else:
            grass_since = None
        # Nothing open that it has seen, but a side nothing has looked at yet (the phone's LiDAR sees the middle):
        # turn in place to look that way, keeping to one side (else it turns one way, then the other, in place).
        look = None
        if choice is None and unknown:
            looks = [b for b in unknown if not side or b * side > 0] or sorted(unknown)
            look = min(looks, key=lambda b: abs(b - rel))
        if (choice is None and look is None) or choice == rel:
            side = 0.0  # the way to the goal is open (or nothing is): no side to keep to
        elif not side and (choice or look):
            side = math.copysign(1.0, choice or look)
        want = wz = 0.0
        why = ""
        blocked = None
        held_by = ""  # what in front of it holds it in place (no step forward): the leash's STOP
        slowed = ""
        if choice is None and look is not None:  # (not stuck: the progress watchdog ends a look that finds nothing)
            wz = -math.copysign(speeds.turn / 2, look)
            slowed = f"looking {'right' if look > 0 else 'left'}: nothing has seen that way yet"
            steer = None
        elif choice is None:
            why = "nothing open ahead" if not grass_since else "only grass ahead"
            steer = None
        elif abs(choice) > TURN_IN_PLACE_DEG or (ranges.get(0.0, OPEN_M) < clear_m and abs(choice) > 20.0):
            # A sharp change of way, or something close straight ahead while the way on is to one side: a step
            # goes where it faces, so turn in place first (curving on would walk into it).
            wz = -math.copysign(speeds.turn, choice)  # a right turn is a negative wz
            steer = choice
            slowed = "turning toward the way"
        else:
            # Steer: follow the planner's choice smoothly (one frame's flip doesn't jerk it); a big jump is a new way.
            steer = choice if steer is None or abs(choice - steer) > 45.0 else steer + STEER_SMOOTH * (choice - steer)
            # Speed: the clear space in the way it goes, the depth sense's age, and how hard it curves.
            clear = min([ranges.get(0.0, OPEN_M)] + [r for b, r in ranges.items() if abs(b - steer) <= speed_window_deg])
            v = spd * max(0.0, min(1.0, (clear - stop_margin_m) / (OPEN_M - stop_margin_m)))
            if v < spd:
                slowed = f"something {clear:.1f} m ahead"
            cap = (clear - stop_margin_m) / (max(0.0, age) + REACT_S)  # what it could stop in, given the look's age
            if cap < v:
                v, slowed = cap, f"depth {age:.1f} s old"
            if age > DEPTH_SLOW_AGE_S and v > CRAWL_SPEED:
                v, slowed = CRAWL_SPEED, f"depth {age:.1f} s old: crawling"
            if turned > TURNED_SINCE_DEG and v > CRAWL_SPEED:
                v, slowed = CRAWL_SPEED, f"turned {turned:.0f} deg since the depth frame: crawling"
            if abs(steer) > 20.0:
                c = max(0.5, math.cos(math.radians(steer)))
                if v * c < v:
                    v, slowed = v * c, slowed or "curving"
            wz = max(-MAX_STEER_DEG_S, min(MAX_STEER_DEG_S, -STEER_GAIN * steer))
            if min_walk and 0.05 < v < min_walk:
                # The walking policy barely steps below min_walk: a slower command left Pupper standing while the
                # odometry counted it walking (indoor routes). Step at min_walk if it could stop in time, else don't.
                v = min_walk if cap >= min_walk else 0.0
            if v <= 0.05:  # no room to step (it used to creep on at CRAWL_SPEED anyway): turn toward the way instead
                want, slowed = 0.0, f"something {clear:.1f} m ahead: turning, not stepping"
                wz = -math.copysign(speeds.turn / 2, steer) if abs(steer) > 5.0 else 0.0
            else:
                want = min(v, spd)
                want = max(limits.vx_min, min(want, max(vx, CRAWL_SPEED) + ACCEL * dt))  # speed up gently, slow at once
        if want and sidewalk_only and sidewalk_toward(choice) is False:  # the old rule: never step off the sidewalk
            want, why, held_at = 0.0, "no sidewalk that way", robot.now()
        elif want and sidewalk_only and sidewalk_toward(0.0) is False:
            # A step goes where it faces now, not where it is turning to: curving toward sidewalk on one side while
            # facing lawn walked onto the lawn (seen in the desk tests). Turn in place toward the sidewalk first.
            want, held_at, held_by = 0.0, robot.now(), "no sidewalk ahead"
            turn_to = choice if choice else 0.0
            if side and turn_to * side < 0:  # keep to the side it is already going around (else it rocks in place)
                turn_to = side
            wz = -math.copysign(speeds.turn, turn_to) if turn_to else 0.0
            if not side and turn_to:
                side = math.copysign(1.0, turn_to)
        if want and grass and grass_toward(grass, 0.0):
            # The grass rule's supervisor: grass right in front of the feet. Turn (in place) toward the way the
            # planner chose, never step forward onto it.
            want, slowed, grass_held_at = 0.0, "grass at my feet", robot.now()
            held_by = "grass"
            turn = choice if choice else (side or 1.0)
            wz = -math.copysign(speeds.turn, turn)
        if want:
            # The supervisor: a named thing close in the way (the detector), or anything the depth sense sees very
            # close ahead, stops the step at once. Navigation checks depth whatever PUPPER_DEPTH_OBSTACLES says
            # (that is find's indoor setting): outdoors a wall isn't anything the detector can name.
            blocked = vision.detection_blocked(want, 0.0) or vision.freespace_blocked(want, 0.0)
            if blocked:  # no step forward; turning in place toward the open way is still allowed (it frees a wedge)
                want, why = 0.0, blocked
                wz = -math.copysign(speeds.turn / 2, choice) if choice else 0.0
        if why:
            stuck_since = robot.now() if stuck_since is None else stuck_since
            if robot.now() - stuck_since > STUCK_S:
                if robot.now() - held_at < 1.0:
                    return no_sidewalk(robot, "no sidewalk toward where I'm going", walked)
                if robot.now() - grass_held_at < 1.0:
                    return grass_out(robot, grass, walked, "the only way on is over grass")
                robot.send_speed(0, 0, 0)
                return {"outcome": "stuck", "detail": why, "open_m": {f"{b:+.0f}deg": round(r, 1) for b, r in plan_ranges.items()},
                        "walked_m": round(walked, 1)}
        else:
            stuck_since = None
        vx = want
        if not want and ranges.get(0.0, OPEN_M) < clear_m:
            held_by = held_by or "something close ahead"  # e.g. turning in place to find a way around it
        HAPTIC.obstacle(bool(why or held_by), vx > 0, robot.now())
        robot.send_speed(vx, 0.0, wz)
        walked += vx * dt
        moved.append((robot.now(), vx * dt, head))
        if NAV_LOG.on and robot.now() - logged_at >= 1.0:
            logged_at = robot.now()
            NAV_LOG.tick(robot, pose, vx=vx, wz=wz, head=head, goal_rel=rel, choice=choice, ranges=ranges,
                         grass=grass, why=why or slowed or "clear")
        await robot.sleep(dt)
    return {"outcome": "segment_done", "walked_m": round(walked, 1), "left_m": round(dist, 1)}


# ============================================================ the supervisor's route rules
def needs_ok(step: dict) -> bool:
    """A step across something or onto a road: the crossing gate comes first (Pupper checks for traffic)."""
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
     " each strip is grass, at the feet and 1-3 m ahead (0..1; null: no surface sense).", "parameters": {"type": "OBJECT", "properties": {}}},
    {"name": "look", "description": "Ask a question about your camera's view (wide, about 220 degrees): 'is the path ahead"
     " blocked?', 'is there a way around on the left?', 'is this a street crossing?'.",
     "parameters": {"type": "OBJECT", "properties": {"question": {"type": "STRING"}}, "required": ["question"]}},
    {"name": "follow_path", "description": "Walk the current step the way a person would: along the sidewalk you"
     " can see, roughly in the step's direction, curving with the path (GPS only keeps you near the route)."
     " Returns when the turn is close (approaching_turn), at the end of a straight-on step, after about a minute,"
     " or when the path goes elsewhere (path_diverges), you are off course, or stuck.",
     "parameters": {"type": "OBJECT", "properties": {"slow": {"type": "BOOLEAN", "description": "walk slowly (crowded)"}}}},
    {"name": "approach_turn", "description": "Close to a turn (after follow_path says approaching_turn): walk on"
     " slowly watching the turn's side for an opening (a path going off). Returns opening_seen, at_gps_corner (no"
     " opening, but GPS says this is the corner), missed_turn (well past it), or a problem.",
     "parameters": {"type": "OBJECT", "properties": {}}},
    {"name": "inspect_junction", "description": "Look properly at a possible turn: the camera (asked what ways there"
     " are), the depth sense and GPS. Returns decision: turn (a path on the expected side, close by GPS),"
     " not_this_one (keep going), or missed; plus crossing_ahead and any street sign.",
     "parameters": {"type": "OBJECT", "properties": {}}},
    {"name": "take_turn", "description": "Turn onto the next step here (after inspect_junction says turn): resets your"
     " position at the corner, turns by the compass, checks the way is open. A road or a crossing: it stops and"
     " checks for traffic itself first.",
     "parameters": {"type": "OBJECT", "properties": {}}},
    {"name": "continue_past", "description": "Not this turn: walk on along the step this many metres (at most 15),"
     " then approach_turn again.", "parameters": {"type": "OBJECT", "properties": {"metres": {"type": "NUMBER"}},
                                                  "required": ["metres"]}},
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
    {"name": "ask_person", "description": "Stop and ask the person something, e.g. which way to go, or whether a road"
     " is safe to cross when a result says needs_person_ok. You wait for their answer.",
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
  sidewalk you see in the step's direction. path_diverges or off_course: look, then reroute or ask_person.
- Turns, like a person: approaching_turn -> approach_turn (watch for the opening) -> inspect_junction -> take_turn
  when it says turn; not_this_one -> continue_past a few metres, then approach_turn again; missed_turn or
  no_path_that_way -> reroute, or ask_person. The obvious ones happen on their own: you are asked when it is unclear.
- follow_route walks a step straight along Google's line to its end: only as a last resort. The local planner already steers around
  small things; you only act when it reports a problem.
- When follow_route says "stuck": call surroundings and/or look to see why, then choose: wait (people passing),
  detour a few metres to the open side and then follow_route again, reroute (the way is truly blocked), or ask_person.
- A step marked needs_person_ok goes onto or across a road. Just walk it (follow_path): your body stops at the
  road, watches for traffic itself, tells the person to wait, and crosses when it is clear. Don't ask the person
  first. Only when a result says needs_person_ok (your body couldn't see the road well enough to tell): ask_person
  whether it is safe, and go on once they say so. traffic_wait: there was traffic the whole time it waited, and it
  hasn't crossed: ask_person whether to keep waiting or stop. Their answer doesn't open the road; follow_path
  waits and looks again.
- A step with stairs: you can't climb them. Reroute once; if the new route has them too, ask_person to carry you
  past (they will say skip).
- You never walk on grass (any other surface is fine); the walking tools enforce it. Your body already steps
  around small things and away from grass by itself, twice, without asking you. "grass_ahead" (only grass in
  front) or "stuck" after that: detour toward the side without it, reroute, or ask_person. If the person says the
  grass is fine, they will tell Gemini Live, which lifts the rule for this step.
- "no_depth": you can't see what is ahead. Never try to walk on; wait a few seconds once, then ask_person.
- Keep the person moving: every call you make, Pupper stands still while you decide. Don't call look or say
  before a detour; just detour.
- If follow_route says battery_low, don't try to walk again: ask_person whether to stop here.
- If GPS is lost or weak, wait a little, then ask_person. Keep messages to the person short. When follow_route says
  the destination is reached, call finish with arrived true. finish(arrived=true) is refused more than 15 m from
  the route's end by GPS (not_there_yet): keep walking.
- Make one tool call at a time and use the results; don't invent positions."""


class RuleBrain:
    """The navigator by fixed rules: what the agent does without Gemini (or when a call fails)."""

    def __init__(self) -> None:
        self.detours = 0
        self.rerouted_for_stairs = False
        self.no_sidewalk = 0
        self.grass = 0

    async def decide(self, last: dict | None) -> tuple[str, dict]:
        if last is None:
            return "follow_path", {}
        out = last.get("outcome", "")
        if out == "arrived":
            return "finish", {"arrived": True, "summary": "arrived"}
        if out == "approaching_turn" or out == "continued":
            return "approach_turn", {}
        if out in ("opening_seen", "at_gps_corner"):
            return "inspect_junction", {}
        if out == "turned":
            return "follow_path", {}
        if out == "inspected":
            if last.get("decision") == "turn":
                return "take_turn", {}
            if last.get("reroutes_left", REROUTES_MAX) > 0 and last.get("decision") == "missed":
                return "reroute", {}
            return "ask_person", {"question": f"I'm looking for the turn ({last.get('next_instruction', '')}) and"
                                              " can't find it. Is there a path going that way here?"}
        if out in ("missed_turn", "no_path_that_way"):
            if last.get("reroutes_left", 0) > 0:
                return "reroute", {}
            return "ask_person", {"question": "I can't find the way to turn here. Can you point me the right way?"}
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
                                              " across a road, and I couldn't make sure it is clear of traffic myself."
                                              " Tell me when it is safe."}
        if out == "traffic_wait":
            return "ask_person", {"question": f"There has been traffic on the road for {CROSS_WAIT_MAX_S / 60.0:g}"
                                              " minutes, so I haven't crossed. Should I keep waiting, or stop here?"}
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
        if out == "not_there_yet":
            return "follow_path", {}
        if out == "no_depth":  # it can't see: wait once for the eyes to catch up, then ask (never walk blind)
            self.blind = getattr(self, "blind", 0) + 1
            if self.blind == 1:
                return "wait", {"seconds": 5}
            return "ask_person", {"question": "I can't see what's ahead of me right now (my depth sense isn't"
                                              " answering), so I've stopped. Should I wait, or stop here?"}
        if out == "grass_ahead":  # the body already stepped aside twice: once more, then ask the person
            self.grass += 1
            if self.grass == 1:
                g = last.get("grass_by_strip") or {}
                right = sum(g.get(n, 1.0) for n in vision.RIGHT) < sum(g.get(n, 1.0) for n in vision.LEFT)
                return "detour", {"bearing_deg": 70.0 if right else -70.0, "metres": 2.0}
            if last.get("reroutes_left", 0) > 0 and self.grass == 2:
                return "reroute", {}
            return "ask_person", {"question": "There's only grass ahead, and I don't walk on grass. Can you guide me"
                                              " back onto the path, or say the grass is fine?"}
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

JUNCTION_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "at_intersection": {"type": "BOOLEAN"},
        "paths": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
            "direction": {"type": "STRING", "enum": ["left", "slight_left", "ahead", "slight_right", "right", "behind"]},
            "kind": {"type": "STRING", "enum": ["sidewalk", "path", "crosswalk", "road", "driveway", "stairs", "other"]},
            "starts": {"type": "STRING", "enum": ["beside", "within_5m", "further"]},
            "confidence": {"type": "NUMBER"}}, "required": ["direction", "kind", "confidence"]}},
        "crossing_ahead": {"type": "BOOLEAN"},
        "street_signs": {"type": "ARRAY", "items": {"type": "STRING"}},
        "notes": {"type": "STRING"}},
    "required": ["at_intersection", "paths", "crossing_ahead"]}


async def ask_junction(robot: Robot, expected: str, onto: str) -> dict | None:
    """The camera's view and the turn we expect, to Gemini, as JSON (JUNCTION_SCHEMA): the walkable ways it can
    see, whether there is a road crossing, and any street signs. None when it can't be asked or answer."""
    jpeg = collapse_watch.latest_frame(robot)
    if not jpeg:
        return None
    undistort = getattr(robot, "gemini_view", None)
    if undistort is not None:
        jpeg = await asyncio.to_thread(undistort, jpeg) or jpeg
    try:
        sys_path_vision()
        from gemini_vision import api_key, shrink
    except ImportError:
        return None
    key = api_key()
    if not key:
        return None
    question = (f"This is the wide (about 220 degree) view from a small robot dog's camera, about 20 cm above the"
                f" ground, outdoors; the left of the image is the robot's left. The robot is guiding a person and"
                f" expects to turn {expected.replace('_', ' ')}{' onto ' + onto if onto else ''} about here. List every way"
                f" a person could walk from here (direction relative to the robot, what it is, how sure you are, and"
                f" where it starts: right beside the robot now, within about 5 m ahead, or further on),"
                f" whether there is a road crossing just ahead, and any street sign you can read. A driveway or a"
                f" parking lot entrance is not a path.")
    body = {"contents": [{"role": "user", "parts": [
        {"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(shrink(jpeg)).decode()}}, {"text": question}]}],
        "generationConfig": {"responseMimeType": "application/json", "responseSchema": JUNCTION_SCHEMA}}

    def post() -> dict:
        req = urllib.request.Request(GEMINI_URL.format(model=VISION_MODEL), data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "x-goog-api-key": key})
        with urllib.request.urlopen(req, timeout=6.0) as r:
            d = json.loads(r.read().decode())
        return json.loads("".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"]))

    try:
        return await asyncio.to_thread(post)
    except Exception as e:
        log.warning("couldn't ask about the junction: %s", type(e).__name__)
        return None


ASK_JUNCTION = ask_junction  # the desk tests put a fake here

TRAFFIC_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "road_visible": {"type": "BOOLEAN"},
        "moving_vehicles": {"type": "BOOLEAN"},
        "coming_from": {"type": "STRING", "enum": ["left", "right", "both", "ahead", "none"]},
        "dont_walk_signal": {"type": "BOOLEAN"},
        "clear_to_cross": {"type": "BOOLEAN"},
        "confidence": {"type": "NUMBER"},
        "why": {"type": "STRING"}},
    "required": ["road_visible", "moving_vehicles", "coming_from", "dont_walk_signal", "clear_to_cross", "confidence",
                 "why"]}
TRAFFIC_QUESTION = (
    "These are two frames, the second taken {gap:g} s after the first, from the camera of a small robot dog about 20 cm"
    " above the ground: a very wide view, about 220 degrees from the left edge to the right; the left of the image"
    " is the robot's left. The robot is guiding a blind person. It stands at the edge of a road it is about to"
    " cross or step onto. Decide whether it is safe to start now. road_visible: you can see the road, and well"
    " along it in both of its directions, not hidden by parked vehicles, people or anything else near the camera. moving_vehicles: any car, truck, bus, motorcycle,"
    " bicycle, scooter or other vehicle moving on the road toward or across the place the robot would cross, from"
    " either direction, however far away. Compare the two frames: a vehicle that is in a different place, or a different"
    " size, in the second frame is moving. Parked vehicles, and vehicles standing still at a stop line or a signal,"
    " are not moving. coming_from: where the moving vehicles are (none if there are none). dont_walk_signal: a"
    " pedestrian signal for this crossing shows don't walk (a red hand or a red figure). clear_to_cross: true only"
    " if the road is visible both ways, nothing is moving on it, and no signal says don't walk; if you are unsure"
    " about any of it, false. confidence: from 0 to 1, how sure you are. why: a few words on what you see.")


async def traffic_frames(robot: Robot, pause) -> tuple[bytes, bytes] | None:
    """Two camera frames CROSS_FRAME_GAP_S apart (``pause(seconds)`` stands still that long; False: it ended).
    None when there is no frame, or no new one came meanwhile: a stalled camera shows the same empty road forever."""
    first = collapse_watch.latest_frame(robot)
    if not first or not await pause(CROSS_FRAME_GAP_S):
        return None
    second = collapse_watch.latest_frame(robot)
    if not second or second == first:
        return None
    return first, second


async def ask_traffic(robot: Robot, pause) -> dict | None:
    """One look at the road: two frames to Gemini, the answer as JSON (TRAFFIC_SCHEMA) with ``taken``, when the
    second frame was taken. None when it can't be asked or doesn't answer; traffic_verdict reads it."""
    frames = await traffic_frames(robot, pause)
    if frames is None:
        return None
    taken = robot.now()
    try:
        sys_path_vision()
        from gemini_vision import api_key, shrink
    except ImportError:
        return None
    key = api_key()
    if not key:
        return None
    undistort = getattr(robot, "gemini_view", None)
    parts = []
    for jpeg in frames:
        if undistort is not None:
            jpeg = await asyncio.to_thread(undistort, jpeg) or jpeg
        parts.append({"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(shrink(jpeg, TRAFFIC_PX)).decode()}})
    body = {"contents": [{"role": "user", "parts": parts + [{"text": TRAFFIC_QUESTION.format(gap=CROSS_FRAME_GAP_S)}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json",
                                 "responseSchema": TRAFFIC_SCHEMA}}

    def post() -> dict:
        req = urllib.request.Request(GEMINI_URL.format(model=VISION_MODEL), data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "x-goog-api-key": key})
        with urllib.request.urlopen(req, timeout=6.0) as r:
            d = json.loads(r.read().decode())
        return json.loads("".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"]))

    try:
        answer = await asyncio.to_thread(post)
    except Exception as e:
        log.warning("couldn't ask about the traffic: %s", type(e).__name__)
        return None
    if not isinstance(answer, dict):
        return None
    answer["taken"] = taken
    return answer


ASK_TRAFFIC = ask_traffic  # the desk tests put a fake here


def traffic_verdict(answer: dict | None, now: float | None = None) -> tuple[str, str]:
    """One look's answer as ("clear" | "traffic" | "unsure", why). Clear only when every field says so, surely
    enough, and the answer is fresh: no answer, a missing field or a doubt is unsure, and unsure never crosses."""
    if not isinstance(answer, dict):
        return "unsure", "I couldn't get a look at the road"
    why = " ".join(str(answer.get("why") or "").split())[:120]
    if answer.get("moving_vehicles") is True or answer.get("dont_walk_signal") is True:
        return "traffic", why or "something is moving on the road"
    taken = answer.get("taken")
    if now is not None and isinstance(taken, (int, float)) and now - taken > LOOK_FRESH_S:
        return "unsure", "the answer about the road came too late"
    try:
        sure = float(answer.get("confidence", 0.0))
    except (TypeError, ValueError):
        sure = 0.0
    if (answer.get("clear_to_cross") is True and answer.get("road_visible") is True
            and answer.get("moving_vehicles") is False and answer.get("dont_walk_signal") is not True
            and sure >= CLEAR_CONFIDENCE):
        return "clear", why
    return "unsure", why or "I can't see the road well enough"


def path_toward(answer: dict | None, side: float) -> tuple[float, str | None]:
    """The camera's surest walkable path on a side (-1 left, +1 right, 0 ahead): (confidence, where it starts)."""
    want = {"left": {"left", "slight_left"}, "right": {"right", "slight_right"}}
    dirs = want["left"] if side < 0 else want["right"] if side > 0 else {"ahead"}
    best = (0.0, None)
    for p in (answer or {}).get("paths", []):
        if p.get("direction") in dirs and p.get("kind") in PATH_KINDS and float(p.get("confidence", 0)) > best[0]:
            best = (float(p.get("confidence", 0)), p.get("starts"))
    return best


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

    def walker(i: int):
        """Step i as follow_path walks it: its line, and where we are on it, which way to go."""
        line = step_line(i)

        def where() -> tuple[float, float, float]:
            return nav_intent.signed_offset(line, pose.x, pose.y)

        def direction() -> float:
            _, off, seg_bearing = where()
            over = abs(off) - CORRECT_M
            if over <= 0:
                return seg_bearing
            return (seg_bearing - math.copysign(min(CORRECT_MAX_DEG, 2.0 * over), off)) % 360.0

        def goal():
            b = math.radians(direction())
            return pose.x + FOLLOW_AHEAD_M * math.sin(b), pose.y + FOLLOW_AHEAD_M * math.cos(b)

        def past_end() -> float:
            """Metres past the step's end along its last stretch (negative: still before it)."""
            (x0, y0), (x1, y1) = line.pts[-2], line.pts[-1]
            seg = math.hypot(x1 - x0, y1 - y0) or 1.0
            return ((pose.x - x1) * (x1 - x0) + (pose.y - y1) * (y1 - y0)) / seg

        return line, where, direction, goal, past_end

    def grass_rule(i: int) -> bool:
        """Keep off grass on step i: unless PUPPER_GRASS=off, the person said the grass is fine here, or it is an
        approved road step (a crossing)."""
        return (NO_GRASS and R.get("grass_ok") != i
                and not (i < len(R["steps"]) and needs_ok(R["steps"][i]) and i in R["approved"]))

    def turn_side(i: int) -> float:
        """-1 for a turn to the left at the end of step i, +1 to the right, 0 straight on."""
        if i + 1 >= len(R["steps"]):
            return 0.0
        here = nav_intent.intents(R["steps"])[i]
        nxt = nav_intent.intents(R["steps"])[i + 1]
        d = nav.wrap(nxt.bearing_start - here.bearing)
        return 0.0 if abs(d) < 25.0 else math.copysign(1.0, d)

    async def turn_to(bearing: float, max_s: float = TURN_MAX_S) -> bool:
        """Turn in place (always allowed) until facing within TURN_TOL_DEG of a compass bearing."""
        speeds = robot.speeds()
        end = robot.now() + max_s
        while robot.now() < end:
            if robot.fallen or not still_ours():
                break
            head = nav.heading_deg(robot)
            pose.update(0.0, head)
            if head is None:
                break
            err = nav.wrap(bearing - head)
            if abs(err) <= TURN_TOL_DEG:
                robot.send_speed(0, 0, 0)
                return True
            robot.send_speed(0.0, 0.0, -math.copysign(speeds.turn if abs(err) > 30 else speeds.turn / 2, err))
            collapse_watch.hold_off(robot, 3.0)
            await robot.sleep(1.0 / LLM_CMD_RATE)
        robot.send_speed(0, 0, 0)
        return False

    async def walk_forward(metres: float) -> float:
        """Walk straight on this far by distance (speed x time), slowly, stopping for anything in the way. Moves the
        position estimate by dead reckoning as it goes. The metres walked."""
        done = 0.0
        while done < metres - 1e-6:
            if robot.fallen or not still_ours():
                break
            head = nav.heading_deg(robot)
            pose.update(SLOW_SPEED if done else 0.0, head)
            if (vision.freespace_age() > DEPTH_SLOW_AGE_S or vision.detection_blocked(SLOW_SPEED, 0.0)
                    or vision.freespace_blocked(SLOW_SPEED, 0.0) or local_ranges().get(0.0, 0.0) < CLEAR_M):
                break  # blind, or something in the way: never a blind step to the corner
            robot.send_speed(SLOW_SPEED, 0.0, 0.0)
            collapse_watch.hold_off(robot, 3.0)
            await robot.sleep(1.0 / LLM_CMD_RATE)
            done += SLOW_SPEED / LLM_CMD_RATE
        robot.send_speed(0, 0, 0)
        return done

    def metres_to_destination() -> float:
        """By the position estimate, to the route's end: along what is left of the step it is on, then the rest."""
        i = min(R["waypoint"], len(R["steps"]) - 1)
        line = step_line(i)
        s, _ = line.project(pose.x, pose.y)
        end = line.pts[-1]
        here = math.hypot(end[0] - pose.x, end[1] - pose.y) if R["waypoint"] >= len(R["steps"]) - 1 else line.length - s
        return max(0.0, here) + sum(st["distance_m"] for st in R["steps"][i + 1:])

    def gps_to_turn(i: int) -> float:
        """Metres to the step's end by the position estimate (negative: past it)."""
        return -walker(i)[4]()

    async def stand(seconds: float) -> bool:
        """Stand still this long. False: the navigation ended meanwhile (stop, a new route, a fall)."""
        end = robot.now() + seconds
        while True:
            if robot.fallen or not still_ours():
                return False
            robot.send_speed(0, 0, 0)
            collapse_watch.hold_off(robot, 10.0)
            if robot.now() >= end:
                return True
            await robot.sleep(1.0 / LLM_CMD_RATE)

    async def crossing_gate(k: int) -> tuple[dict, str | None] | None:
        """The road gate, standing at the road before step k: Pupper checks for traffic itself. It turns in place
        to face the road (road_bearing), so both of its directions are in the camera's wide view at once, says to
        wait, and looks (ASK_TRAFFIC) until CLEAR_LOOKS looks in a row are clear. Then it says so and returns
        None: the caller walks on at once, in the same call (after turning onto the step, if it turns). While
        there is traffic it says so and keeps waiting; no gap in CROSS_WAIT_MAX_S: traffic_wait, and the person is
        asked whether to keep waiting (their answer opens nothing: the gate looks again). When it can't tell (no
        camera, no answer, or unsure, CROSS_FAILS_MAX times running): needs_person_ok, and the person is asked
        whether it is safe, as before. So the gate opens on a run of clear looks, or on the person's word when
        Pupper couldn't see; never on their word while Pupper sees traffic."""
        nonlocal start
        st = R["steps"][k]
        narrator = AGENT.get("narrator")
        R["gate_waiting"] = k  # until it opens, follow_path and follow_route come back here (a crossing the camera
        #                        saw at a junction is not in the step's words)

        def road_bearing() -> float | None:
            """The way to face to look at the road. A step that crosses goes across it: the step's own direction.
            Any other road step (a turn onto a road, a crossing seen ahead at a junction) is met head-on, at
            the end of the step before: that step's last direction. None: as it stands (the first step)."""
            if CROSS_WORDS.search(st["instruction"]):
                return nav_intent.intents(R["steps"])[k].bearing_start
            if k == 0:
                return None
            pts = step_line(k - 1).pts
            for (x0, y0), (x1, y1) in zip(reversed(pts[:-1]), reversed(pts[1:])):
                if math.hypot(x1 - x0, y1 - y0) > 0.5:
                    return nav.bearing_to(x1 - x0, y1 - y0)
            return None

        def tell(text: str) -> None:
            if narrator is not None:
                narrator.say(text, "turn")
            else:
                announce("nav", text, f"[navigation, not the person speaking] Say this to the person, briefly: {text}")

        def ended() -> tuple[dict, str]:
            return {"outcome": "ended", "detail": FELL_MESSAGE if robot.fallen else "the navigation was ended"}, "ended"

        def cant(why: str) -> tuple[dict, None]:
            R["gate_failed"] = k  # ask_person's question is now about this road: the person's go-ahead opens it
            log.info("crossing gate at step %d: can't tell (%s); asking the person", k + 1, why)
            return {"outcome": "needs_person_ok", "instruction": st["instruction"],
                    "detail": f"I couldn't make sure the road is clear myself ({why}): ask the person whether it is"
                              " safe, and go on once they say so"}, None

        street = nav_narration.street_of(st) if needs_ok(st) else ""
        tell(f"We're at {street or 'a road'}. Wait here while I check for traffic.")
        HAPTIC.road_wait()
        R["watching_road"] = True
        try:
            face = road_bearing()
            if face is not None and not await turn_to(face):
                return ended() if robot.fallen or not still_ours() else cant("I couldn't turn to face the road")
            began = robot.now()
            clear = fails = looks = 0
            warned_at = None  # when it last said there is traffic
            while robot.now() - began <= CROSS_WAIT_MAX_S:
                if not await stand(CROSS_LOOK_GAP_S if looks else 0.0):
                    return ended()
                looks += 1
                try:
                    answer = await ASK_TRAFFIC(robot, stand)
                except Exception as e:  # a look that broke is no look: never a reason to cross, or to crash here
                    log.warning("the traffic look failed: %s: %s", type(e).__name__, e)
                    answer = None
                if robot.fallen or not still_ours():
                    return ended()
                verdict, why = traffic_verdict(answer, robot.now())
                log.info("crossing gate at step %d, look %d: %s (%s)", k + 1, looks, verdict, why)
                if verdict == "clear":
                    clear, fails = clear + 1, 0
                    if clear >= CLEAR_LOOKS:
                        if needs_ok(st) and k not in R["approved"]:
                            R["approved"].append(k)
                        R["gate_failed"] = R["gate_waiting"] = None
                        start = robot.now()  # the crossing starts this run's time (JOB_MAX_S) afresh, as it did when
                        #                      the person's go-ahead began a new run: no "keep going?" stop on a road
                        tell("It's clear. Crossing now.")
                        HAPTIC.road_clear()
                        return None
                elif verdict == "traffic":
                    clear = fails = 0
                    side = answer.get("coming_from")
                    where = {"left": " from the left", "right": " from the right", "both": " from both sides"}.get(side, "")
                    if warned_at is None:
                        tell(f"Traffic{where}. Don't cross yet. Wait here.")
                        warned_at = robot.now()
                    elif robot.now() - warned_at >= TRAFFIC_SAY_S:
                        tell(f"Still traffic{where}. Keep waiting.")
                        warned_at = robot.now()
                else:
                    clear, fails = 0, fails + 1
                    if fails >= CROSS_FAILS_MAX:
                        return cant(why)
            log.info("crossing gate at step %d: traffic for %.0f s; asking whether to keep waiting", k + 1, CROSS_WAIT_MAX_S)
            return {"outcome": "traffic_wait", "instruction": st["instruction"],
                    "detail": f"there has been traffic for {CROSS_WAIT_MAX_S:.0f} s and I haven't crossed: ask the person"
                              " whether to keep waiting or stop. Their answer doesn't open the road: I look again"}, None
        finally:
            robot.send_speed(0, 0, 0)
            if still_ours():
                R["watching_road"] = False

    def junction_chain(last: dict) -> tuple[str, dict] | None:
        """The next call when it needs no decision (each would stand still for a Gemini call): keep walking a step
        that only timed out, approach a turn, inspect an opening, take a turn the inspection is sure of, walk on
        past "not this one" (a few times), and walk the step after a turn. None: the brain decides."""
        out, tool = last.get("outcome"), last.get("tool")
        narrator = AGENT.get("narrator")
        if out in ("segment_done", "approaching_turn", "continued", "reached", "turned", "opening_seen"):
            R["auto_detours"] = 0  # walking on: the next blockage gets its own sidesteps
        if (out in ("stuck", "grass_ahead") and tool in ("follow_path", "follow_route", "approach_turn", "continue_past")
                and R.get("auto_detours", 0) < AUTO_DETOURS):
            # Something in the way (or only grass ahead): step around it to the more open side, as a person would,
            # without standing still for a decision. The navigator is asked only if that doesn't do it.
            R["auto_detours"] = R.get("auto_detours", 0) + 1
            if out == "grass_ahead":
                g = last.get("grass_by_strip") or {}
                left = sum(g.get(n, 1.0) for n in vision.LEFT)
                right = sum(g.get(n, 1.0) for n in vision.RIGHT)
                go_right = right < left  # less grass that way
            else:
                o = {float(k.replace("deg", "")): v for k, v in (last.get("open_m") or {}).items()}
                left = sum(v for b, v in o.items() if b < 0)
                right = sum(v for b, v in o.items() if b > 0)
                go_right = right > left if abs(right - left) > 0.2 else R["auto_detours"] % 2 == 0
            R["resume"] = "follow_path" if tool == "continue_past" else tool
            return "detour", {"bearing_deg": 50.0 if go_right else -50.0, "metres": 2.0}
        if out == "detoured" and R.get("resume"):
            return R.pop("resume"), {}
        if out == "segment_done" and tool in ("follow_path", "approach_turn"):
            return tool, {}
        if out == "approaching_turn":
            return "approach_turn", {}
        if out in ("opening_seen", "at_gps_corner"):
            return "inspect_junction", {}
        if out == "inspected":
            if last.get("decision") == "turn":
                if narrator is not None:
                    narrator.say("I think this is our turn.", "turn")
                return "take_turn", {}
            if last.get("decision") == "not_this_one" and R.get("junction_tries", 0) < JUNCTION_TRIES:
                R["junction_tries"] = R.get("junction_tries", 0) + 1
                if narrator is not None:
                    narrator.say("Not this one; going on a little.", "info")
                return "continue_past", {"metres": CONTINUE_M}
            return None
        if out == "continued":
            return "approach_turn", {}
        if out == "turned":
            return "follow_path", {}
        return None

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
                    "grass_by_strip": vision.grass_strips()}, None
        if name == "look":
            return {"outcome": "looked", "answer": await ASK_CAMERA(robot, str(args.get("question", "what is ahead?")))}, None
        if name == "follow_route":
            if i >= len(R["steps"]):
                return {"outcome": "arrived"}, None
            st = R["steps"][i]
            if nav.has_stairs(st):
                return {"outcome": "stairs", "instruction": st["instruction"], "reroutes_left": REROUTES_MAX - R["reroutes"]}, None
            if (needs_ok(st) and i not in R["approved"]) or R.get("gate_waiting") == i:
                held = await crossing_gate(i)  # a road: check for traffic here, then walk on at once
                if held is not None:
                    return held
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
                              sidewalk_only=SIDEWALK_ONLY and not needs_ok(st),  # a road step (approved): off the sidewalk
                              no_grass=grass_rule(i))
            if out["outcome"] in ("segment_done", "reached", "stuck", "no_sidewalk", "grass_ahead") and math.hypot(end[0] - pose.x, end[1] - pose.y) <= ARRIVE_M:
                R["waypoint"] = i + 1
                if R["waypoint"] >= len(R["steps"]):
                    HAPTIC.arrived()
                    if narrator is not None:
                        narrator.on_arrived(R["destination"])
                    return {"outcome": "arrived", "detail": f"at {R['destination']}"}, None
                nxt = R["steps"][R["waypoint"]]
                HAPTIC.turn(nxt)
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
            if (needs_ok(st) and i not in R["approved"]) or R.get("gate_waiting") == i:
                held = await crossing_gate(i)  # a road: check for traffic here, then walk on at once
                if held is not None:
                    return held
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
                if last_step:
                    along, off, _ = where()
                    if line.length - along <= ARRIVE_M * 2 and abs(off) > CORRECT_M:
                        # Level with the destination but more than GPS's error to one side: walk to it.
                        return line.pts[-1]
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
                if last_step:  # the destination: level with it (within ARRIVE_END_M), and within GPS's error of it
                    if left <= ARRIVE_END_M and abs(off) <= CORRECT_M:  # beside the line (farther off is off course)
                        return {"outcome": "step_end", "metres_left": round(left, 1)}
                elif intent.turn in ("straight", "end"):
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
                              sidewalk_only=SIDEWALK_ONLY and not needs_ok(st), no_grass=grass_rule(i))
            if out["outcome"] == "step_end":
                R["waypoint"] = i + 1
                if last_step:
                    HAPTIC.arrived()
                    if narrator is not None:
                        narrator.on_arrived(R["destination"])
                    return {"outcome": "arrived", "detail": f"at {R['destination']}"}, None
                nxt = R["steps"][R["waypoint"]]
                HAPTIC.turn(nxt)
                if narrator is not None and not needs_ok(nxt):
                    narrator.on_waypoint(nxt)
                return {"outcome": "reached", "detail": f"end of step {i + 1} (straight on)",
                        "next_instruction": nxt["instruction"], "next_needs_person_ok": needs_ok(nxt),
                        "next_has_stairs": nav.has_stairs(nxt)}, None
            if out["outcome"] == "segment_done":
                out["metres_left_on_step"] = round(left_on_step())
            if out["outcome"] in ("stuck", "grass_ahead", "off_course", "path_diverges"):
                out["reroutes_left"] = REROUTES_MAX - R["reroutes"]
            return out, ("ended" if out["outcome"] in ("ended", "fell") else None)
        if name in ("approach_turn", "continue_past"):
            if i >= len(R["steps"]) - 1:
                return {"outcome": "error", "detail": f"{name} is for a step that ends in a turn"}, None
            st = R["steps"][i]
            line, where, direction, goal, past_end = walker(i)
            side = turn_side(i)
            narrator = AGENT.get("narrator")
            metres = max(0.5, min(CONTINUE_MAX_M, float(args.get("metres", CONTINUE_M)))) if name == "continue_past" else None
            start_xy = (pose.x, pose.y)
            seen = {"wall": False, "gap_from": None, "lateral": None}
            check_corner = R.get("corner_checked") != i
            look_at = nav_intent.intents(R["steps"])[i]

            def look_while_walking() -> None:
                """Ask the camera about the junction every LOOK_EVERY_S near the turn, without stopping."""
                task = R.get("junction_ask")
                if task is not None and task.done():
                    R.pop("junction_ask", None)
                    try:
                        ans = task.result()
                    except Exception:
                        ans = None
                    if ans is not None:
                        R["junction_view"] = {"step": i, "at": robot.now(), "answer": ans}
                    task = None
                if (task is None and gps_to_turn(i) <= JUNCTION_LOOK_M
                        and robot.now() - R.get("junction_ask_at", -1e9) >= LOOK_EVERY_S):
                    R["junction_ask_at"] = robot.now()
                    R["junction_ask"] = asyncio.ensure_future(ASK_JUNCTION(robot, look_at.turn, look_at.onto_street))

            def until(head: float):
                past = past_end()
                look_while_walking()
                view = R.get("junction_view")
                if (metres is None and side and view and view["step"] == i and robot.now() - view["at"] <= VIEW_FRESH_S
                        and -past <= TURN_GPS_M):
                    conf, starts = path_toward(view["answer"], side)
                    if conf >= CONFIDENT and starts == "beside":  # the camera sees the path going off right here
                        R["opening"] = {"step": i, "at": (pose.x, pose.y), "seen_by": "camera"}
                        return {"outcome": "opening_seen", "side": "left" if side < 0 else "right", "seen_by": "camera",
                                "metres_to_turn": round(-past, 1)}
                if past > MISSED_M:
                    return {"outcome": "missed_turn", "detail": f"{past:.0f} m past where the turn should be, by GPS"}
                if metres is not None:
                    if math.hypot(pose.x - start_xy[0], pose.y - start_xy[1]) >= metres:
                        return {"outcome": "continued", "metres_to_turn": round(-past, 1)}
                    return None
                sr = side_ranges()
                outer = sr.get(60.0 * side) if sr and side else None  # the strip that looks across at the side
                if outer is not None:
                    if outer <= WALL_M:  # a wall, hedge or building line beside the path
                        seen["wall"], seen["gap_from"] = True, None
                        seen["lateral"] = outer * math.sin(math.radians(60.0))
                    elif seen["wall"] and outer >= GAP_M:  # ... and now a gap in it
                        if seen["gap_from"] is None:
                            seen["gap_from"] = (pose.x, pose.y)
                        elif math.hypot(pose.x - seen["gap_from"][0], pose.y - seen["gap_from"][1]) >= GAP_RUN_M:
                            R["opening"] = {"step": i, "at": seen["gap_from"], "lateral": seen["lateral"] or 2.0}
                            return {"outcome": "opening_seen", "side": "left" if side < 0 else "right",
                                    "metres_to_turn": round(-past, 1)}
                    else:
                        seen["gap_from"] = None
                # In the open (no wall to see a gap in), the GPS corner is the best guess: look there.
                if check_corner and abs(past) <= CORNER_M and not seen["wall"]:
                    R["corner_checked"] = i  # once per turn: look here even without an opening seen
                    return {"outcome": "at_gps_corner", "metres_to_turn": round(-past, 1)}
                return None

            after = sum(x["distance_m"] for x in R["steps"][i + 1:])

            def tick() -> None:  # the turn-by-turn cues go on while it approaches ("in about 15 steps, turn left")
                if narrator is not None:
                    left = max(0.0, -past_end())
                    narrator.tick(R["steps"], i, left, left + after)

            out = await drive(robot, pose, goal, max_s=SEGMENT_S, tol=0.0, line=line, still_ours=still_ours,
                              speed=lambda: min(SLOW_SPEED, R.get("speed", NAV_SPEED)), until=until, on_tick=tick,
                              to_go=lambda: max(0.0, MISSED_M - past_end()) if metres is None
                              else max(0.0, metres - math.hypot(pose.x - start_xy[0], pose.y - start_xy[1])),
                              sidewalk_only=SIDEWALK_ONLY and not needs_ok(st), no_grass=grass_rule(i))
            if out["outcome"] == "missed_turn" and narrator is not None:
                narrator.say("I think I missed the turn. Finding the way.", "turn")
            if out["outcome"] in ("stuck", "missed_turn"):
                out["reroutes_left"] = REROUTES_MAX - R["reroutes"]
            return out, ("ended" if out["outcome"] in ("ended", "fell") else None)
        if name == "inspect_junction":
            if i >= len(R["steps"]) - 1:
                return {"outcome": "error", "detail": "inspect_junction is for a step that ends in a turn"}, None
            intent = nav_intent.intents(R["steps"])[i]
            nxt = R["steps"][i + 1]
            side = turn_side(i)
            expected = intent.turn
            head0 = nav.heading_deg(robot)
            if head0 is None:
                return {"outcome": "no_compass", "detail": "the compass (IMU) isn't reporting"}, None
            sharp = abs(nav.wrap(nav_intent.intents(R["steps"])[i + 1].bearing_start - head0)) > 60.0
            looked = []
            sr = side_ranges() or {}
            view = R.get("junction_view")
            pending = R.pop("junction_ask", None)
            if view and view["step"] == i and robot.now() - view["at"] <= VIEW_FRESH_S:
                answer = view["answer"]  # asked while walking up: no standing still for it
                looked.append("camera, while walking")
            elif pending is not None and not sharp:  # a question already on its way: wait for that one
                try:
                    answer = await asyncio.wait_for(pending, 6.0)
                except Exception:
                    answer = None
            else:
                if pending is not None:
                    pending.cancel()
                if sharp and side:  # the strips only see +-60 deg: turn toward the turn to look, then back
                    await turn_to((head0 + side * LOOK_AROUND_DEG) % 360.0, 6.0)
                    sr = side_ranges() or sr
                answer = await ASK_JUNCTION(robot, expected, intent.onto_street)
                if sharp and side:
                    await turn_to(head0, 6.0)
            depth_open = None
            if side and sr:
                bearings = [b for b in sr if b * side > 0] if not sharp else [b for b in sr if abs(b) <= 30.0]
                depth_open = bool(bearings) and max(sr[b] for b in bearings) >= GAP_M
            vision_side = None
            sign_match = None
            crossing = False
            starts = None
            if answer is not None:
                looked.append("vision")
                vision_side, starts = path_toward(answer, side)
                crossing = bool(answer.get("crossing_ahead"))
                signs = " ".join(answer.get("street_signs") or []).lower()
                if signs and intent.onto_street:
                    sign_match = intent.onto_street.lower().split()[0] in signs
            if depth_open is not None:
                looked.append("depth")
            dist = gps_to_turn(i)
            looked.append("gps")
            if vision_side is not None:
                on_side = (vision_side >= CONFIDENT or (sign_match is True and vision_side >= 0.3)) and starts != "further"
                confidence = vision_side
            else:  # no answer from the vision model: depth and GPS together
                on_side = bool(depth_open) and dist <= 12.0
                confidence = 0.5 if on_side else 0.2
            if on_side and dist <= TURN_GPS_M:
                decision = "turn"
            elif dist < -MISSED_M:
                decision = "missed"
            else:
                decision = "not_this_one"  # no way there yet, or GPS says the turn is further on
            if crossing:
                R["crossing_seen"] = i
            if decision == "turn":
                R["turn_starts"] = starts
            NAV_LOG.write("junction", step=i, decision=decision, answer=answer, side_ranges=sr, depth_open=depth_open,
                          gps_to_turn=round(dist, 1), opening=R.get("opening"))
            out = {"outcome": "inspected", "decision": decision, "expected_turn": expected,
                   "path_on_expected_side": on_side, "confidence": round(confidence, 2), "evidence": looked,
                   "metres_to_turn_by_gps": round(dist, 1), "crossing_ahead": crossing, "sign_matches": sign_match,
                   "next_instruction": nxt["instruction"], "tries": R.get("junction_tries", 0)}
            log.info("junction at step %d: %s (vision %s, starts %s, depth open %s, gps %.1f m, side ranges %s)", i + 1,
                     decision, vision_side, starts, depth_open, dist, {f"{b:+.0f}": round(r, 1) for b, r in sr.items()})
            return out, None
        if name == "take_turn":
            if i >= len(R["steps"]) - 1:
                return {"outcome": "error", "detail": "no turn left on this route"}, None
            line = step_line(i)
            corner = line.pts[-1]
            moved = pose.relocate(*corner)  # we are at the corner: reset the position there
            nxt_i = i + 1
            nxt = R["steps"][nxt_i]
            R["waypoint"] = nxt_i
            R["junction_tries"] = 0
            narrator = AGENT.get("narrator")
            if nav.has_stairs(nxt):
                return {"outcome": "stairs", "instruction": nxt["instruction"], "reroutes_left": REROUTES_MAX - R["reroutes"]}, None
            HAPTIC.turn(nxt)
            if (needs_ok(nxt) and nxt_i not in R["approved"]) or R.get("crossing_seen") == i:
                # A road or a crossing: before any step toward it, face it and check for traffic. Clear:
                # follow_path walks the new step next (turning onto it first), with no decision in between.
                held = await crossing_gate(nxt_i)
                if held is not None:
                    return held
                R.pop("opening", None)
                log.info("turned onto step %d after checking the crossing; position reset by %.1f m", nxt_i + 1, moved)
                return {"outcome": "turned", "step": nxt_i + 1, "instruction": nxt["instruction"],
                        "position_corrected_m": round(moved, 1), "crossing": "checked for traffic: clear"}, None
            target = nav_intent.intents(R["steps"])[nxt_i].bearing_start
            op = R.pop("opening", None)
            starts = R.pop("turn_starts", None)
            R.pop("junction_view", None)
            if op is not None and op.get("step") == i and op.get("seen_by") != "camera":
                # The gap was first seen ahead on the side (the 60-degree strip): its middle is about
                # lateral * tan(30) + half a path's width further on, less the GAP_RUN_M walked to confirm it.
                # Walk that straight on, by distance (not by the GPS-blended position: biased GPS dragged a
                # position-based walk backwards, seen in the desk tests), then turn.
                ahead = min(4.0, op["lateral"] * math.tan(math.radians(30.0)) + 1.0) - GAP_RUN_M
                if ahead > 0.1:
                    await walk_forward(ahead)
            elif starts == "within_5m":  # the camera: the path goes off a few metres on
                await walk_forward(3.0)
            elif starts == "beside" or (op is not None and op.get("seen_by") == "camera"):
                await walk_forward(1.0)  # to the middle of it
            elif op is None:  # only GPS put the corner here (the field test turned a few metres short, onto grass)
                await walk_forward(GPS_CORNER_WALK_M)
            if not await turn_to(target):
                return {"outcome": "stuck", "detail": "couldn't turn to the new direction",
                        "reroutes_left": REROUTES_MAX - R["reroutes"]}, ("ended" if not still_ours() else None)
            for offset in (0.0, -30.0, 30.0):  # the way must be open: straight on, else a little either side
                if offset:
                    await turn_to((target + offset) % 360.0, 4.0)
                if local_ranges().get(0.0, 0.0) >= 1.5:
                    break
            else:
                await turn_to(target, 4.0)
                return {"outcome": "no_path_that_way", "detail": "after turning, nothing is open ahead",
                        "reroutes_left": REROUTES_MAX - R["reroutes"]}, None
            if narrator is not None:
                narrator.on_waypoint(nxt)
            log.info("turned onto step %d; position reset by %.1f m at the corner", nxt_i + 1, moved)
            return {"outcome": "turned", "step": nxt_i + 1, "instruction": nxt["instruction"],
                    "position_corrected_m": round(moved, 1)}, None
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
                              sidewalk_only=SIDEWALK_ONLY and not (i < len(R["steps"]) and needs_ok(R["steps"][i])),
                              no_grass=grass_rule(i))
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
            R.update(steps=new["steps"], waypoint=0, approved=[], distance_m=new["distance_m"], gate_failed=None,
                     gate_waiting=None)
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
            # A road question (the person's go-ahead opens the gate) only after Pupper's own check couldn't tell:
            # asked any earlier, their answer opens nothing, and the gate still checks for traffic itself.
            R["pending_ok"] = i if (i < len(R["steps"]) and R.get("gate_failed") == i) else None
            then = (" When they answer, call navigation with action continue and their answer as reply (or skip, if"
                    " they carried you past stairs; or stop).")
            if R["pending_ok"] is not None and AGENT.get("narrator") is not None:  # a road: the body asks it aloud
                AGENT["narrator"].on_gate(R["steps"][i])
                announce("nav", f"asking: {q}", "[navigation, not the person speaking] You reached a road, your body"
                         " couldn't make sure it is clear of traffic, and it already asked the person aloud to check"
                         " and say when it is safe. Don't repeat"
                         f" the question; wait for their answer.{then} Only continue once they say it is safe.",
                         "QUESTION", q[:120], ORANGE, 30)
            else:
                announce("nav", f"asking: {q}", f"[navigation, not the person speaking] Ask the person: {q}{then}",
                         "QUESTION", q[:120], ORANGE, 30)
            asked_on = R["id"]

            async def ask_again() -> None:  # nobody answered (in the field a question sat unanswered): once more
                await robot.sleep(REASK_S)
                if nav.ROUTE.get("id") == asked_on and nav.ROUTE.get("question") == q and not nav.ROUTE.get("running"):
                    gate = nav.ROUTE.get("pending_ok")
                    if AGENT.get("narrator") is not None and gate is not None:  # a road: "check for traffic" again
                        AGENT["narrator"].on_gate(nav.ROUTE["steps"][gate])
                    elif AGENT.get("narrator") is not None:
                        AGENT["narrator"].say(q, "turn")
                    else:
                        announce("nav", f"asking again: {q}", f"[navigation, not the person speaking] Ask the person"
                                 f" again, briefly: {q}{then}")

            asyncio.ensure_future(ask_again())
            return {"outcome": "asked"}, "asked"
        if name == "finish":
            arrived = bool(args.get("arrived"))
            summary = str(args.get("summary", ""))[:200]
            if arrived:  # the supervisor: "arrived" only where the route ends (the field test: said too early)
                left = metres_to_destination()
                if left > ARRIVE_DEST_M:
                    return {"outcome": "not_there_yet", "metres_left": round(left), "detail": f"I'm about {left:.0f} m"
                            f" from {R['destination']} by GPS (arrived means within {ARRIVE_DEST_M:.0f} m): keep going,"
                            " or finish with arrived false to give up"}, None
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
        nxt_call = None
        if last is None and R.pop("auto_start", False) and R["waypoint"] < len(R["steps"]):
            nxt_call = ("follow_path", {})
        elif last is not None:
            nxt_call = junction_chain(last)
        if nxt_call is not None and robot.now() - start <= JOB_MAX_S:
            log.info("navigator: %s %s (no decision needed)", nxt_call[0], json.dumps(nxt_call[1]))
            R["tool_now"] = nxt_call[0]
            last, end = await tool_call(*nxt_call)
            last["tool"] = nxt_call[0]
            NAV_LOG.write("call", tool=nxt_call[0], args=nxt_call[1], decided="auto", result=last)
            if end == "ended":
                return Result(False, last.get("detail", "ended"))
            continue
        if robot.now() - start > JOB_MAX_S:
            last = {"outcome": "time", "detail": f"this run took over {JOB_MAX_S:.0f} s"}
            name, args = "ask_person", {"question": "We've been going a long time. Should I keep going?"}
        else:
            robot.send_speed(0, 0, 0)  # a decision takes a second or more: stand still for it, not half a step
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
        R["tool_now"] = name
        last, end = await tool_call(name, args)
        last["tool"] = name
        NAV_LOG.write("call", tool=name, args=args, decided=type(brain).__name__, result=last)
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
            if arrived:
                HAPTIC.arrived()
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
                     pending_ok=None, gate_failed=None, gate_waiting=None, speed=AGENT.get("speed", NAV_SPEED), auto_start=True)
    AGENT.update(brain=make_brain(), history=[],
                 narrator=nav_narration.Narrator(robot, needs_ok, AGENT.get("level", nav_narration.DEFAULT_LEVEL)))
    AGENT.pop("fallback", None)
    HAPTIC.reset()
    brain = AGENT["brain"]
    if isinstance(brain, GeminiBrain):
        brain.tell(f"Take the person to {dest}. Google's route: {json.dumps(plan_summary())}")
    log.info("route to %s: %.0f m, %d steps; navigator: %s", dest, route["distance_m"], len(route["steps"]),
             type(brain).__name__)
    walk_min = route["distance_m"] / NAV_SPEED / 60.0
    short = (battery is not None and battery < walk_min * DRAIN_PCT_PER_MIN + RESERVE_PCT)
    stairs = [str(k + 1) for k, st in enumerate(route["steps"]) if nav.has_stairs(st)]
    roads = [str(k + 1) for k, st in enumerate(route["steps"]) if needs_ok(st)]
    found = route.get("place")
    intro = ((f"(Google Maps couldn't route to '{dest}' as an address; I found {found['name']}"
              f"{', ' + found['address'] if found.get('address') else ''} and route there. If that's the wrong place,"
              " stop and give a more exact name.) " if found else "")
             + f"Route to {dest}: {nav.say_distance(route['distance_m'])} in {len(route['steps'])} steps. First: "
             f"{route['steps'][0]['instruction']}. I walk it myself, steering around things in the way, and tell you"
             " how it goes; at a road I stop, check for traffic myself and cross when it is clear"
             + (f" (steps {', '.join(roads)})" if roads else "")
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
    if action == "grass_ok":  # "the grass is fine": the grass rule is lifted for the step it is on
        if not R:
            return Result(False, "there is no route; the grass rule only matters while navigating")
        R["grass_ok"] = R["waypoint"]
        if not R.get("running") and R.get("question"):
            R["auto_start"] = True
            return await start_run(robot, "Okay, walking on the grass for this stretch.")
        return Result(True, "okay: I'll walk on the grass for this stretch of the route (until the next turn)."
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
        if R.get("watching_road"):
            return Result(True, "I'm at a road, checking for traffic myself: I cross when it is clear, and I tell the"
                                " person to wait meanwhile. Nothing to do; say stop to end the route")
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
            if k not in R["approved"]:
                R["approved"].append(k)
            R["pending_ok"] = R["gate_failed"] = R["gate_waiting"] = None
            opening = lambda n: n.on_waypoint(nav.ROUTE["steps"][k])  # noqa: E731  "turn left now onto Serra Street"
        if re.search(r"(?i)\bgrass\b.*\b(fine|ok(ay)?|alright|safe)\b|\b(walk|go) on the grass\b", words):
            R["grass_ok"] = R["waypoint"]  # "the grass is fine, go on"
        if isinstance(brain, GeminiBrain):
            brain.tell(f"The person answered: {words or 'continue'}")
        plain = not words or re.fullmatch(r"(?i)\W*(yes|yeah|ok(ay)?|go( on| ahead)?|continue|it'?s (safe|clear)( to cross)?|"
                                          r"safe|clear|all clear|you can go|let'?s go)\W*(,?\s*(go|now|please))?\W*", words)
        R["auto_start"] = bool(plain)  # a plain go-ahead: walk at once; anything else: the brain reads it first
        return await start_run(robot, "Going on" + (f" (the person said: {words})" if words else "") + ".", opening)
    return Result(False, f"unknown action '{action}'; it is one of continue, skip, status, slower, faster, quieter,"
                         " more_detail, grass_ok, facing_north, stop")


@tool(
    "navigate",
    "Walk the person to a place outdoors: 'take me to Green Library', 'walk me to the bookstore'. You get Google's"
    " walking route and walk it yourself, steering around things in the way and rerouting if it is blocked. You"
    " are told how it goes. At a road your body stops, checks for traffic itself, tells the person to wait, and"
    " crosses when it is clear; it asks the person only when it can't tell. It needs GPS (outdoors), so not"
    " for finding things in a room (that is find).",
    destination=Param("string", "Where to, as you would type it into Google Maps: 'Green Library, Stanford'."),
)
async def navigate_tool(robot: Robot, destination: str) -> Result:
    return await navigate(robot, destination)


@tool(
    "navigation",
    "The navigation in progress. 'continue': go on after you asked the person something; pass their answer as"
    " reply (for a road it couldn't see well enough to check: only once they say it is safe). 'skip': they carried you past a"
    " step (stairs). 'status':"
    " 'where are we?', 'how far is it?': gives a sentence to say. 'slower' / 'faster': walking speed (works while"
    " walking). 'quieter' / 'more_detail': how much you say along the way ('talk less', 'more detail')."
    " 'facing_north': the person says you are facing north now (sets your compass; works with no route)."
    " 'grass_ok': the person says it's fine to walk on the grass here (you never walk on grass otherwise; it"
    " lasts until the next turn). 'stop': end it.",
    action=Param("string", "continue, skip, status, slower, faster, quieter, more_detail, grass_ok, facing_north or stop.",
                 enum=["continue", "skip", "status", "slower", "faster", "quieter", "more_detail", "grass_ok",
                       "facing_north", "stop"]),
    reply=Param("string", "What the person said, for continue: 'it's safe, go', 'go left around the bench'.", required=False),
)
async def navigation_tool(robot: Robot, action: str, reply: str = "") -> Result:
    return await navigation(robot, action, reply)
