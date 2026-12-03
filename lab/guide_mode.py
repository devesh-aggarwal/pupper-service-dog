"""Guide mode: Pupper leads a person who holds its handle to a thing in the room.

For someone who is blind or has low vision, holding Pupper's short rigid handle: "take me to the
chair", "lead me to the door". Blind mode's find walks up to a thing *alone* and beeps so the person
walks to the sound; guide walks there *with the person behind it*, so it has to leave room for them:

  guide(what)        look for the thing (the detector, else Gemma), then turn to look around in
                     60-degree steps, saying so first. It doesn't roam with someone holding on:
                     not seen after a full circle, it says so. Seen: it leads the person there.
  guiding(action)    while leading: "slower", "faster", "status". "Stop" is the stop tool, as always.

How leading differs from find's walk-up:
  - the person is HANDLE_M behind Pupper and about PERSON_W wide, so the planner (nav_agent's
    choose_heading) wants more open floor (CLEAR_M, SIDE_M here). The person walks Pupper's path a
    handle-length late and cuts corners; the wider clearance is what keeps them off what Pupper went
    around (in the desk tests' corners they clear it by 15-45 cm). Holding straight past an obstacle
    before turning back was tried and made it worse: without knowing where the obstacle is, the turn
    after the hold swung the person into it;
  - the camera is 22 cm up and the depth sense sees only where things meet the floor, so Pupper would
    happily walk under a table and lead the person into it. A close table, bed, couch, bench or chair
    the detector sees closes its whole width (OVERHANG): never lead under or between its legs;
  - turns are announced and slow: before any turn in place it stops, says "Turning left", waits
    CUE_S, and turns at TURN_DEG_S; while walking it steers at most STEER_DEG_S;
  - it stops just short of the thing (Lab 5's stop row) (the person is behind it) and says where the thing is from
    the person's side, in their steps.

What it can't do yet (see README): sense the handle (it doesn't know if the person let go or
stopped), see drops or stairs, or remember places. A sighted spotter walks with every test.

The target tracking is blind mode's (blind.target_box: the detector's box, or Gemma's through the eyes
service, which tracks what blind.WANTED names), moved on by the turning and walking done since each
box's frame was taken, as walk_up does: on the Pi a box arrives 1-3 s late.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time

import blind_mode as blind
import collapse_watch
import deaf_mode as deaf
import fisheye_geom
import haptic_leash
import nav_agent
import vision
from part3_follow import prepare_to_move
from robot_api import FELL_MESSAGE, LLM_CMD_RATE, LOCOMOTION, LOCOMOTION_CONTROLLER, Result, Robot, with_note
from tool_registry import Param, tool

log = logging.getLogger("vision")

SPEED_LEVELS = [0.2, 0.25, 0.3]  # m/s; a blind person on a handle walks slowly indoors (0.2 is the policy's minimum)
DEFAULT_SPEED_I = 1
TURN_DEG_S = 30.0  # turning in place: slow, so the person on the handle can turn with it
STEER_DEG_S = 20.0  # the sharpest curve while walking
CUE_S = 1.0  # stand still this long after saying "turning left", before turning
REPEAT_S = 6.0  # the same cue again within this: not said (and no pause: they just heard it)
PROGRESS_S = 5.0  # walking with nothing said this long: say how it's going (where it is, how far)
HANDLE_M = 0.8  # the person's feet are about this far behind Pupper's camera
PERSON_W = 0.6  # the person's width
STEP_M = 0.75  # one of the person's steps
CLEAR_M = 1.2  # a direction open less than this is not led into (nav_agent's, for a robot alone, is 1.0)
SIDE_M = 0.8  # ... nor one whose neighbouring strips are closer than this (nav_agent's 0.5): room for the person
# How close, Lab 5's way (follow_me_pupper/lab/target_lock.py, step 4): the row of the YOLO box's bottom edge in
# the 572 px view, against rows measured on the robot. Not metres: on the robot (2026-12-02) "0.5 m" from the row
# (0.22 / tan) was row ~361 px, and it stopped a metre early, at trash cans in front of the chair.
NEAR_ROW = fisheye_geom.SLOW_NEARNESS  # 334 px, where Lab 5's follower starts slowing: walk straight at it from here
STOP_ROW = (fisheye_geom.STOP_BOTTOM - fisheye_geom.STOP_TOLERANCE_PX) / fisheye_geom.IMAGE_HEIGHT  # 439 px: arrived
TURN_IN_PLACE_DEG = 35.0  # facing farther off than this: turn in place first (guide mode's own; navigation's is wider)
STUCK_S = 8.0  # nothing open this long: stuck (guide mode's own; navigation waits longer)
ARRIVE_FIXES = 2  # STOP_ROW said by this many boxes of it, standing still between them (as blind mode's walk-up)
BLIND_WALK_M = 0.6  # never walk farther than this on one box; stand and wait for a newer one
LOST_S = 10.0  # no box this long: stop and say so (no searching on its own with a person holding on)
SEE_S = 15.0  # after the search saw it: how long to wait for the tracking's first box
TARGET_FRESH_S = blind.TARGET_FRESH_S
MAX_S = 120.0  # one guide, standing and looking included
SWEEP_STEP_DEG = 60.0
SWEEP_STEPS = 5  # 5 turns + the look before the first = 6 looks around the circle
OVERHANG = {"dining table", "bed", "couch", "bench", "chair", "toilet"}  # things a person can walk into above the floor
OVERHANG_PAD_DEG = 15.0  # each side of its box: the person is wider than Pupper
OVERHANG_NEAR = 0.55  # Lab 5's row of its base at least this (about 1.4 m): close enough to matter
BLOCKED_M = 0.3  # what a closed direction reads
# Where the person says it is ("the chair behind the trash cans"): Pupper trusts them, even when it can't see the thing.
# It leads to the landmark first (the detector's box, else Gemma's), around it when the thing is behind or past it,
# then looks for the thing from there. (2026-12-03: told the chair was behind the trash cans, it led to the chair it
# could see, someone else's, instead.)
AROUND_WORDS = ("on the other side of", "the other side of", "other side of", "behind", "past", "beyond", "around")
BY_WORDS = ("to the left of", "to the right of", "in front of", "next to", "close to", "beside", "near", "by")
AROUND_TURN_DEG = 75.0  # at the landmark: turn this far to one side ...
AROUND_M = 1.0  # ... walk this far, past it (two trash cans side by side are about 0.8 m wide) ...
AROUND_BACK_DEG = 105.0  # ... then turn back this far, to face the space behind it
AROUND_CLEAR_M = 0.5  # that walk stops at anything closer than this ahead
AROUND_OPEN_M = 0.8  # a side open at least this far is the way round (the walk itself stops at AROUND_CLEAR_M; on the
#                       robot 2026-12-03 the LiDAR read ~1.3 m on open floor, so asking 1.5 m found neither side open)
DEPTH_WAIT_S = 3.0  # going around: wait this long for the depth sense when it has a gap
LANDMARK_HOLD_S = 1.0  # at the landmark: its strip closed ahead this long (one noisy depth frame is not arriving) ...
NO_DEPTH_S = 20.0  # no depth sense this long while leading: stop and say so (a gap of a few seconds is waited out)
LANDMARK_NEAR_M = 2.0  # ... and its box, when that says how far, no farther than this (else it's something before it)

GUIDE: dict = {"name": "", "speed_i": DEFAULT_SPEED_I, "stops": -1, "phase": "", "dist_m": None, "walked_m": 0.0}


# ============================================================ what the robot does
def say(text: str) -> None:
    """Say it out loud at once in the web app's own voice (the same nav_say events navigation's
    narrator uses: instant, word for word, captioned; Gemini doesn't repeat them)."""
    ev = deaf.EVENTS.emit("nav_say", text, None, "")
    ev["data"] = {"say": text, "priority": "turn"}


def speed() -> float:
    return SPEED_LEVELS[GUIDE["speed_i"]]


def guiding_now(robot: Robot) -> bool:
    """Is a guide queued or running (judged by the queue, so a stop since makes it stale)?"""
    return bool(GUIDE["name"]) and GUIDE["stops"] == robot.stops and (robot.current is not None or not robot.commands.empty())


def range_m(near: float | None) -> float | None:
    """Lab 5's row of a floor point -> metres from the camera (fisheye_geom.floor_m; None: unknown)."""
    return None if near is None else fisheye_geom.floor_m(near)


def box_span_deg(box: list) -> tuple[float, float]:
    """A box's bearings, left edge to right edge, along its base (degrees, + right)."""
    x, y, w, h = box
    a = fisheye_geom.bearing_deg(x, min(0.99, y + h))
    b = fisheye_geom.bearing_deg(x + w, min(0.99, y + h))
    centre = fisheye_geom.box_bearing_deg(box)
    return (a if a is not None else centre - w * 90.0), (b if b is not None else centre + w * 90.0)


def overhangs(name: str) -> list[tuple[float, float, str]]:
    """Close things a person could walk into above the floor (not the one we're going to):
    (left bearing, right bearing, label), padded for the person's width."""
    out = []
    for d in vision.fresh() or []:
        if d["label"] not in OVERHANG or vision.matches(name, d["label"]):
            continue
        n = fisheye_geom.box_nearness(d["box"])
        if n is None or n < OVERHANG_NEAR:
            continue
        a, b = box_span_deg(d["box"])
        out.append((min(a, b) - OVERHANG_PAD_DEG, max(a, b) + OVERHANG_PAD_DEG, d["label"]))
    return out


def guide_ranges(name: str, aim: float, dist: float | None) -> dict[float, float] | None:
    """How far each direction is open for the person and Pupper together, by bearing (+ right); None
    with no fresh depth sense (then Pupper doesn't walk). Close named things close their direction
    (not the thing we're going to); overhangs close their whole width; the target's own strip is
    open up to it when the nearest thing there is about where the target is."""
    strips = vision.fresh_freespace()
    if strips is None:
        return None
    named = blind.sector_ranges(strips)
    ranges = {b: named[n] for n, b in blind.SECTORS}
    if dist is not None:
        mine = min(ranges, key=lambda s: abs(s - aim))
        if ranges[mine] >= dist - 0.3:
            ranges[mine] = max(ranges[mine], dist + 0.5)
    for d in vision.fresh() or []:
        if vision.matches(name, d["label"]) or not vision.is_close(d):
            continue
        b = fisheye_geom.box_bearing_deg(d["box"])
        nearest = min(ranges, key=lambda s: abs(s - b))
        ranges[nearest] = min(ranges[nearest], BLOCKED_M)
    for lo, hi, _ in overhangs(name):
        for b in ranges:
            if lo <= b <= hi:
                ranges[b] = min(ranges[b], BLOCKED_M)
    return ranges


def blocked_ahead(name: str, depth: bool = True) -> str | None:
    """The supervisor, for a step forward: the depth sense, close named things (not the target), and
    overhangs straight ahead. Why not, or None."""
    for d in vision.fresh() or []:
        if vision.matches(name, d["label"]):
            continue
        if vision.is_close(d) and vision.in_ahead(d):
            return f"a {d['label']} is right in front of me, {vision.how_close(d)}"
    for lo, hi, label in overhangs(name):
        if lo <= 0.0 <= hi:
            return f"a {label} is ahead, and I won't lead you into it or under it"
    if depth and vision.USE_DEPTH:
        why = vision.freespace_blocked(0.1, 0.0)
        if why:
            return why
    return None


def side_words(bearing: float) -> str:
    return ("straight ahead" if abs(bearing) <= 12 else
            f"a little to your {'right' if bearing > 0 else 'left'}" if abs(bearing) <= 35 else
            f"to your {'right' if bearing > 0 else 'left'}")


def where_is(what: str, near: str = "") -> tuple[str, str, str]:
    """(the thing, where it is from the landmark, the landmark): ('chair', 'behind', 'trash cans') from
    what='the chair', near='behind the trash cans', or from what='the chair behind the trash cans' alone.
    No landmark: ('chair', '', '')."""
    name = blind.thing_name(what)
    text = " ".join(str(near or "").lower().split()).strip(".!?")
    words = sorted(AROUND_WORDS + BY_WORDS, key=len, reverse=True)
    if not text:
        for rel in words:
            i = f" {name} ".find(f" {rel} ")
            if i > 1:
                name, text = name[:i - 1].strip(), name[i:]
                break
    for rel in words:
        if text.startswith(rel + " "):
            landmark = blind.thing_name(text[len(rel):])
            return (name, rel, landmark) if landmark else (name, "", "")
    return (name, "by", blind.thing_name(text)) if blind.thing_name(text) else (name, "", "")


def steps_words(m: float) -> str:
    n = max(1, round(m / STEP_M))
    return "one step" if n == 1 else f"about {n} steps"


async def guide(robot: Robot, what: str, near: str = "") -> Result:
    name, rel, landmark = where_is(what, near)
    if not name:
        return Result(False, "what should I take you to? e.g. guide(what='the chair')")
    if guiding_now(robot):
        return Result(True, f"already taking you to the {GUIDE['name']}; you will be told when we get there. To go"
                            " somewhere else instead, call stop first")
    busy = next((d["name"] for d in (blind.EXPLORING, blind.WANTED) if d["name"] and d.get("stops") == robot.stops), "")
    if busy and (robot.current is not None or not robot.commands.empty()):
        return Result(False, f"I'm busy looking for the {busy}; call stop first, then guide")
    if not vision.eyes_alive():
        return Result(False, "I can't lead you without my eyes: the eyes service (vision/eyes.py) isn't running, so I"
                             " can't see what is in the way")
    from part2_walk import check_move  # here, not at the top: the lab's walk, for its limits

    speeds = robot.speeds()
    limits = speeds.limits
    turn = max(limits.wz_min, min(TURN_DEG_S, speeds.turn))
    refused = check_move(SPEED_LEVELS[-1], 0.0, turn, 1.0, limits)
    if refused:
        return Result(False, f"can't lead: {refused}{speeds.where}")
    note = await prepare_to_move(robot)
    if robot.fallen:
        return Result(False, FELL_MESSAGE)
    vision.wake(MAX_S)
    state = robot.state_after_queue
    walker = robot.walking_controller(state)
    then = state if walker != LOCOMOTION_CONTROLLER else LOCOMOTION
    GUIDE.update(name=name, stops=robot.stops, phase="looking", dist_m=None, walked_m=0.0)
    blind.EXPLORING.update(name=name, since=time.time(), stops=robot.stops)  # find and beacon wait while we lead
    dt = 1.0 / LLM_CMD_RATE

    def done(ok: bool, text: str, spoken: str = "") -> Result:
        robot.send_speed(0, 0, 0)
        nav_agent.NAV_LOG.snap(robot, "guide_end", target=name, ok=ok, text=text)
        if ok:
            nav_agent.HAPTIC.arrived()  # the leash: three slow pulses
        elif GUIDE["phase"] == "leading" and nav_agent.HAPTIC.held is None:  # not twice: STOP for what's in the way
            nav_agent.HAPTIC.sender.cue("stop")  # the leash: one long buzz
        GUIDE.update(name="", phase="")
        blind.EXPLORING.update(name="", since=0.0)
        blind.WANTED.update(name="", since=0.0)
        if spoken:
            say(spoken)
        blind.announce("guide", text, f"[robot, not the person speaking] {text}. " + (
            "Your body has already said where it is: don't repeat it; ask if they need anything else. Don't start"
            " another move (no follow) unless they clearly ask for one." if ok and spoken
            else "Tell the person in one short sentence."), name.upper(), "here" if ok else text[:60],
            blind.GREEN if ok else blind.ORANGE)
        return Result(ok, text)

    async def hold(seconds: float) -> bool:
        """Stand still (the legs still need a speed every tick). False if it fell."""
        end = robot.now() + seconds
        while robot.now() < end - 1e-6:
            if robot.fallen:
                return False
            robot.send_speed(0, 0, 0)
            await robot.sleep(dt)
        return True

    async def turn_by(deg: float, sent: list) -> bool:
        """Turn in place by deg (+ left), slowly. False if it fell."""
        wz = math.copysign(turn, deg)
        end = robot.now() + abs(deg) / turn
        while robot.now() < end - 1e-6:
            if robot.fallen:
                return False
            robot.send_speed(0.0, 0.0, wz)
            sent.append((robot.now(), wz * dt, 0.0))
            await robot.sleep(dt)
        robot.send_speed(0, 0, 0)
        return True

    async def search(target: str, sign: float = 1.0, toward: float | None = None, ask: str = "") -> dict | None:
        """Look, then turn in SWEEP_STEP_DEG steps (sign +1: to the left) until target is seen. toward: of two in view, the one nearest this bearing."""
        sent: list = []
        for k in range(SWEEP_STEPS + 1):
            if not await hold(0.6):
                return None
            hit = await vision.seen_now(target, toward, ask=ask)
            if hit or k == SWEEP_STEPS:
                return hit
            if k == 0:
                say(f"I don't see the {target} yet. Turning to look around. Stay with me.")
                if not await hold(CUE_S):
                    return None
            if not await turn_by(sign * SWEEP_STEP_DEG, sent):
                return None
        return None

    async def lead(target: str, final: bool = True, seen_at: float = 0.0, ask: str = "") -> Result | None:
        """Lead the person to target. final False (a landmark on the way): None on getting there, instead of
        arriving. seen_at: its bearing when seen (of two in view, the one nearest where we're heading is the one).
        ask: what Gemma tracks, when it is more than the detector's name ('chair behind the trash cans')."""
        ask = ask or target
        no_depth_since: float | None = None
        start = robot.now()
        walked = 0.0
        sent: list[tuple[float, float, float]] = []  # (robot time, degrees turned, metres walked), for late boxes
        aim = seen_at
        dist_fix: float | None = None  # metres to it at the newest box's frame (None: its base unknown)
        fix_time = -1.0
        fix_arrived = robot.now()
        walked_since = 0.0  # since the newest box's frame
        last_seen: float | None = None
        there_since: float | None = None  # a landmark: its strip closed ahead since
        side = 0.0  # going around something on this side (+1 right, -1 left)
        cued = False  # "turning left" said for the turn now under way
        stuck_since: float | None = None
        close_fixes: set[float] = set()  # the boxes (their frame times) whose bottom edge reached STOP_ROW
        near_fix: float | None = None  # the newest box's bottom-edge row (Lab 5's distance sensor), None: unknown
        said_at: dict[str, float] = {}  # each cue, when it was last said
        last_cue = {"at": robot.now()}  # when any cue was last said ("Let's go" just now)
        around = False  # "something's in the way" said, "we're past it" not yet

        def cue(text: str) -> bool:
            """Say a cue, unless the same one was said within REPEAT_S. True if said."""
            if robot.now() - said_at.get(text, -1e9) < REPEAT_S:
                return False
            say(text)
            said_at[text] = last_cue["at"] = robot.now()
            return True

        GUIDE["phase"] = "leading"
        blind.WANTED.update(name=ask, since=time.time(), stops=robot.stops)  # the eyes service tracks it (Gemma)
        while robot.now() - start < MAX_S:
            if robot.fallen:
                return done(False, FELL_MESSAGE)
            collapse_watch.hold_off(robot, 3.0)  # the person we lead may crouch or sit down at the end
            det = vision.visible(target, toward=aim)  # YOLO's box first: Lab 5's sensor, a real bottom edge, 5 times a second
            gem = None if det else blind.target_box(ask)
            hit = (det["box"], "detector", True) if det else (gem if gem and gem[1] != "detector" else None)
            if hit:
                box, source, bottom_known = hit
                taken = blind.TARGET["time"] if source != "detector" else vision.VISION["time"]
                if taken != fix_time:
                    fix_time = taken
                    frame_at = robot.now() - max(0.0, time.time() - taken)
                    since = [(dw, dx) for t, dw, dx in sent if t >= frame_at]
                    aim = fisheye_geom.box_bearing_deg(box) + sum(dw for dw, _ in since)
                    walked_since = sum(dx for _, dx in since)
                    # A box with no bottom edge (the eyes only pointed) has no range: steer on it, never arrive from it.
                    # The depth strip there is the nearest thing, not it: 2026-12-02 it "arrived" at trash cans.
                    near_fix = fisheye_geom.box_nearness(box) if bottom_known else None
                    dist_fix = range_m(near_fix)  # rough metres: only for words and the planner's own strip
                    log.info("guide %s: box from %s, now at %+.0f deg, bottom edge %s (stop at %.0f px); walked %.1f m",
                             target, source, aim, "unknown" if near_fix is None else
                             f"{near_fix * fisheye_geom.IMAGE_HEIGHT:.0f} px", STOP_ROW * fisheye_geom.IMAGE_HEIGHT, walked)
                    fix_arrived = robot.now()
                    last_seen = robot.now()
            if last_seen is None:
                if robot.now() - start > SEE_S:
                    return done(False, f"I saw the {target}, but then couldn't keep it in view; I stopped where we are",
                                f"I've lost sight of the {target}. I've stopped.")
                await hold(dt)
                continue
            if robot.now() - last_seen > LOST_S:
                return done(False, f"lost sight of the {target} on the way, after {walked:.1f} m; I stopped where we are."
                                   " Ask the person whether to look again (call guide again) or stop",
                            f"I've lost sight of the {target}. I've stopped.")
            dist = None if dist_fix is None else max(0.0, dist_fix - walked_since)
            GUIDE["dist_m"] = dist
            GUIDE["walked_m"] = walked
            near = None if near_fix is None else fisheye_geom.row_after_walking(near_fix, walked_since)
            if near_fix is not None and near_fix >= STOP_ROW and abs(aim) <= 35.0:  # the box itself says so
                close_fixes.add(fix_time)
            else:
                close_fixes.clear()
            if 0 < len(close_fixes) < ARRIVE_FIXES:
                if not await hold(dt):  # close, by one box: stand still until another one says so too
                    return done(False, FELL_MESSAGE)
                continue
            if close_fixes and not final:  # at the landmark: the caller goes on from here
                robot.send_speed(0, 0, 0)
                return None
            if close_fixes:
                ahead = (dist or 0.0) + HANDLE_M
                spoken = f"We're at the {target}. It's {side_words(aim)}, {steps_words(ahead)} in front of you, just past me."
                return done(True, f"arrived at the {target}: it is {side_words(aim)}, {steps_words(ahead)} in front of"
                                  " the person, just past me", spoken)
            if walked >= robot.speeds().limits.distance_max:
                return done(False, f"stopped after {walked:.1f} m (at most {robot.speeds().limits.distance_max:g} m in one"
                                   f" guide): the {target} is still ahead", "I've stopped. It's still ahead of us.")
            if sum(dx for t, _, dx in sent if t >= fix_arrived) >= BLIND_WALK_M:
                await hold(dt)  # walked far on an old box: stand and wait for a newer one
                sent.append((robot.now(), 0.0, 0.0))
                continue
            # where to go: straight at it when close, else the planner with room for the person
            ranges = guide_ranges(target, aim, dist)
            if ranges is None:  # no depth sense just now (the phone lost the floor; the fisheye's stood down): never
                # walk, but don't give up either: turn in place toward it if it is off to one side, else wait
                no_depth_since = robot.now() if no_depth_since is None else no_depth_since
                if robot.now() - no_depth_since > NO_DEPTH_S:
                    return done(False, f"stopped on the way to the {target}: no depth sense for {NO_DEPTH_S:.0f} s (is the"
                                       " phone streaming?), so I can't see what's in the way", "I can't see the floor ahead. I've stopped.")
                wz = -math.copysign(turn, aim) if abs(aim) > TURN_IN_PLACE_DEG else 0.0
                if wz and not cued:
                    cued = True
                    if cue(f"Turning {'right' if aim > 0 else 'left'}."):
                        if not await hold(CUE_S):
                            return done(False, FELL_MESSAGE)
                        continue
                stuck_since = None
                nav_agent.NAV_LOG.snap(robot, "guide", every=1.0, target=target, aim=round(aim), why="no depth: waiting",
                                       wz=round(wz), walked=round(walked, 2))
                robot.send_speed(0.0, 0.0, wz)
                sent.append((robot.now(), wz * dt, 0.0))
                aim += wz * dt
                await robot.sleep(dt)
                continue
            no_depth_since = None
            approaching = near is not None and near >= NEAR_ROW
            if approaching:
                choice: float | None = aim
            else:
                unknown = {b for n, b in blind.SECTORS if n in vision.unknown_strips()}
                choice = None if ranges is None else nav_agent.choose_heading(aim, ranges, side, clear=CLEAR_M, side_m=SIDE_M,
                                                                              unknown=unknown)
                if choice is None and ranges is not None:  # nothing with room on both sides: turn to look past it
                    # (a side nothing has looked at yet counts: the phone's LiDAR sees it once Pupper faces it)
                    wide = [b for b, r in ranges.items() if abs(b) >= 45.0 and (r >= CLEAR_M or b in unknown)
                            and (not side or b * side > 0)]
                    if wide:
                        choice = min(wide, key=lambda b: abs(b - aim))
            toward = None if ranges is None else ranges[min(ranges, key=lambda b: abs(b - aim))]
            in_way = toward is not None and toward < CLEAR_M  # the way to the thing itself is closed
            if (not final and in_way and abs(aim) <= 15.0 and "center" not in vision.unknown_strips()
                    and (dist is None or dist <= LANDMARK_NEAR_M)):  # a landmark: its own strip closes in front of us
                there_since = robot.now() if there_since is None else there_since
                if robot.now() - there_since >= LANDMARK_HOLD_S:
                    robot.send_speed(0, 0, 0)
                    return None
                if not await hold(dt):  # stand still while it makes sure
                    return done(False, FELL_MESSAGE)
                continue
            there_since = None
            if choice is not None and choice != aim and not side:
                side = math.copysign(1.0, choice) if choice else 0.0
                if side and in_way:
                    around = cue(f"Something's in the way. Going around it to the {'right' if side > 0 else 'left'}.") or around
            elif choice == aim and side:
                side = 0.0  # past it: the way to the thing is open again
            if around and not in_way and not side:
                around = not cue(f"We're past it. Heading for the {target}.")
            vx = wz = 0.0
            why = ""
            # close and straight ahead, the depth sense's nearest thing there is the thing itself: only named things stop it
            blocked = blocked_ahead(target, depth=not (approaching and abs(aim) <= 15.0)) if choice is not None else None
            if choice is None:
                why = "nothing open enough for both of us"
            elif abs(choice) > TURN_IN_PLACE_DEG or (blocked and abs(choice) > blind.AIM_DEG):
                # turn in place: the way is to one side, or a step forward is blocked and the open way is to one side
                if not cued:
                    cued = True
                    if cue(f"Turning {'right' if choice > 0 else 'left'}."):
                        if not await hold(CUE_S):
                            return done(False, FELL_MESSAGE)
                        continue
                wz = -math.copysign(turn, choice)  # a right turn is a negative wz
                why = blocked or ""
            elif blocked:
                why = blocked
            else:
                cued = False
                vx = speed()
                wz = max(-STEER_DEG_S, min(STEER_DEG_S, -nav_agent.STEER_GAIN * choice))
                if robot.now() - last_cue["at"] >= PROGRESS_S:
                    cue(f"Keep going. The {target} is {side_words(aim)}." + (" Almost there." if approaching else ""))
            if why and not wz and stuck_since is None:
                cue("Wait. Something is in the way.")
            nav_agent.HAPTIC.obstacle(bool(why), vx > 0, robot.now())  # the leash: STOP held 1 s, GO walking on
            nav_agent.NAV_LOG.snap(robot, "guide", every=1.0, target=target, source=source, aim=round(aim),
                                   choice=None if choice is None else round(choice), why=why, vx=round(vx, 2),
                                   wz=round(wz), walked=round(walked, 2), bottom_px=None if near is None else
                                   round(near * fisheye_geom.IMAGE_HEIGHT), stop_px=round(STOP_ROW * fisheye_geom.IMAGE_HEIGHT),
                                   ranges=None if ranges is None else {f"{b:+.0f}": round(r, 2) for b, r in ranges.items()})
            if why:
                stuck_since = robot.now() if stuck_since is None else stuck_since
                if robot.now() - stuck_since > STUCK_S:
                    return done(False, f"stopped on the way to the {target}: {why}; I couldn't find a way around with"
                                       " room for you. Ask the person to help, or stop",
                                "I can't find a way through with room for you. I've stopped.")
            else:
                stuck_since = None
            robot.send_speed(vx, 0.0, wz)
            sent.append((robot.now(), wz * dt, vx * dt))
            if len(sent) > 15 * LLM_CMD_RATE:
                del sent[:len(sent) - int(15 * LLM_CMD_RATE)]
            walked += vx * dt
            walked_since += vx * dt
            aim += wz * dt  # a left turn (wz > 0) swings a thing on the left (aim < 0) toward ahead
            await robot.sleep(dt)
        return done(False, f"gave up after {MAX_S:.0f} s: the {target} is still ahead", "I've stopped. It's still ahead of us.")

    async def ranges_ahead(avoid: str) -> dict[float, float] | None:
        """guide_ranges for straight ahead, standing still up to DEPTH_WAIT_S through a gap in the depth sense."""
        end = robot.now() + DEPTH_WAIT_S
        while True:
            r = guide_ranges(avoid, 0.0, None)
            if r is not None or robot.now() >= end or robot.fallen:
                return r
            robot.send_speed(0, 0, 0)
            await robot.sleep(dt)

    async def go_around() -> float | None:
        """At the landmark: around it on the side that is open (right first), then turn to face the space behind
        it. Which way to look on from there (+1: left), or None if it fell."""
        sent: list = []
        side, way = 1.0, False
        for side in (1.0, -1.0):
            say(f"Going around the {landmark} to the {'right' if side > 0 else 'left'}. Stay with me.")
            turned = AROUND_TURN_DEG if side > 0 else 2 * AROUND_TURN_DEG  # the second try turns back past the start
            if not await hold(CUE_S) or not await turn_by(-side * turned, sent) or not await hold(0.8):
                return None  # (the 0.8 s: the depth sense looks the new way)
            r = await ranges_ahead(landmark)
            nav_agent.NAV_LOG.snap(robot, "guide_around_check", target=name, landmark=landmark,
                                   side="right" if side > 0 else "left", ahead=None if r is None else round(r[0.0], 2))
            if r is not None and r[0.0] >= AROUND_OPEN_M:
                way = True
                break
        if not way:  # closed both ways: face it again and look from here
            say(f"I can't get around the {landmark}. Looking from here.")
            return 1.0 if await turn_by(-AROUND_TURN_DEG, sent) else None
        walked = 0.0
        while walked < AROUND_M - 1e-6:
            if robot.fallen:
                return None
            r = await ranges_ahead(landmark)
            if blocked_ahead(landmark) or r is None or r[0.0] < AROUND_CLEAR_M:
                break
            robot.send_speed(speed(), 0.0, 0.0)
            walked += speed() * dt
            await robot.sleep(dt)
        robot.send_speed(0, 0, 0)
        nav_agent.NAV_LOG.snap(robot, "guide_around", target=name, landmark=landmark, side="right" if side > 0 else "left",
                               walked=round(walked, 2))
        say(f"Turning {'left' if side > 0 else 'right'} to look {rel} the {landmark}.")
        if not await hold(CUE_S) or not await turn_by(side * AROUND_BACK_DEG, sent):
            return None
        return side

    def bearing_of(hit: dict) -> float:
        return fisheye_geom.box_bearing_deg(hit["box"]) if hit.get("box") else 0.0

    async def job() -> Result:
        try:
            if robot.fallen:
                return done(False, FELL_MESSAGE)
            res = await robot.switch_to(walker)
            if not res.ok:
                return done(False, res.message)
            sign, toward = 1.0, None
            ask = f"{name} {rel} the {landmark}" if landmark else ""  # Gemma is asked for the one they meant
            if landmark:  # they said where it is: the landmark first, even if the thing is in view (it may be another)
                seen = await search(landmark)
                if robot.fallen:
                    return done(False, FELL_MESSAGE)
                if not seen:
                    return done(False, f"I don't see the {landmark} anywhere around us, after a full circle: ask the person"
                                       f" where the {landmark} is from here", f"I can't see the {landmark} from here.")
                b = bearing_of(seen)
                say(f"I see the {landmark}, {side_words(b)}. Going there first, then to the {name} {rel} it.")
                nav_agent.HAPTIC.reset()
                nav_agent.HAPTIC.sender.cue("go")
                res = await lead(landmark, final=False, seen_at=b)
                if res is not None:  # stopped on the way, and said why
                    return res
                if rel in AROUND_WORDS:
                    sign = await go_around()
                    if sign is None:
                        return done(False, FELL_MESSAGE)
                toward = 0.0  # of two in view now, the one in front of us, where they said
                GUIDE["phase"] = "looking"
            hit = await search(name, sign, toward, ask=ask)
            if robot.fallen:
                return done(False, FELL_MESSAGE)
            if not hit and landmark:
                return done(False, f"I went to the {landmark}{' and around it' if rel in AROUND_WORDS else ''} and don't"
                                   f" see the {name} {rel} it, after a full circle: ask the person where it is from here",
                            f"I can't see the {name} here.")
            if not hit:
                return done(False, f"I don't see the {name} anywhere around us, after a full circle. I don't wander off with"
                                   " you holding on: ask the person where it is (then call guide again with near), or to"
                                   " let go so I can search the room with find", f"I can't see the {name} from here.")
            b = bearing_of(hit)
            say(f"I see the {name}, {side_words(b)}. Let's go.")
            nav_agent.HAPTIC.reset()
            nav_agent.HAPTIC.sender.cue("go")  # the leash: a fast flutter as we set off
            return await lead(name, seen_at=b, ask=ask)
        except asyncio.CancelledError:
            if GUIDE["phase"] == "leading":  # "stop": the leash says so too
                nav_agent.HAPTIC.sender.cue("stop")
            GUIDE.update(name="", phase="")
            blind.EXPLORING.update(name="", since=0.0)
            blind.WANTED.update(name="", since=0.0)
            raise

    first = (f" They say it is {rel} the {landmark}: I go to the {landmark} first"
             f"{', around it,' if rel in AROUND_WORDS else ''} and look for the {name} from there, even if I can't see"
             " it yet." if landmark else "")
    intro = (f"Taking the person to the {name}:{first} I look, turn to look around if I must (saying so first), then lead"
             f" at {speed():g} m/s, slowing and saying so before every turn, keeping room for them on the way and never"
             f" going under tables or chairs. I stop just short of it, say where it is from their side, and"
             " you will be told when we get there. I'm already on my way: don't ask whether they're ready. I can't tell"
             " whether they are still holding on: if they let go or say stop, call stop.")
    return with_note(f"{note} {intro}", await robot.queue(f"guide to {name}", job, 30.0, then=then))


async def guiding(robot: Robot, action: str) -> Result:
    action = str(action or "").strip().lower()
    if action in ("slower", "faster"):
        i = GUIDE["speed_i"] + (1 if action == "faster" else -1)
        if not 0 <= i < len(SPEED_LEVELS):
            return Result(False, f"already as {'fast' if action == 'faster' else 'slow'} as I lead"
                                 f" ({speed():g} m/s; levels {SPEED_LEVELS} m/s)")
        GUIDE["speed_i"] = i
        return Result(True, f"now leading at {speed():g} m/s" + ("" if guiding_now(robot) else " (next time I lead)"))
    if action == "status":
        if not guiding_now(robot):
            return Result(True, "I'm not leading anyone right now")
        if GUIDE["phase"] == "looking":
            return Result(True, f"still looking for the {GUIDE['name']}")
        d = GUIDE["dist_m"]
        where = f"about {steps_words(d + HANDLE_M)} to go" if d is not None else "I don't know how far yet"
        return Result(True, f"leading the person to the {GUIDE['name']}: {where}; walked {GUIDE['walked_m']:.1f} m")
    return Result(False, f"unknown action {action!r}; choose from ['slower', 'faster', 'status'] (to stop, call stop)")


# ============================================================ what Gemini reads
@tool(
    "guide",
    "Guide mode: lead a blind person who is holding your handle to a thing in the room: 'take me to the"
    " chair', 'lead me to the door', 'walk me to the couch'. Pupper looks for it (turning around if it must),"
    " then walks there slowly with them behind it, around things in the way, and stops just short of it."
    " Only when they are holding the handle and ask to be taken somewhere in the room. To find a thing"
    " without leading them, use find; outdoors, navigate. When they say where it is ('the chair behind the trash cans'),"
    " pass that as near: Pupper goes to that landmark first, around it, and looks for the thing there, even when it"
    " can't see the thing yet.",
    what=Param("string", "Where to take them, in a few words: 'the chair', 'the door', 'the kitchen table'."),
    near=Param("string", "Where they say it is, from a landmark: 'behind the trash cans', 'next to the door', 'past the"
               " desk'. Leave it out when they didn't say.", required=False),
)
async def guide_tool(robot: Robot, what: str, near: str = "") -> Result:
    return await guide(robot, what, near)


@tool(
    "guiding",
    "While leading a person (guide): 'slower' or 'faster' changes the walking speed; 'status' says how far"
    " is left. To stop, call stop.",
    action=Param("string", "One of: slower, faster, status."),
)
async def guiding_tool(robot: Robot, action: str) -> Result:
    return await guiding(robot, action)


@tool(
    "leash",
    "Buzz the haptic leash handle once, when someone asks you to buzz it or show how it feels: go (a fast"
    " flutter), stop (one long buzz), arrived (three slow pulses), left, right. Guide mode and navigation buzz"
    " it by themselves.",
    cue=Param("string", "go, stop, arrived, left or right"),
)
async def leash_tool(robot: Robot, cue: str) -> Result:
    cue = str(cue or "").strip().lower()
    if cue not in haptic_leash.CUES:
        return Result(False, f"no buzz called {cue!r}; choose from {', '.join(haptic_leash.CUES)}")
    sender = nav_agent.HAPTIC.sender
    if not sender.on:
        sender.history.append(cue)
        return Result(False, "the leash is turned off on the robot (PUPPER_LEASH=off): nothing buzzed")
    try:
        reply = await asyncio.to_thread(sender.leash.send, cue.upper())  # its answer, so a dead leash is said
    except haptic_leash.LeashError as e:
        return Result(False, f"the leash didn't buzz: {e}. Tell them in one short sentence")
    return Result(True, f"the leash buzzed {cue} ({reply})")
