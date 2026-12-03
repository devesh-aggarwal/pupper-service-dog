"""Room memory: Pupper remembers what it has seen in the room and where, so a person can ask later.

Three tools:

  look_around()        turn a full circle in LOOK_STEP_DEG steps, and at each stop remember what the detector names
                       (cup, bottle, backpack, phone, book, laptop ... with its distance from where its base meets
                       the floor) and what Gemma names in the picture (keys, a wallet, glasses: anything, with what
                       it is on or next to), through the eyes service's /inventory.
  where_is(what)       no motion: "where are my keys?" -> "I saw your keys on the kitchen table, about 2 m behind me
                       on the left, 3 minutes ago". what="everything": all it remembers.
  take_me_to(what)     turn toward where it saw it (and walk most of the way if it is far), then hand over to find,
                       which looks, walks up to it and beeps beside it; lead=true hands over to guide instead (the
                       person on the handle).

Everything the detector names while Pupper does anything else is remembered too (robot/server.py calls
remember_detections on every detector post), so "where is my backpack?" works even without a look around.

Where: Pupper has no map. Its position is dead reckoning from the speeds it sends (robot_api's odom, the IMU's yaw
for the turning): good to a metre or so across a room, and it drifts the more it walks. So take_me_to never claims
it has arrived from the memory alone: find (or guide) does the last metres by looking. People move, so a person is
never remembered; furniture is remembered as landmarks ("by the couch"), and found by where_is too.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
import urllib.error

import blind_mode as blind
import deaf_mode as deaf
import fisheye_geom
import vision
from part3_follow import prepare_to_move
from robot_api import FELL_MESSAGE, LLM_CMD_RATE, LOCOMOTION, LOCOMOTION_CONTROLLER, Result, Robot, with_note
from tool_registry import Param, tool

log = logging.getLogger("vision")

MIN_SCORE = 0.5  # a detection less sure than this isn't remembered
SEEN_MAX_M = 4.5  # farther than this, a box's distance is a guess: remembered at ROUGH_M along its bearing instead
ROUGH_M = 1.5  # ... and how far away a thing with no usable distance is taken to be
MERGE_M = 0.8  # a sighting this close to one remembered of the same thing is the same thing (seen again)
KEEP_PER_NAME = 3  # at most this many of one kind of thing (three cups), the newest
KEEP_ALL = 60
TURNING_DEG_S = 20.0  # turning faster than this: a box is too blurred in direction to remember
NEAR_LANDMARK_M = 1.3  # "by the couch": the nearest landmark this close to the thing
LOOK_STEP_DEG = 45.0
LOOK_STEPS = 8  # 8 x 45 = the full circle
LOOK_S = 0.8  # stand still this long at each stop (the detector settles)
GEMMA_TIMEOUT_S = 15.0
APPROACH_M = 2.0  # take_me_to walks until about this far from it, then find looks and walks up
APPROACH_MAX_M = 5.0  # never more than this on the memory alone
FIND_S = 60.0
PEOPLE = {"person"}
LANDMARKS = {"chair", "couch", "bed", "dining table", "tv", "refrigerator", "oven", "sink", "toilet", "potted plant",
             "bench", "microwave"}

THINGS: list[dict] = []  # {name, x, y, rough, seen, first, count, source, on}
LOOKED: dict = {"at": 0.0, "running": False}


# ============================================================ what the robot does: remembering
def pose(robot: Robot) -> tuple[float, float, float]:
    o = getattr(robot, "odom", None) or {}
    return o.get("x", 0.0), o.get("y", 0.0), o.get("heading", 0.0)


def box_distance(box: list) -> float | None:
    """Metres to where a box's base meets the floor (Lab 5's rule, the measured camera), or None."""
    try:
        n = fisheye_geom.box_nearness(box)
    except Exception:
        n = None
    if n is None:
        return None
    d = fisheye_geom.floor_m(n)
    return None if d >= fisheye_geom.FAR_M or d > SEEN_MAX_M else d


def remember(robot: Robot, name: str, bearing: float, dist: float | None, *, source: str, on: str = "",
             now: float | None = None) -> dict:
    """A sighting: ``name`` at ``bearing`` (+ right of straight ahead) and ``dist`` metres (None: not known) from
    where Pupper is now. The same thing seen again near where it was (MERGE_M) updates it; else it is a new one."""
    now = time.time() if now is None else now
    x, y, h = pose(robot)
    rough = dist is None
    d = ROUGH_M if rough else dist
    a = math.radians(h - bearing)
    tx, ty = x + d * math.cos(a), y + d * math.sin(a)
    same = [t for t in THINGS if t["name"] == name and math.hypot(t["x"] - tx, t["y"] - ty) <= MERGE_M]
    if not same and rough:  # a rough one along a bearing a measured one is on: the same thing
        same = [t for t in THINGS if t["name"] == name and not t["rough"]
                and abs(((math.degrees(math.atan2(t["y"] - y, t["x"] - x)) - math.degrees(a)) + 180) % 360 - 180) < 15]
    if same:
        t = min(same, key=lambda t: math.hypot(t["x"] - tx, t["y"] - ty))
        if not rough:  # a measured sighting moves it (a running mean); a rough one only says it is still there
            w = 1.0 / (t["count"] + 1) if not t["rough"] else 1.0
            t["x"], t["y"], t["rough"] = t["x"] + w * (tx - t["x"]), t["y"] + w * (ty - t["y"]), False
        t["seen"], t["count"] = now, t["count"] + 1
        t["on"] = on or t["on"]
        t["source"] = source if source == "detector" else t["source"]
        return t
    t = {"name": name, "x": tx, "y": ty, "rough": rough, "seen": now, "first": now, "count": 1, "source": source, "on": on}
    THINGS.append(t)
    mine = sorted((u for u in THINGS if u["name"] == name), key=lambda u: u["seen"])
    for old in mine[:-KEEP_PER_NAME]:
        THINGS.remove(old)
    if len(THINGS) > KEEP_ALL:
        THINGS.remove(min(THINGS, key=lambda u: u["seen"]))
    return t


def remember_detections(robot: Robot) -> int:
    """Remember what the detector names right now (not people, not while turning fast). How many it remembered."""
    o = getattr(robot, "odom", None) or {}
    if abs(o.get("wz", 0.0)) > TURNING_DEG_S:
        return 0
    n = 0
    for d in vision.fresh() or []:
        if d["label"] in PEOPLE or d.get("score", 1.0) < MIN_SCORE:
            continue
        remember(robot, d["label"], blind.bearing_deg(d["box"]), box_distance(d["box"]), source="detector")
        n += 1
    return n


async def remember_gemma(robot: Robot) -> int:
    """Ask the eyes service's Gemma what is in the picture (/inventory), and remember it. How many things."""
    url = vision.eyes_url()
    if not url:
        return 0
    try:
        reply = await asyncio.to_thread(vision.ask_eyes, url, "/inventory", {}, GEMMA_TIMEOUT_S)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
        log.warning("eyes /inventory failed: %s", e)
        return 0
    n = 0
    for it in reply.get("objects") or []:
        try:
            name = blind.thing_name(str(it["name"]))[:40]
            box = [float(v) for v in it["box"]]
        except (KeyError, TypeError, ValueError):
            continue
        if not name or name in PEOPLE or vision.matches("person", name):
            continue
        dist = box_distance(box) if it.get("bottom_known", True) else None
        remember(robot, name, blind.bearing_deg(box), dist, source="gemma", on=str(it.get("on") or "")[:60])
        n += 1
    return n


# ============================================================ what the robot does: answering
def same_thing(asked: str, name: str) -> bool:
    """Does a remembered name count as what the person asked for? The detector's synonyms, and plurals."""
    a, b = asked.rstrip("s"), name.rstrip("s")
    return vision.matches(asked, name) or a == b or (len(a) >= 3 and (a in b.split() or b in a.split()))


def matching(what: str) -> list[dict]:
    asked = blind.thing_name(what)
    return sorted((t for t in THINGS if same_thing(asked, t["name"])), key=lambda t: -t["seen"])


def where_words(robot: Robot, t: dict) -> tuple[str, float, float]:
    """("about 2 m behind me on the left", metres, bearing + right) from where Pupper is now."""
    x, y, h = pose(robot)
    d = math.hypot(t["x"] - x, t["y"] - y)
    b = (h - math.degrees(math.atan2(t["y"] - y, t["x"] - x)) + 180.0) % 360.0 - 180.0
    side = "right" if b > 0 else "left"
    a = abs(b)
    where = ("straight ahead" if a <= 20 else f"ahead on my {side}" if a <= 70 else f"to my {side}" if a <= 110
             else f"behind me on the {side}" if a <= 160 else "behind me")
    if d < 0.6:
        return "right here, beside me", d, b
    far = f"about {max(0.5, round(d * 2) / 2):g} m" + (" (roughly)" if t["rough"] else "")
    return f"{far} {where}", d, b


def landmark(t: dict) -> str:
    near = [u for u in THINGS if u["name"] in LANDMARKS and u is not t and u["name"] != t["name"]]
    best = min(near, key=lambda u: math.hypot(u["x"] - t["x"], u["y"] - t["y"]), default=None)
    if best is not None and math.hypot(best["x"] - t["x"], best["y"] - t["y"]) <= NEAR_LANDMARK_M:
        return f"by the {best['name']}"
    return ""


def ago(seconds: float) -> str:
    if seconds < 20:
        return "just now"
    if seconds < 90:
        return f"{seconds:.0f} seconds ago"
    if seconds < 5400:
        return f"{seconds / 60:.0f} minutes ago"
    return f"{seconds / 3600:.1f} hours ago"


def describe(robot: Robot, t: dict, now: float | None = None) -> str:
    now = time.time() if now is None else now
    words, _, _ = where_words(robot, t)
    on = t["on"] or landmark(t)
    return f"the {t['name']}{' ' + on if on else ''}, {words}, seen {ago(now - t['seen'])}"


def where_is(robot: Robot, what: str) -> Result:
    asked = blind.thing_name(what)
    if not asked:
        return Result(False, "what should I tell you about? e.g. where_is(what='my keys'), or what='everything'")
    if asked in ("everything", "all", "anything", "all of it", "everything you saw", "everything you've seen"):
        if not THINGS:
            return Result(True, "I don't remember anything yet: ask me to look around (look_around)")
        items = sorted(THINGS, key=lambda t: -t["seen"])[:12]
        return Result(True, f"I remember {len(THINGS)} things: " + "; ".join(describe(robot, t) for t in items)
                      + ". Positions are from my dead reckoning: about a metre off, more after a long walk")
    hits = matching(asked)
    if not hits:
        seen = sorted({t["name"] for t in THINGS})
        return Result(True, f"I haven't seen any {asked}" + (f" (I remember: {', '.join(seen)})" if seen else "")
                      + ". I can look around the room for it (look_around), or search the room (find)")
    first = describe(robot, hits[0])
    more = (f". I also saw {len(hits) - 1} more: " + "; ".join(describe(robot, t) for t in hits[1:3])) if len(hits) > 1 else ""
    return Result(True, f"I saw {first}{more}. Things get moved, so it may not be there now; I can take you"
                        " (take_me_to)")


# ============================================================ what the robot does: looking around
def announce(text: str, for_gemini: str) -> None:
    blind.announce("memory", text, f"[room memory, not the person speaking] {for_gemini} Tell the person in one or"
                   " two short sentences.")


async def look_around(robot: Robot) -> Result:
    if LOOKED["running"] and (robot.current is not None or not robot.commands.empty()):
        return Result(True, "already looking around; you will be told what I saw, so just wait")
    from part2_walk import check_move  # here, not at the top: the lab's walk, for its limits

    speeds = robot.speeds()
    refused = check_move(0.0, 0.0, speeds.turn, LOOK_STEP_DEG / speeds.turn, speeds.limits)
    if refused:
        return Result(False, f"can't turn to look: {refused}{speeds.where}")
    note = await prepare_to_move(robot)
    if robot.fallen:
        return Result(False, FELL_MESSAGE)
    if not vision.eyes_alive():
        return Result(False, "I can't look around without my eyes: the eyes service (vision/eyes.py) isn't running")
    vision.wake()
    state = robot.state_after_queue
    walker = robot.walking_controller(state)
    then = state if walker != LOCOMOTION_CONTROLLER else LOCOMOTION
    LOOKED["running"] = True

    async def job() -> Result:
        try:
            if robot.fallen:
                return Result(False, FELL_MESSAGE)
            res = await robot.switch_to(walker)
            if not res.ok:
                return res
            before = {id(t) for t in THINGS}
            started = time.time()
            for step in range(LOOK_STEPS):
                end = robot.now() + LOOK_S
                while robot.now() < end - 1e-6:
                    if robot.fallen:
                        return Result(False, FELL_MESSAGE)
                    robot.send_speed(0.0, 0.0, 0.0)
                    await robot.sleep(1.0 / LLM_CMD_RATE)
                remember_detections(robot)
                robot.send_speed(0.0, 0.0, 0.0)  # (standing while Gemma looks: no speed for 0.5 s is a stand)
                await remember_gemma(robot)
                if step == LOOK_STEPS - 1:
                    break
                end = robot.now() + LOOK_STEP_DEG / speeds.turn
                while robot.now() < end - 1e-6:
                    if robot.fallen:
                        return Result(False, FELL_MESSAGE)
                    robot.send_speed(0.0, 0.0, speeds.turn)  # left, like turn()
                    await robot.sleep(1.0 / LLM_CMD_RATE)
            robot.send_speed(0, 0, 0)
            LOOKED["at"] = time.time()
            seen = [t for t in THINGS if t["seen"] >= started]
            new = [t for t in seen if id(t) not in before]
            if not seen:
                text = "I looked all the way around and didn't see anything I could name"
            else:
                order = sorted(seen, key=lambda t: (t["name"] in LANDMARKS, where_words(robot, t)[1]))
                text = (f"I looked all the way around and saw {len(seen)} things ({len(new)} new): "
                        + "; ".join(describe(robot, t) for t in order[:8]))
            announce(text, f"Looking around ended: {text}.")
            return Result(True, text)
        finally:
            LOOKED["running"] = False

    intro = (f"Looking around: I turn a full circle in {LOOK_STEP_DEG:.0f}-degree steps and remember what I see at each"
             " stop (my detector, and Gemma for things it has no name for). You will be told what I saw.")
    queued = await robot.queue("look around", job, LOOK_STEPS * (LOOK_S + LOOK_STEP_DEG / speeds.turn + 2.0), then=then)
    if not queued.ok:
        LOOKED["running"] = False
    return with_note(f"{note} {intro}", queued)


# ============================================================ what the robot does: taking the person there
async def take_me_to(robot: Robot, what: str, lead: bool = False) -> Result:
    asked = blind.thing_name(what)
    if not asked:
        return Result(False, "what should I take you to? e.g. take_me_to(what='my backpack')")
    hits = matching(asked)
    if not hits:
        return Result(False, f"I don't remember seeing any {asked}. Ask me to look around (look_around), or to search"
                             " for it (find)")
    x, y, _ = pose(robot)
    t = min(hits[:KEEP_PER_NAME], key=lambda u: math.hypot(u["x"] - x, u["y"] - y))
    words, dist, bearing = where_words(robot, t)
    from part2_walk import check_move

    speeds = robot.speeds()
    walk_m = 0.0 if lead or t["rough"] else max(0.0, min(APPROACH_MAX_M, dist - APPROACH_M))
    refused = check_move(speeds.walk if walk_m else 0.0, 0.0, speeds.turn, max(1.0, walk_m / speeds.walk), speeds.limits)
    if refused:
        return Result(False, f"can't go there: {refused}{speeds.where}")
    note = await prepare_to_move(robot)
    if robot.fallen:
        return Result(False, FELL_MESSAGE)
    state = robot.state_after_queue
    walker = robot.walking_controller(state)
    then = state if walker != LOCOMOTION_CONTROLLER else LOCOMOTION

    async def job() -> Result:
        if robot.fallen:
            return Result(False, FELL_MESSAGE)
        res = await robot.switch_to(walker)
        if not res.ok:
            return res
        end = robot.now() + abs(bearing) / speeds.turn  # turn to face where it was (in place: always allowed)
        while robot.now() < end - 1e-6:
            if robot.fallen:
                return Result(False, FELL_MESSAGE)
            robot.send_speed(0.0, 0.0, math.copysign(speeds.turn, -bearing))
            await robot.sleep(1.0 / LLM_CMD_RATE)
        walked = 0.0
        while walked < walk_m:  # most of the way, the obstacle rule on every tick; find does the rest by looking
            if robot.fallen:
                return Result(False, FELL_MESSAGE)
            if vision.path_blocked(speeds.walk, 0.0) or vision.visible(t["name"]) and walked > 0.5:
                break
            robot.send_speed(speeds.walk, 0.0, 0.0)
            await robot.sleep(1.0 / LLM_CMD_RATE)
            walked += speeds.walk / LLM_CMD_RATE
        robot.send_speed(0, 0, 0)
        return Result(True, f"faced the {t['name']}{f' and walked {walked:.1f} m toward it' if walked else ''}")

    queued = await robot.queue(f"toward {t['name']}", job, abs(bearing) / speeds.turn + walk_m / speeds.walk + 5.0, then=then)
    if not queued.ok:
        return queued
    if lead:
        import guide_mode

        then_res = await guide_mode.guide(robot, t["name"])
    else:
        then_res = await blind.find(robot, t["name"], FIND_S)
    return with_note(f"{note} I saw {describe(robot, t)}. I'm turning toward it"
                     f"{' and walking most of the way' if walk_m else ''}, then"
                     f" {'leading you there' if lead else 'looking for it to walk up to it and beep'}.", then_res)


# ============================================================ what Gemini reads
@tool(
    "look_around",
    "Room memory: turn a full circle and remember what is in the room and where (the detector's everyday things, and"
    " Gemma for anything else: keys, a wallet, glasses), so you can answer 'where is my ...?' later. 'Look around',"
    " 'remember the room', 'what's in here?'. You are told what was seen when it ends. Only when a person asks.",
)
async def look_around_tool(robot: Robot) -> Result:
    return await look_around(robot)


@tool(
    "where_is",
    "Room memory, no motion: where Pupper saw a thing, from where it stands now ('about 2 m behind me on the left, by"
    " the couch, 3 minutes ago'). 'Where are my keys?', 'where did I leave my bag?', 'what have you seen?'"
    " (what='everything'). Things get moved: say when it saw it. If it hasn't seen it, offer look_around or find.",
    what=Param("string", "The thing, in a few words ('my keys', 'the backpack'), or 'everything'."),
)
async def where_is_tool(robot: Robot, what: str) -> Result:
    return where_is(robot, what)


@tool(
    "take_me_to",
    "Room memory: go back to a thing Pupper saw earlier ('take me to my backpack'): turn toward where it was, walk"
    " most of the way, then look for it, walk up to it and beep beside it (like find). lead=true when the person is"
    " holding the handle and wants to be led there (guide mode). Only for things where_is knows; otherwise use find.",
    what=Param("string", "The thing: 'my backpack', 'the keys'."),
    lead=Param("boolean", "true: lead the person on the handle (guide); false (default): go and beep there.", required=False),
)
async def take_me_to_tool(robot: Robot, what: str, lead: bool = False) -> Result:
    return await take_me_to(robot, what, bool(lead))
