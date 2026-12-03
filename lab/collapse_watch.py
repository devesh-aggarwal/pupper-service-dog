"""Collapse watch: if Pupper sees someone collapsed on the floor, it goes to them and raises the alarm.

On from the moment the robot server starts. Every CHECK_EVERY_S the server's watcher
(watch_for_collapse) hands Pupper's latest camera frame to robot.vision (vision/gemini_vision.py),
which asks Gemini whether a person is lying or slumped on the floor. Seen CONFIRM times in a row,
Pupper:

  1. walks up to them, carefully: one short turn or one short step (at most MAX_STEP_M, slowly) at
     a time, looking again after each, and stops about STOP_AT_M from the nearest part of anyone's
     body (feet and legs too; Gemini's estimate, hence the margin). A step forward needs both
     Gemini saying the floor ahead is clear and blind mode's obstacle sense (lab/vision.py: the
     eyes service's depth and object detector) seeing right now; that sense is checked on every
     tick of the step, which stops the moment anything is close ahead. Without it Pupper only
     turns to face them. move's limits, fall checks and stop all apply.
  2. asks, out loud: "Fall detected! Is everything alright? Do you want me to call your emergency
     contact?" The screen turns red and flashes FALL DETECTED, and the app says it itself (browser
     speech, so it is asked even if Gemini stays quiet); Gemini is told it asked and listens,
  3. waits for their answer, for as long as it takes: no timer, no siren, nobody called on its own.

The answer, through Gemini (emergency_response): "I'm fine" / "no, don't call" (okay=true) clears the
screen; "yes, call" / "I'm hurt" / "help" (okay=false) sounds the alarm for ALARM_S (the web app's
siren, so people nearby come) and then says it is calling their emergency contact (the screen says
CALLING CONTACT). It only says so: no call is placed. call_for_help ("help, I fell") does the same
alarm and line without a camera check. collapse_watch(enabled=false) turns the watch off. The screen
gets it all as events, the same way as deaf mode's sounds (deaf_mode.py).
"""

from __future__ import annotations

import asyncio
import logging
import math
import time

import vision  # blind mode's senses: the obstacle rule its own walks use
from deaf_mode import DISPLAY, EVENTS, URGENT_COLOR, clear_display
from part2_walk import check_move, walk
from part3_follow import prepare_to_move
from robot_api import FELL_MESSAGE, LLM_CMD_RATE, LOCOMOTION, LOCOMOTION_CONTROLLER, Result, Robot
from tool_registry import Param, tool

log = logging.getLogger("collapse")

CHECK_EVERY_S = 1.0  # pause between camera checks (each is one Gemini call of ~1 s): a check about every 2 s
CONFIRM = 2  # sightings in a row before Pupper acts: one odd frame isn't enough
CAMERA_HFOV_DEG = 220.0  # the undistorted view's width (robot/server.py); rough is fine: each turn looks again
TURN_IF_OFF_DEG = 12.0  # someone less than this off-centre is straight ahead: no turn
TURN_SPEED = 60.0  # deg/s, move's default
APPROACH_SPEED = 0.2  # m/s, the slowest walk move allows
STOP_AT_M = 1.0  # stop about this far from the nearest part of anyone's body (feet and legs too)
CLOSE_ENOUGH_M = 0.15  # ... give or take this
MAX_STEP_M = 0.4  # walk at most this far before looking again
APPROACH_STEPS = 10  # turns and steps in all
SETTLE_S = 0.5  # after a step, before the next frame (no motion blur)
EYES_WAIT_S = 8.0  # how long a step waits for the obstacle sense to see (it idles until woken; 3 s gave up on the Pi)
ASK_SHOW_S = 3600.0  # FALL DETECTED stays on the screen while it waits for an answer (it waits as long as it takes)
ALARM_S = 5.0  # the siren, while the screen flashes; always before the call
CALLING_SHOW_S = 60.0  # CALLING CONTACT stays on the screen this long
QUIET_AFTER_OK_S = 300.0  # after "I'm okay", don't check on anyone for this long
QUIET_AFTER_CALL_S = 120.0
NO_ANSWER_S = 12.0  # no answer this long after asking (~5 s to say it, then ~7 s): say 911, go get help (0: wait)

SAY_ASK = ("Fall detected! Is everything alright? Do you want me to call your emergency contact?")  # the app speaks it
ASK = ("[Emergency, from your camera] Someone is lying on the floor and may have fallen; you have walked up to"
       f" them and just asked them out loud: \"{SAY_ASK}\" Don't ask again; listen, and wait for their answer."
       " If they say they are fine or don't want anyone called, call emergency_response with okay true. If they"
       " want their emergency contact called, say they are hurt, or ask for help, call it with okay false.")
CALLING = ("[Emergency] They asked for help. Say out loud, in one short sentence: \"I'm calling your emergency"
           " contact now.\"")

WATCHING = True  # on by default
_stage = ""  # "" (watching), "approach", "ask" (waiting for their answer), "alarm" or "calling"
_task: asyncio.Task | None = None
_seen_in_row = 0
_quiet_until = 0.0  # robot.now() time: no checks until then


# ============================================================ what the robot does: the screen
def show_emergency(text: str, detail: str, seconds: float, *, siren: bool, for_gemini: str = "",
                   say: str = "") -> dict:
    """The whole screen red and flashing; with siren=True the app sounds its siren too, and it speaks ``say``."""
    DISPLAY.update(text=text, detail=detail, color=URGENT_COLOR, until=time.time() + seconds, kind="emergency",
                   flash=True, siren=siren)
    payload = {"text": text, "detail": detail, "color": URGENT_COLOR, "seconds": seconds, "kind": "emergency",
               "flash": True, "siren": siren}
    if say:
        payload["say"] = say
    return EVENTS.emit("emergency", f"screen: {text}" + (" (siren)" if siren else ""), payload, for_gemini)


def end_emergency(why: str, quiet_s: float, robot: Robot) -> None:
    """Back to watching (after quiet_s), with the screen cleared."""
    global _stage, _quiet_until, _seen_in_row
    _stage, _seen_in_row = "", 0
    _quiet_until = robot.now() + quiet_s
    if DISPLAY["kind"] == "emergency":
        clear_display()
    EVENTS.emit("emergency_end", f"emergency over: {why}")


def hold_off(robot: Robot, seconds: float) -> None:
    """No checks for the next ``seconds`` (navigation calls this while it walks a route outdoors)."""
    global _quiet_until
    _quiet_until = max(_quiet_until, robot.now() + seconds)


def rearm(robot: Robot) -> bool:
    """Watching again from this moment (blind mode calls this when a search ends, found or not): no quiet
    time left over (an earlier "I'm okay", a hold-off while Pupper walked round something) and collapse
    watch on. An emergency in progress is left alone. True if it is watching now."""
    global WATCHING, _quiet_until, _seen_in_row
    if _stage:
        return False
    _quiet_until, _seen_in_row = 0.0, 0
    if getattr(robot, "vision", None) is not None:
        WATCHING = True
    return WATCHING


def snap(robot: Robot, kind: str, **fields) -> None:
    """The camera frame now and a line about it, in the run's log (nav_agent.NAV_LOG: on when robot/start.sh runs it)."""
    try:
        import nav_agent  # here: nav_agent imports this module

        nav_agent.NAV_LOG.snap(robot, kind, **fields)
    except Exception as e:  # never in the way of the emergency
        log.warning("snapshot %s: %s", kind, e)


# ============================================================ what the robot does: watching
def latest_frame(robot: Robot) -> bytes | None:
    """The newest camera JPEG (left in place for the app's camera view), or None."""
    try:
        msg = robot.latest_image.get_nowait()
    except Exception:
        return None
    try:
        robot.latest_image.put_nowait(msg)
    except Exception:  # a newer frame arrived meanwhile: fine
        pass
    return bytes(msg.data)


async def look(robot: Robot) -> dict | None:
    vision = getattr(robot, "vision", None)
    jpeg = latest_frame(robot) if vision is not None else None
    undistort = getattr(robot, "gemini_view", None)  # the robot server's: the view Gemini Live gets too
    if jpeg and undistort is not None:
        jpeg = await asyncio.to_thread(undistort, jpeg) or jpeg
    return await vision.look(jpeg) if jpeg else None


async def look_once(robot: Robot) -> str:
    """One check of the camera; starts the emergency on the CONFIRM-th sighting in a row."""
    global _seen_in_row, _task
    if not WATCHING:
        return "not watching: collapse watch is off"
    if getattr(robot, "vision", None) is None:
        return "not watching: no vision checker"
    if _stage:
        return f"busy: emergency in progress ({_stage})"
    if robot.now() < _quiet_until:
        return "quiet for now"
    seen = await look(robot)
    if seen is None:
        return "no camera frame, or Gemini couldn't be asked"
    if not seen.get("down"):
        _seen_in_row = 0
        return f"nobody down ({seen.get('why', '')})"
    _seen_in_row += 1
    if _seen_in_row < CONFIRM:
        return f"someone may be down ({_seen_in_row}/{CONFIRM}): {seen.get('why', '')}"
    _seen_in_row = 0
    _task = asyncio.ensure_future(emergency(robot, seen))
    return f"someone is down: going to help ({seen.get('why', '')})"


async def watch_for_collapse(robot: Robot) -> None:
    """The robot server runs this for as long as it runs."""
    while True:
        await robot.sleep(CHECK_EVERY_S)
        try:
            what = await look_once(robot)
            if what.startswith("someone"):  # not "busy": with a check every ~2 s it filled the live view
                log.info("collapse watch: %s", what)
        except Exception:
            log.exception("collapse watch failed; still watching")


# ============================================================ what the robot does: the emergency
async def _done(robot: Robot, stops: int, queued: Result) -> Result:
    """Wait until the queue has run what was just queued; how it went."""
    if not queued.ok:
        return queued
    while robot.current is not None or not robot.commands.empty():
        await robot.sleep(0.1)
    if robot.stops != stops:
        return Result(False, "a person stopped me")
    if robot.fallen:
        return Result(False, "fell over")
    return LAST_STEP.pop("result", Result(True, "done"))


LAST_STEP: dict = {}  # the guarded step's outcome, for _done


async def _turn(robot: Robot, deg: float) -> Result:
    """Turn in place through move's walk (its limits and fall checks), and wait until done."""
    stops = robot.stops
    LAST_STEP.clear()
    return await _done(robot, stops, await walk(robot, 0.0, 0.0, math.copysign(TURN_SPEED, deg), abs(deg) / TURN_SPEED))


async def _eyes_seeing(robot: Robot) -> str | None:
    """None if the obstacle sense (the eyes service's depth) is seeing right now, else why not."""
    if not vision.eyes_alive():
        return "my obstacle sense (the eyes service) isn't running"
    vision.wake()
    if not vision.USE_DEPTH:  # depth obstacles off (robot/start.sh): the detector's named things still stop a step
        return None
    end = robot.now() + EYES_WAIT_S
    while vision.fresh_freespace() is None:
        if robot.now() >= end:
            return "my obstacle sense isn't seeing right now"
        await robot.sleep(0.2)
    return None


async def _step(robot: Robot, metres: float) -> Result:
    """Walk ``metres`` straight ahead, slowly, like move's walk but checking the obstacle rule on every
    tick: anything close ahead, or the obstacle sense going blind, stops it at once. Waits until done."""
    seconds = metres / APPROACH_SPEED
    speeds = robot.speeds()
    refused = check_move(APPROACH_SPEED, 0.0, 0.0, seconds, speeds.limits)
    if refused:
        return Result(False, refused + speeds.where)
    stops = robot.stops
    await prepare_to_move(robot)
    if robot.fallen:
        return Result(False, FELL_MESSAGE)
    state = robot.state_after_queue
    walker = robot.walking_controller(state)
    then = state if walker != LOCOMOTION_CONTROLLER else LOCOMOTION

    async def job() -> Result:
        res = await robot.switch_to(walker)
        if not res.ok:
            return res
        end = robot.now() + seconds
        while robot.now() < end - 1e-6:
            why = (FELL_MESSAGE if robot.fallen else vision.path_blocked(APPROACH_SPEED, 0.0)
                   or ("my obstacle sense went blind" if vision.USE_DEPTH and vision.fresh_freespace() is None else None))
            if why:
                robot.send_speed(0, 0, 0)
                LAST_STEP["result"] = Result(False, why)
                return LAST_STEP["result"]
            robot.send_speed(APPROACH_SPEED, 0.0, 0.0)
            await robot.sleep(1.0 / LLM_CMD_RATE)
        robot.send_speed(0, 0, 0)
        return Result(True, f"stepped {metres:.2f} m toward them")

    LAST_STEP.clear()
    return await _done(robot, stops, await robot.queue("step toward them", job, seconds, then=then))


async def approach(robot: Robot, seen: dict) -> str:
    """Walk up to the person: one turn or one short step at a time, each decided on a fresh look
    (a turn changes what is ahead). Says how it went."""
    for _ in range(APPROACH_STEPS):
        far = seen.get("nearest_m", 0.0) - STOP_AT_M  # to the nearest part of anyone's body
        if far < CLOSE_ENOUGH_M:
            return "close to them"
        angle = (0.5 - seen.get("x", 0.5)) * CAMERA_HFOV_DEG  # left of centre: turn left (positive)
        if abs(angle) >= TURN_IF_OFF_DEG:
            res = await _turn(robot, angle)
            if not res.ok:
                return f"couldn't turn to them ({res.message}); asking from here"
        elif not seen.get("path_clear"):
            return "something is in my way, maybe part of them; asking from here"
        else:
            blind = await _eyes_seeing(robot)
            if blind:
                return f"{blind}, so I won't walk up blind; asking from here"
            res = await _step(robot, min(far, MAX_STEP_M))
            if not res.ok:
                return f"stopped walking ({res.message}); asking from here"
        await robot.sleep(SETTLE_S)
        again = await look(robot)
        if not again or not again.get("down"):
            return "lost sight of them; asking from here"
        seen = again
    return "as close as I could get in a few steps"


ASK_DETAIL = "Is everything alright? Should I call your emergency contact?"
ALARM_DETAIL = "Help is needed here. Calling their emergency contact."
NO_ANSWER_SAY = "No response. Calling 911. I'm going to get help."  # the app speaks it
NO_ANSWER = (f"[Emergency] They didn't answer, so the app just said out loud: \"{NO_ANSWER_SAY}\" Don't"
             " repeat it or ask them again (911 is only said: nothing is really called). You are going to"
             " get help now.")


async def emergency(robot: Robot, seen: dict) -> None:
    """Walk up, then ask out loud and wait for their answer (emergency_response); no answer in NO_ANSWER_S:
    say it is calling 911 (only said: nothing is called) and go get help."""
    global _stage, _task
    _stage = "approach"
    EVENTS.emit("collapse", f"someone looks collapsed ({seen.get('why', '')}): going to them")
    snap(robot, "fall_seen", why=seen.get("why", ""))
    how = await approach(robot, seen)
    log.info("collapse: %s", how)
    snap(robot, "fall_ask", how=how)
    _stage = "ask"
    show_emergency("FALL DETECTED", ASK_DETAIL, ASK_SHOW_S, siren=False, for_gemini=ASK, say=SAY_ASK)
    if NO_ANSWER_S <= 0:
        return
    await robot.sleep(NO_ANSWER_S)  # an answer meanwhile (emergency_response, go_get_help...) cancels this task
    snap(robot, "fall_no_answer")
    show_emergency("CALLING 911", "No response. Pupper is getting help.", 10.0, siren=False, say=NO_ANSWER_SAY,
                   for_gemini=NO_ANSWER)
    await robot.sleep(3.0)  # the screen and the words, before it turns away
    _task = None  # go_get_help cancels _task: not this one, which is running it
    await go_get_help(robot)


async def alarm_then_call(robot: Robot, text: str = "HELP NEEDED") -> None:
    """The siren for ALARM_S (so people nearby come), then CALLING CONTACT: the alarm always comes first."""
    global _stage
    _stage = "alarm"
    show_emergency(text, ALARM_DETAIL, ALARM_S, siren=True)
    await robot.sleep(ALARM_S)
    await say_calling(robot)


async def say_calling(robot: Robot) -> None:
    """Say it is calling their emergency contact (on the screen, and Gemini says it). No call is placed."""
    global _stage
    _stage = "calling"
    show_emergency("CALLING CONTACT", "your emergency contact", CALLING_SHOW_S, siren=False, for_gemini=CALLING)
    await robot.sleep(CALLING_SHOW_S)
    end_emergency("emergency contact shown for its time", QUIET_AFTER_CALL_S, robot)


async def _cancel(robot: Robot) -> None:
    """Stop the emergency where it is (and Pupper, if it was walking up)."""
    global _task
    walking = _stage in ("approach", "lead")  # walking up to them, or leading a helper back to them
    if _task is not None and not _task.done():
        _task.cancel()
        try:
            await _task
        except asyncio.CancelledError:
            pass
    _task = None
    if walking:
        await robot.immediate_stop()


async def emergency_response(robot: Robot, okay: bool) -> Result:
    global _task
    if not _stage:
        return Result(False, "no emergency is going on: I haven't seen anyone collapsed")
    if okay:
        await _cancel(robot)
        end_emergency("they said they are okay", QUIET_AFTER_OK_S, robot)
        return Result(True, "alarm off and screen cleared; nobody is called. I won't check on anyone for"
                            f" {QUIET_AFTER_OK_S / 60:.0f} minutes")
    if _stage == "calling":
        return Result(True, "already calling their emergency contact (it is on the screen)")
    if _stage != "alarm":  # still walking up, or waiting for the answer: the alarm starts now
        await _cancel(robot)
        _task = asyncio.ensure_future(alarm_then_call(robot))
        await asyncio.sleep(0)  # let it start the siren
    return Result(True, f"the alarm is sounding (about {ALARM_S:.0f} s) so people nearby come, then the screen says"
                        " CALLING CONTACT; tell them you are calling their emergency contact (only said: nothing is"
                        " really called)")


# ============================================================ what the robot does: asked for help
GO_HELP_S = 120.0  # go get help: how long to search for someone standing
HELP_SAY = ("[go get help, from your body] You reached someone standing up. Say out loud to them, in one short"
            " sentence: \"Someone has fallen and needs help, please come with me.\" Don't mention beeping. When they"
            " ask you to take them there ('lead me to them', 'show me', 'where are they'), call lead_to_fallen.")
LEAD_TURNS = 4  # leading back: turn about (they are behind me), then up to 3 more 60-degree turns, looking each time
LEAD_SAY = ("[go get help, from your body] You led the helper back: the person who fell is right in front of you."
            " Say out loud, in one short sentence: \"Here they are.\"")


async def call_for_help(robot: Robot, reason: str = "") -> Result:
    """The person asks for help themselves ("help, I fell"): the alarm, then CALLING CONTACT. No camera check."""
    global _task
    if _stage in ("alarm", "calling"):
        return Result(True, "the alarm is already on (CALLING CONTACT comes next, or is on the screen); tell them help"
                            " is coming")
    await _cancel(robot)  # walking up to them or asking: straight to the alarm
    log.info("call for help: %s", reason)
    snap(robot, "help_call", reason=reason)
    _task = asyncio.ensure_future(alarm_then_call(robot, "HELP NEEDED"))
    await asyncio.sleep(0)  # let it start the siren
    return Result(True, f"the alarm is sounding (about {ALARM_S:.0f} s), then the screen says CALLING CONTACT (only"
                        " said: nothing is really called). Tell them in one sentence that you are calling their"
                        " emergency contact. If they then say they are okay, call emergency_response with okay true")


async def go_get_help(robot: Robot, max_seconds: float = GO_HELP_S) -> Result:
    """'Go get help': turn away from the person on the floor, find someone standing, walk up and sound the alarm."""
    global _task
    if robot.fallen:
        return Result(False, FELL_MESSAGE)
    try:
        max_s = max(20.0, min(180.0, float(max_seconds)))
    except (TypeError, ValueError):
        max_s = GO_HELP_S
    await _cancel(robot)  # an alarm going on stops: Pupper goes for help instead
    end_emergency("going to get help", max_s + 60.0, robot)  # and the watch doesn't walk back to them meanwhile
    show_emergency("SOMEONE NEEDS HELP", "Pupper is getting help", max_s, siren=False)
    _task = asyncio.ensure_future(_fetch_help(robot, max_s))
    await asyncio.sleep(0)
    return Result(True, "turning my back on the person who asked, then looking for someone standing up (never the"
                        f" person on the floor) for up to {max_s:.0f} s; when I reach them I sound my alarm and you are"
                        " told. Tell the person in one sentence that you are going to get help")


async def _fetch_help(robot: Robot, max_s: float) -> None:
    from blind_mode import BEACON, find, stop_beacon  # here: blind_mode is loaded by the time this runs

    stops = robot.stops
    turned = await _turn(robot, 180.0)
    if not turned.ok:
        EVENTS.emit("help", f"go get help: couldn't turn ({turned.message})", for_gemini=(
            f"[go get help, from your body] I couldn't turn around: {turned.message}. Tell the person in one sentence."))
        return
    queued = await find(robot, vision.STANDING_PERSON, max_s)  # standing only: vision.standing_ok
    if not queued.ok:
        EVENTS.emit("help", f"go get help: can't search ({queued.message})", for_gemini=(
            f"[go get help, from your body] I can't search: {queued.message}. Tell the person in one sentence."))
        return
    while robot.current is not None or not robot.commands.empty():  # the search, then the walk-up
        await robot.sleep(0.2)
    if robot.stops != stops or BEACON["name"] != vision.STANDING_PERSON:
        return  # stopped, or never got there (the search already said why)
    stop_beacon()
    snap(robot, "help_found")
    show_emergency("SOMEONE NEEDS HELP", "Someone fell. Please come with me.", 30.0, siren=True, for_gemini=HELP_SAY)


async def lead_to_fallen(robot: Robot) -> Result:
    """After go_get_help: walk back to the person on the floor so the helper can follow (collapse watch's approach)."""
    global _task, _stage
    if robot.fallen:
        return Result(False, FELL_MESSAGE)
    if getattr(robot, "vision", None) is None:
        return Result(False, "I can't find them: my camera checks need the Gemini key on the robot")
    if _stage == "lead":
        return Result(True, "already leading the way to them; you will be told when I get there")
    if _stage:
        return Result(False, f"I can't lead anyone now: an emergency is going on ({_stage})")
    await _cancel(robot)  # the finished go-get-help task
    _stage = "lead"  # the watch doesn't start a second emergency meanwhile; "stop" or "I'm okay" ends it
    _task = asyncio.ensure_future(_lead_back(robot))
    await asyncio.sleep(0)
    return Result(True, "leading the way back: I look for the person on the floor (turning around first if I can't"
                        " see them), then walk up to them carefully and stop about a meter away; you are told when I"
                        " get there. Tell the helper in one short sentence to follow you")


def _lead_failed(robot: Robot, why: str) -> None:
    end_emergency(f"couldn't lead back: {why}", QUIET_AFTER_CALL_S, robot)
    EVENTS.emit("help", f"lead back: {why}", for_gemini=(
        f"[go get help, from your body] {why}, so I couldn't lead them back. Tell the helper in one short sentence"
        " that the person who fell is back the way you came."))


async def _lead_back(robot: Robot) -> None:
    global _stage
    stops = robot.stops
    try:
        seen = await look(robot)
        turns = 0
        while not (seen and seen.get("down")) and turns < LEAD_TURNS:  # they are behind me: I walked away to get help
            res = await _turn(robot, 180.0 if turns == 0 else 60.0)
            if not res.ok:
                return _lead_failed(robot, f"I couldn't turn ({res.message})")
            await robot.sleep(SETTLE_S)
            seen = await look(robot)
            turns += 1
        if not (seen and seen.get("down")):
            return _lead_failed(robot, "I couldn't see the person who fell")
        how = await approach(robot, seen)  # the same careful walk-up as when they fell
        log.info("lead back: %s", how)
        snap(robot, "lead_back", how=how)
        # Anywhere it still sees them, facing them, counts: the helper can see the person from there.
        if robot.stops != stops or how.startswith(("lost sight", "couldn't turn")):
            return _lead_failed(robot, how.split(";")[0])
        end_emergency("led the helper to them", QUIET_AFTER_OK_S, robot)  # the helper is with them now
        show_emergency("HERE THEY ARE", "the person who fell", 10.0, siren=False, for_gemini=LEAD_SAY)
    finally:
        if _stage == "lead":
            _stage = ""


# ============================================================ what Gemini reads
@tool(
    "emergency_response",
    "Only after your body asked someone who fell \"Is everything alright? Do you want me to call your emergency"
    " contact?\" (you are told when): okay=true when they say they are fine or don't want anyone called"
    " (clears the screen, nobody is called); okay=false when they want their emergency contact called, say"
    " they are hurt, or ask for help (the alarm sounds, then you say you are calling their emergency contact).",
    okay=Param("boolean", "true: they are fine, don't call. false: call their emergency contact."),
)
async def emergency_response_tool(robot: Robot, okay: bool) -> Result:
    return await emergency_response(robot, okay)


@tool(
    "collapse_watch",
    "Collapse watch, on from the start: if your camera sees someone collapsed on the floor, you walk"
    " up to them, say a fall was detected and ask whether they want their emergency contact called, and"
    " wait for their answer (nothing is ever called on its own)."
    " Turn it off only when someone asks you to stop watching for falls; on again when they ask.",
    enabled=Param("boolean", "true to watch for people who collapse, false to stop."),
)
async def collapse_watch_tool(robot: Robot, enabled: bool) -> Result:
    global WATCHING, _quiet_until
    if not enabled:
        WATCHING = False
        if _stage:
            await _cancel(robot)
            end_emergency("collapse watch turned off", 0.0, robot)
        return Result(True, "collapse watch off: I no longer watch for people who collapse")
    if getattr(robot, "vision", None) is None:
        return Result(False, "collapse watch can't start: there is no Gemini key on the robot for my camera"
                             " checks (~/.config/gemini-pupper/api_key)")
    WATCHING, _quiet_until = True, 0.0
    return Result(True, "collapse watch on: if I see someone collapsed on the floor, I go to them and raise the alarm")


@tool(
    "call_for_help",
    "When the person says they need help themselves: they fell, are hurt, can't get up, or ask you to call"
    " for help or their emergency contact. Sounds your alarm and flashes the screen, then says you are"
    " calling their emergency contact (nothing is really called). No camera check needed. Not for 'go get"
    " help' (that is go_get_help).",
    reason=Param("string", "What they said, in a few words: 'fell and can't get up'.", required=False),
)
async def call_for_help_tool(robot: Robot, reason: str = "") -> Result:
    return await call_for_help(robot, reason)


@tool(
    "go_get_help",
    "When someone who fell or is hurt asks you to go get help, get someone, or bring a person: you turn your"
    " back on them, look for someone standing up (never the person on the floor), walk up to them and sound"
    " your alarm so they come. You are told when you get there. Only when asked.",
    max_seconds=Param("number", f"How long to search, 20 to 180 s (default {GO_HELP_S:g}).", required=False),
)
async def go_get_help_tool(robot: Robot, max_seconds: float = GO_HELP_S) -> Result:
    return await go_get_help(robot, max_seconds)


@tool(
    "lead_to_fallen",
    "After go_get_help, when the person you fetched asks you to take them to the one who fell ('lead me"
    " to them', 'show me', 'where are they', 'take me there'): you turn around, find the person on the"
    " floor and walk back to them carefully, so the helper can follow. You are told when you get there."
    " Only when asked.",
)
async def lead_to_fallen_tool(robot: Robot) -> Result:
    return await lead_to_fallen(robot)
