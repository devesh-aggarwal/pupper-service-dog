"""Reminders, for someone who might miss them: "remind me to take my pills in 2 minutes".

When one is due, Pupper tells them every way it can at once: the whole screen turns red with the
reminder (for someone who can't hear), it beeps from its own speaker (for someone who can't see the
screen), and Gemini says it out loud. Nothing moves. Reminders live in memory: a restart forgets them.
"""
from __future__ import annotations

import asyncio
import logging

import deaf_mode as deaf
from blind_mode import announce, start_beacon
from robot_api import Result, Robot
from tool_registry import Param, tool

log = logging.getLogger("reminders")

MIN_S, MAX_S = 10.0, 4 * 3600.0  # a reminder is due between 10 s and 4 h from now
BEEP_S = 10.0  # how long Pupper beeps when one is due
SHOW_S = 60.0  # how long the red card stays on the screen
PENDING: list[dict] = []  # {"what", "due", "task"}


# ============================================================ what the robot does
async def remind(robot: Robot, what: str, minutes: float) -> Result:
    what = " ".join(str(what or "").split()).strip(".!? ")
    if not what:
        return Result(False, "remind them of what? e.g. remind(what='take your pills', minutes=2)")
    try:
        seconds = float(minutes) * 60.0
    except (TypeError, ValueError):
        return Result(False, f"minutes must be a number of minutes, {MIN_S / 60:g} to {MAX_S / 60:g}")
    if not MIN_S <= seconds <= MAX_S:
        return Result(False, f"minutes must be between {MIN_S / 60:g} and {MAX_S / 60:g} (asked {minutes})")
    entry: dict = {"what": what, "due": robot.now() + seconds}

    async def wait_then_tell() -> None:
        await robot.sleep(seconds)
        if entry in PENDING:
            PENDING.remove(entry)
        log.info("reminder due: %s", what)
        announce("reminder", f"reminder: {what}", (
            f"[reminder, from your body] The person asked you to remind them now: {what}. Tell them out loud,"
            " in one short sentence that starts with \"Reminder:\"."), what.upper(), "reminder", deaf.URGENT_COLOR, SHOW_S)
        start_beacon(robot, "", BEEP_S)

    entry["task"] = asyncio.ensure_future(wait_then_tell())
    PENDING.append(entry)
    when = f"{seconds:.0f} seconds" if seconds < 120 else f"{seconds / 60:.0f} minutes"
    log.info("reminder set: %s in %s", what, when)
    return Result(True, f"reminder set: '{what}' in {when}. Then my screen turns red with it, I beep, and you are told"
                        " to say it. Tell them in one short sentence.")


# ============================================================ what Gemini reads
@tool(
    "remind",
    "Set a reminder when a person asks: 'remind me to take my pills in 2 minutes', 'in 30 seconds remind me"
    " to drink water'. When it is due, your screen turns red with it, you beep, and you are told to say it"
    " out loud, so it reaches people who can't hear and people who can't see.",
    what=Param("string", "What to remind them of, in a few words: 'take your pills'."),
    minutes=Param("number", f"In how many minutes: 0.5 for 30 seconds, 2 for two minutes (at most {MAX_S / 60:g})."),
)
async def remind_tool(robot: Robot, what: str, minutes: float) -> Result:
    return await remind(robot, what, minutes)
