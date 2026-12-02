"""Attention: Pupper acts only when someone addresses it by name.

Gemini Live hears everyone near Pupper and acted on bystanders' talk (on the robot: "Okay, why is
Pupper dead?" stopped a route; overheard chatter queued walks). So a tool call runs only when the person
said "Pupper" (or how the transcript hears it: Popper, Puffer, Bopper, Copper, Papa, ...) in the last
FOLLOW_UP_S, which also lets "Pupper, take me to the library" ... "yes, go" work. The robot server calls
heard() with every input transcript (POST /heard) and allowed() before every tool call (POST /tools/<name>).

Always allowed, whoever speaks: stop, call_for_help and emergency_response (safety), robot_status, and
answering a question Pupper itself asked (navigation while its route waits on the person).
PUPPER_WAKE_WORD=off turns the rule off. The web app keeps Gemini quiet the same way (web/services/geminiLive.ts).
"""

from __future__ import annotations

import os
import re
import time

FOLLOW_UP_S = 30.0  # after "Pupper, ...", follow-ups without the name still count this long
WAIT_FOR_WORDS_S = 1.5  # a tool call can arrive just before its transcript: wait this long for it
ALWAYS = {"stop", "call_for_help", "emergency_response", "robot_status"}
# How the transcript writes "Pupper" (from the robot's logs): Pupper, Popper, Puffer, Bopper, Copper, Papa, Pupa, Puppy.
WAKE = re.compile(r"\b(?:hey[\s,]+)?(?:(?!paper\b)[pbc][aou]p{1,2}(?:er|a|y)|puffer|pup)\b", re.I)

STATE: dict = {"addressed_at": -1e9, "last_words": "", "heard_at": -1e9}


def enabled() -> bool:
    return os.environ.get("PUPPER_WAKE_WORD", "on") != "off"


def addresses_pupper(words: str) -> bool:
    return bool(WAKE.search(words or ""))


def heard(words: str, now: float | None = None) -> bool:
    """A transcript of what was said near Pupper. True if it addresses Pupper."""
    now = time.monotonic() if now is None else now
    STATE.update(last_words=str(words)[:300], heard_at=now)
    if addresses_pupper(words):
        STATE["addressed_at"] = now
        return True
    return False


def addressed(now: float | None = None) -> bool:
    now = time.monotonic() if now is None else now
    return now - STATE["addressed_at"] <= FOLLOW_UP_S


def allowed(name: str, args: dict | None = None, now: float | None = None, waiting_on_person: bool = False) -> bool:
    """May this tool call run? waiting_on_person: Pupper itself asked the person something (their answer counts)."""
    if not enabled() or name in ALWAYS:
        return True
    if name == "navigation" and ((args or {}).get("action") == "stop" or waiting_on_person):
        return True
    return addressed(now)


REFUSED = ("ignored: nobody addressed you by name ('Pupper'), so this was not said to you. Don't act and"
           " don't answer; stay quiet until someone says 'Pupper'.")
