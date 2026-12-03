"""Attention: Pupper acts only when someone addresses it by name.

Gemini Live hears everyone near Pupper and acted on bystanders' talk (on the robot: "Okay, why is
Pupper dead?" stopped a route; overheard chatter queued walks). So a tool call runs only when the person
said "Pupper" (or how the transcript hears it: Popper, Puffer, Bopper, Copper, Papa, ...) in the last
FOLLOW_UP_S, which also lets "Pupper, take me to the library" ... "yes, go" work. The robot server calls
heard() with every input transcript (POST /heard) and allowed() before every tool call (POST /tools/<name>).

Always allowed, whoever speaks: stop, call_for_help and emergency_response (safety), robot_status, and
answering a question Pupper itself asked (navigation while its route waits on the person) -- but only with a
person's words: the microphone hears Pupper's own speaker too, and in the field Gemini heard Pupper say "It is
safe to proceed" and tried to approve its own road crossing with it. The web app marks a transcript heard while
Pupper was talking (heard(..., own=True)); it never counts as anyone's answer or as addressing Pupper.
PUPPER_WAKE_WORD=off turns the rule off. The web app keeps Gemini quiet the same way (web/services/geminiLive.ts).
"""

from __future__ import annotations

import os
import re
import time

FOLLOW_UP_S = 30.0  # after "Pupper, ...", follow-ups without the name still count this long
ANSWER_S = 10.0  # an answer to Pupper's own question needs a person's words this recent
WAIT_FOR_WORDS_S = 1.5  # a tool call can arrive just before its transcript: wait this long for it
ALWAYS = {"stop", "call_for_help", "emergency_response", "robot_status"}
# How the transcript writes "Pupper" (from the robot's logs): Pupper, Popper, Puffer, Bopper, Copper, Papa, Pupa, Puppy,
# and from the 2026-12-01 field test: Hopper, Pepper, Ppper, and "Upper" at the start of a sentence.
WAKE = re.compile(r"(?:\b(?:hey[\s,]+)?(?:(?!paper\b)[pbc][aou]p{1,2}(?:er|a|y)|puffer|pup|hopper|pepper|ppper)\b"
                  r"|^\W*(?:hey[\s,]+)?upper\b)", re.I)

STATE: dict = {"addressed_at": -1e9, "last_words": "", "heard_at": -1e9, "own_at": -1e9, "own_words": ""}


def enabled() -> bool:
    return os.environ.get("PUPPER_WAKE_WORD", "on") != "off"


def addresses_pupper(words: str) -> bool:
    return bool(WAKE.search(words or ""))


def heard(words: str, now: float | None = None, own: bool = False) -> bool:
    """A transcript of what was said near Pupper. True if it addresses Pupper. own: heard while Pupper itself was
    talking (its own voice, through the microphone): kept apart, it never addresses Pupper or answers it."""
    now = time.monotonic() if now is None else now
    if own:
        STATE.update(own_at=now, own_words=str(words)[:300])
        return False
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
    now = time.monotonic() if now is None else now
    if name == "navigation" and (args or {}).get("action") == "stop":
        return True
    if name in ("navigation", "door") and waiting_on_person and now - STATE["heard_at"] <= ANSWER_S:
        return True  # someone answered Pupper's question (a road on a route; "it's open" at a door it asked about)
    if name == "teach_route" and str((args or {}).get("action", "")).strip().lower() == "end":
        # Ending a route saves it: only on "Pupper, we're here", not on a follow-up. On 2026-12-03 a misheard
        # phrase 24 s after "Hey Pupper" ended one halfway, and saved it.
        return now - STATE["addressed_at"] <= ANSWER_S
    return addressed(now)


REFUSED = ("ignored: nobody addressed you by name ('Pupper'), so this was not said to you. Don't act and"
           " don't answer; stay quiet until someone says 'Pupper'.")
