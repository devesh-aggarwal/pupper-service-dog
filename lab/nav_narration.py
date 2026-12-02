"""Turn-by-turn narration: what Pupper says out loud while it walks a person to a place.

For a blind person walking beside it: what is coming ("In about 40 steps, turn left onto Serra Street"),
what it is doing ("Something's in the way. Going around it on the left."), what it passes ("A bench on
your right."), and how far is left ("Arriving in about 40 steps"). Distances are in the person's steps
(STEP_M each), rounded, because that is how someone who can't see judges distance.

Pupper says these with the browser's own speech, not Gemini Live: they are instant, word for word, and
work even when Gemini isn't connected. Each is an event of kind "nav_say" with the words in its
``data`` (no ``display``, so it never paints over a sound alert or an emergency; no ``for_gemini``, so
Gemini doesn't say it again). The web app speaks it once Gemini Live has stopped talking, and captions
it. Nothing here moves the robot.

Verbosity, set by voice ("talk less", "more detail"): quiet (turns, roads, arrival), normal (+ detours,
reroutes, things passed close by), detailed (+ "still on Lomita Mall, about 100 steps to the next turn"
every REASSURE_M or REASSURE_S on a long step).
"""

from __future__ import annotations

import re

import deaf_mode as deaf
import fisheye_geom
import vision

STEP_M = 0.75  # one of the person's steps
FAR_M = 30.0  # "in about 40 steps, turn left"
NEAR_M = 11.0  # "in about 15 steps, turn left"
ARRIVE_CUE_M = 30.0  # "arriving in about 40 steps"
GAP_S = 4.0  # at least this between two cues of the "info" kind
OBJECT_GAP_S = 10.0  # at most one "a bench on your right" this often
OBJECT_COOLDOWN_S = 20.0  # the same thing on the same side: not again within this
GONE_S = 5.0  # ... and only after it has been out of view this long
REASSURE_M, REASSURE_S = 50.0, 60.0  # detailed: "still on ..." this often on a long step
LEVELS = ["quiet", "normal", "detailed"]
DEFAULT_LEVEL = "detailed"
OBJECTS = {"bench", "bicycle", "car", "motorcycle", "bus", "truck", "dog", "person", "chair", "potted plant"}
WORDS = {"potted plant": "a planter", "person": "someone", "bicycle": "a bike", "motorcycle": "a motorbike"}

MANEUVERS = {
    "TURN_LEFT": "turn left", "TURN_RIGHT": "turn right",
    "TURN_SLIGHT_LEFT": "bear left", "TURN_SLIGHT_RIGHT": "bear right",
    "TURN_SHARP_LEFT": "turn sharply left", "TURN_SHARP_RIGHT": "turn sharply right",
    "UTURN_LEFT": "turn around", "UTURN_RIGHT": "turn around",
    "STRAIGHT": "continue straight", "NAME_CHANGE": "continue straight",
    "FORK_LEFT": "keep left", "FORK_RIGHT": "keep right", "MERGE": "continue",
    "ROUNDABOUT_LEFT": "go around the roundabout", "ROUNDABOUT_RIGHT": "go around the roundabout",
}
ABBREVIATIONS = {"St": "Street", "Ave": "Avenue", "Rd": "Road", "Dr": "Drive", "Blvd": "Boulevard", "Ln": "Lane",
                 "Ct": "Court", "Pl": "Place", "Pkwy": "Parkway", "Hwy": "Highway", "Expy": "Expressway",
                 "N": "North", "S": "South", "E": "East", "W": "West"}


def speakable(text: str) -> str:
    """Google's words as a voice should say them: 'Serra St' -> 'Serra Street', one line."""
    text = " ".join(str(text).replace("/", ".").split())
    return re.sub(r"\b(" + "|".join(ABBREVIATIONS) + r")\b\.?", lambda m: ABBREVIATIONS[m.group(1)], text)


def steps_phrase(m: float) -> str:
    """Metres as the person's steps: 'now', 'in a few steps', 'in about 40 steps'."""
    n = m / STEP_M
    if n < 4:
        return "now"
    if n < 10:
        return "in a few steps"
    return f"in about {int(round(n / 5.0) * 5)} steps"


def street_of(step: dict) -> str:
    """The street or path a step is on ('onto Serra St' -> 'Serra Street'), or ''."""
    m = re.search(r"\b(?:onto|on|along|toward|towards)\s+([^./]+)", step.get("instruction", ""))
    if not m:
        return ""
    name = re.split(r"\s+(?:toward|towards|onto|for|until|and|then|past)\s+", m.group(1))[0]  # "X toward Y" -> X
    return speakable(name).strip()


def maneuver_words(step: dict) -> str:
    """What to do at the start of a step: 'turn left', 'bear right', ... (Google's own words if unknown)."""
    words = MANEUVERS.get(step.get("maneuver", ""))
    if words:
        return words
    first = speakable(step.get("instruction", "")).split(".")[0].strip()
    return (first[:1].lower() + first[1:]) if first else "continue"


def turn_phrase(step: dict) -> str:
    """'turn left onto Serra Street'."""
    words, street = maneuver_words(step), street_of(step)
    return f"{words} onto {street}" if street and street.lower() not in words.lower() else words


def sentence(text: str) -> str:
    text = text.strip()
    text = text[:1].upper() + text[1:]
    return text if text.endswith((".", "?", "!")) else text + "."


class Narrator:
    """One route's narration: which cues each step has had, the cooldowns, the verbosity."""

    def __init__(self, robot, needs_ok=lambda step: False, level: str = DEFAULT_LEVEL) -> None:
        self.robot = robot
        self.needs_ok = needs_ok
        self.level = level if level in LEVELS else DEFAULT_LEVEL
        self.reset_steps()
        self.last_said = -1e9
        self.last_text = ""
        self.last_object = -1e9
        self.objects: dict[tuple[str, str], float] = {}  # (label, side) -> when last said
        self.seen: dict[tuple[str, str], float] = {}  # (label, side) -> when last in view
        self.announced: set[tuple[str, str]] = set()  # said, and still in view since

    def reset_steps(self) -> None:
        """A new route (a reroute): the per-step cues start over."""
        self.done: set[tuple[int, str]] = set()
        self.step_start: dict[int, float] = {}  # metres left on a step when it was first walked
        self.reassured: dict[int, tuple[float, float]] = {}  # step -> (metres left, time) at the last "still on"

    def at_least(self, level: str) -> bool:
        return LEVELS.index(self.level) >= LEVELS.index(level)

    # ---- saying
    def say(self, text: str, priority: str = "info") -> bool:
        """Say it out loud (the web app's own voice), unless an info cue comes too soon after the last."""
        now = self.robot.now()
        text = sentence(speakable(text))
        if priority != "turn" and now - self.last_said < GAP_S:
            return False
        if text == self.last_text and now - self.last_said < 3.0:
            return False
        ev = deaf.EVENTS.emit("nav_say", text, None, "")
        ev["data"] = {"say": text, "priority": priority}
        self.last_said, self.last_text = now, text
        return True

    def change_level(self, step: int) -> str:
        """quieter (-1) or more detail (+1); the new level."""
        i = max(0, min(len(LEVELS) - 1, LEVELS.index(self.level) + step))
        self.level = LEVELS[i]
        return self.level

    # ---- while walking a step
    def tick(self, steps: list[dict], i: int, to_end: float, to_dest: float) -> None:
        """One tick of walking step i: to_end metres left on it, to_dest to the destination."""
        now = self.robot.now()
        start = self.step_start.setdefault(i, to_end)
        last = i >= len(steps) - 1
        if last:
            if to_end <= ARRIVE_CUE_M and start > ARRIVE_CUE_M + 3 and (i, "arrive") not in self.done:
                self.done.add((i, "arrive"))
                self.say(f"Arriving {steps_phrase(to_end)}", "turn")
        else:
            nxt = steps[i + 1]
            gate = " I'll stop there and check for traffic" if self.needs_ok(nxt) else ""
            for key, at, margin in (("far", FAR_M, 5.0), ("near", NEAR_M, 4.0)):
                if to_end <= at and start > at + margin and (i, key) not in self.done:
                    self.done.add((i, key))
                    self.say(f"{steps_phrase(to_end)}, {turn_phrase(nxt)}.{gate}", "turn")
                    break
        if self.at_least("normal"):
            self.objects_cue(now)
        if self.at_least("detailed"):
            mark = self.reassured.setdefault(i, (to_end, now))
            if to_end > FAR_M + 10 and (mark[0] - to_end >= REASSURE_M or now - mark[1] >= REASSURE_S):
                self.reassured[i] = (to_end, now)
                where = street_of(steps[i])
                on = f"Still on {where}" if where else "Still going"
                rest = "to go" if last else "to the next turn"
                self.say(f"{on}, {steps_phrase(to_end)[3:]} {rest}" if steps_phrase(to_end).startswith("in ")
                         else f"{on}", "info")

    def objects_cue(self, now: float) -> None:
        """'A bench on your right': a thing close by, said once while it stays in view. It is said again only
        after it has been out of view for GONE_S (a dog walking alongside is not news every 20 s)."""
        seen_now = []
        for d in vision.fresh() or []:
            label = d["label"]
            if label not in OBJECTS:
                continue
            n = fisheye_geom.box_nearness(d["box"])
            if not (vision.is_close(d) or (n is not None and n >= fisheye_geom.SLOW_NEARNESS)):
                continue
            side = vision.side_of(d)  # "to the left", "to the right", "straight ahead"
            if label == "person" and side != "straight ahead":
                continue  # people beside the path: too many to mention
            seen_now.append((label, side))
        for key in seen_now:
            was_seen = self.seen.get(key)
            self.seen[key] = now
            fresh_sight = was_seen is None or now - was_seen >= GONE_S
            if fresh_sight and key in self.announced:
                self.announced.discard(key)  # it went out of view and came back: news again
            if key in self.announced or now - self.last_object < OBJECT_GAP_S:
                continue
            if now - self.objects.get(key, -1e9) < OBJECT_COOLDOWN_S:
                continue
            label, side = key
            name = WORDS.get(label, f"a {label}")
            where = "just ahead" if side == "straight ahead" else ("on your left" if "left" in side else "on your right")
            if self.say(f"{name} {where}", "info"):
                self.objects[key] = now
                self.announced.add(key)
                self.last_object = now

    # ---- what the agent did
    def on_start(self, steps: list[dict], i: int = 0) -> None:
        st = steps[i]
        first = speakable(st.get("instruction", "")).split(".")[0] or "Let's go"
        text = f"Let's go. {first}."
        if i + 1 < len(steps):
            text += f" Then {steps_phrase(st['distance_m'])}, {turn_phrase(steps[i + 1])}."
        else:
            text += f" It's about {int(round(st['distance_m'] / STEP_M / 5.0) * 5)} steps."
        self.say(text, "turn")

    def on_waypoint(self, step: dict) -> None:
        words = turn_phrase(step)
        self.say(words if words.startswith(("continue", "keep")) else f"{words} now", "turn")

    def on_gate(self, step: dict) -> None:
        """Pupper's own traffic check couldn't tell (nav_agent.crossing_gate says the rest itself)."""
        self.say("I can't make sure the road is clear. Check for traffic, and tell me when it's safe to cross.", "turn")

    def on_detour(self, bearing_deg: float) -> None:
        if self.at_least("normal"):
            self.say(f"Something's in the way. Going around it on the {'left' if bearing_deg < 0 else 'right'}.", "turn")

    def on_reroute(self) -> None:
        if self.at_least("normal"):
            self.say("This way is blocked. Finding another way.", "turn")

    def on_wait(self, seconds: float) -> None:
        if seconds >= 3 and self.at_least("normal"):
            self.say("Waiting a moment for people to pass.", "info")

    def on_arrived(self, destination: str) -> None:
        self.say(f"We've arrived at {destination}.", "turn")
