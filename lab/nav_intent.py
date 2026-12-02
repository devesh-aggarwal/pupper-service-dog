"""Step intentions: what a person takes from Google's directions, rather than its line.

"Head south on North-South Axis toward Jane Stanford Way (80 m)", then "Turn left onto Jane Stanford Way"
becomes: walk south, about 80 m, along North-South Axis, and at the end turn left onto Jane Stanford Way.
The navigator walks that intention (nav_agent's follow_path): along the sidewalk it sees, roughly in that
direction, curving with the path, and only looks for the turn once it is close (decision_zone_m). GPS is a
coarse check on progress, not a line to steer along: it is a few metres off at the best of times.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import navigation as nav
from nav_narration import MANEUVERS, street_of

TURNS = {"TURN_LEFT": "left", "TURN_RIGHT": "right", "TURN_SLIGHT_LEFT": "slight_left",
         "TURN_SLIGHT_RIGHT": "slight_right", "TURN_SHARP_LEFT": "sharp_left", "TURN_SHARP_RIGHT": "sharp_right",
         "UTURN_LEFT": "uturn", "UTURN_RIGHT": "uturn", "FORK_LEFT": "slight_left", "FORK_RIGHT": "slight_right",
         "RAMP_LEFT": "slight_left", "RAMP_RIGHT": "slight_right", "STRAIGHT": "straight", "NAME_CHANGE": "straight",
         "MERGE": "straight", "DEPART": "straight", "ROUNDABOUT_LEFT": "left", "ROUNDABOUT_RIGHT": "right"}
START_LEG_M = 10.0  # the step's first stretch, for the direction to set off in


@dataclass
class StepIntent:
    index: int
    instruction: str
    bearing: float  # compass degrees, the step's overall direction (start to end)
    bearing_start: float  # ... and over its first START_LEG_M (to set off in after a turn)
    length_m: float
    on_street: str  # what it walks along ("North-South Axis"), or ""
    turn: str  # what to do at its end: left, right, slight_left, ..., straight, uturn, end
    turn_words: str  # "turn left onto Jane Stanford Way", for the narrator and the agent
    onto_street: str  # the next step's street, or ""
    end_point: tuple[float, float]  # (lat, lon) where the step ends (the corner)
    decision_zone_m: float  # look for the turn once this close to the end
    points: list = field(default_factory=list)  # the step's polyline, (lat, lon)

    def summary(self) -> dict:
        """What the agent reads about it."""
        return {"step": self.index, "walk": f"{nav.compass_word(self.bearing)} ({self.bearing:.0f} deg)",
                "metres": round(self.length_m), "along": self.on_street or "(no name)", "then": self.turn,
                "then_words": self.turn_words, "look_for_the_turn_within_m": round(self.decision_zone_m)}


def decision_zone(length_m: float) -> float:
    """How close to a step's end to start looking for the turn: a quarter of the step, 15-30 m."""
    return max(15.0, min(30.0, 0.25 * length_m))


def _bearing(a: tuple[float, float], b: tuple[float, float]) -> float:
    x, y = nav.to_xy(b[0], b[1], a)
    return nav.bearing_to(x, y)


def _point_along(points: list, metres: float) -> tuple[float, float]:
    """The polyline point about this far from its start (the last if it is shorter)."""
    origin = points[0]
    xy = [nav.to_xy(la, lo, origin) for la, lo in points]
    line = nav.Line(xy)
    x, y = line.point_at(metres)
    lat0, lon0 = origin
    return (lat0 + math.degrees(y / nav.R_EARTH),
            lon0 + math.degrees(x / (nav.R_EARTH * math.cos(math.radians(lat0)))))


def intents(steps: list[dict]) -> list[StepIntent]:
    """Google's steps as intentions."""
    out = []
    for i, st in enumerate(steps):
        pts = st["points"]
        nxt = steps[i + 1] if i + 1 < len(steps) else None
        turn = TURNS.get(nxt.get("maneuver", ""), "straight") if nxt else "end"
        if nxt:
            words = MANEUVERS.get(nxt.get("maneuver", ""), "continue")
            onto = street_of(nxt)
            turn_words = f"{words} onto {onto}" if onto and onto.lower() not in words else words
        else:
            onto, turn_words = "", "arrive"
        length = float(st.get("distance_m") or 0.0) or nav.Line([nav.to_xy(la, lo, pts[0]) for la, lo in pts]).length
        out.append(StepIntent(
            index=i, instruction=st["instruction"], bearing=_bearing(pts[0], pts[-1]),
            bearing_start=_bearing(pts[0], _point_along(pts, min(START_LEG_M, length))),
            length_m=length, on_street=street_of(st), turn=turn, turn_words=turn_words, onto_street=onto,
            end_point=tuple(pts[-1]), decision_zone_m=decision_zone(length), points=list(pts)))
    return out


def signed_offset(line: nav.Line, x: float, y: float) -> tuple[float, float, float]:
    """(distance along the line, distance from it, its compass bearing there). The distance from it is
    signed: + when (x, y) is to the right of the line's direction, - to the left."""
    best = None
    for i, ((x0, y0), (x1, y1)) in enumerate(zip(line.pts, line.pts[1:])):
        dx, dy = x1 - x0, y1 - y0
        seg = dx * dx + dy * dy
        t = 0.0 if seg == 0 else max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / seg))
        px, py = x0 + t * dx, y0 + t * dy
        off = math.hypot(x - px, y - py)
        if best is None or off < best[0]:
            side = (dx * (y - y0) - dy * (x - x0))  # > 0: to the left of the direction of travel
            best = (off, line.cum[i] + t * math.sqrt(seg), -math.copysign(off, side) if side else 0.0,
                    nav.bearing_to(dx, dy) if seg else 0.0)
    _, along, signed, bearing = best
    return along, signed, bearing
