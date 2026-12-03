"""Blind mode's senses: what the eyes service sees, and when the way is blocked.

The eyes service (vision/eyes.py, on the Pi or a laptop) watches the camera and posts to the robot
server, which keeps the latest here:

  VISION      the COCO detector's boxes (POST /vision/detections): {label, score, box}, box = [x, y, w, h]
              as fractions of the frame, x to the right, y down.
  FREESPACE   the depth sense (POST /vision/freespace): for five strips of the view cut by bearing,
              where the nearest thing standing on the floor meets the floor, as Lab 5's row
              (``nearness``, lab/fisheye_geom.py). Also the fisheye's image disc (``circle``).

path_blocked() is the obstacle rule find uses while it walks (lab/blind_mode.py): a close thing the
detector can name in the way ("a chair is right in front of me"), else anything the depth sense sees
close in the way ("something low"). It runs only inside find's own walking; the lab's move, turn and
arc are unchanged. Stale data (nothing posted lately) means blind: the rule stays out of the way,
and find, seeing no depth sense, only turns.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import urllib.error
import urllib.request

log = logging.getLogger("vision")

FRESH_S = 2.0  # detections older than this are no eyes at all
MIN_SCORE = 0.4
# Some classes need more: on 2026-12-03 the detector called the demo room's carpet a "bed" (0.47), one box over
# the whole floor ahead, and every walk-up stopped short at "a bed is right in front of me, right at my feet".
LABEL_MIN_SCORE = {"bed": 0.6}
VISION: dict = {"time": 0.0, "detections": [], "width": 0, "height": 0}

# Free space: five strips, left to right, cut by bearing (the camera is a 180-degree fisheye, so the
# eyes service cuts them at -45, -15, +15 and +45 degrees): "ahead" is the middle three, within 45
# degrees of straight on, which is what a forward step can hit. Each strip: nearness (Lab 5's row of
# the nearest base), closest_m (metres; the desk tests post that form) or near_frac (a relative model).
STRIPS = ["left", "center-left", "center", "center-right", "right"]
AHEAD = {"center-left", "center", "center-right"}
LEFT = {"left", "center-left"}
RIGHT = {"center-right", "right"}
# The detector's "ahead" is the same: a box whose bearing is within AHEAD_DEG of straight on. (The box's
# centre between 0.25 and 0.75 of the frame's width, as the first version had it, spans about +-90
# degrees on this fisheye, so a person standing beside the robot blocked every forward walk.)
AHEAD_DEG = 45.0
FREESPACE_FRESH_S = 2.5  # a depth summary older than this (counting from its frame) is not trusted
STOP_M = 0.45  # metric posts only: nothing closer than this in the direction of a move
CAM_HEIGHT_STANDING_M = 0.22  # the camera's height, lying and standing, for the eyes service's ground bands (the
CAM_HEIGHT_LYING_M = 0.12  # grass rule was tuned in the field with these; the measured height is fisheye_geom.CAM_HEIGHT_M)
# Lab 5's row of a thing's base (0.5 is the horizon, fisheye_geom.STOP_NEARNESS 0.794 is where the
# Lab 5 follower stops at a person's feet): a base at BLOCK_NEARNESS or lower in the image is in the
# way. Measured on the robot: a backpack at its feet 0.71, a cable hanging in front 0.74, chairs a metre off 0.54.
BLOCK_NEARNESS = 0.68
NEAR_FRAC_BLOCK = 0.45  # relative: the near surface fills this much of the lower band
WHOLE_FRAME = [0.5, 0.5, 0.5, 0.5]  # the image disc until an eyes service has measured the real one
FREESPACE: dict = {"time": 0.0, "strips": [], "mode": "", "eyes_url": "", "circle": list(WHOLE_FRAME), "source": ""}
# The detector runs on the whole frame, black border and all, and on the bright disc in it it sometimes
# sees one huge "person" (score 0.96) reaching well out into the black: seen on the robot's debug view,
# where it blocked every forward walk. Real things are inside the disc: a box counts only if at least
# MIN_IN_LENS of it is (false boxes measured 0.36-0.45 inside, real ones 0.62-1.0, a person filling the view 0.8).
MIN_IN_LENS = 0.55

# Attention: the eyes service runs at full rate only while it matters (a motion running or queued,
# follow mode on, or a search started or the debug page polled in the last ATTENTION_S) and idles
# otherwise, which keeps the Pi cool. Its posts' replies and GET /vision say so.
ATTENTION_S = 10.0
ATTENTION: dict = {"until": 0.0}
# Who is posting free space (the Pi's own eyes, a laptop's): a poster that sees another fresh source stands down.
POSTERS: dict[str, float] = {}
OTHER_FRESH_S = 2.0
EYES_ALIVE_S = 15.0  # an eyes service that posted within this is alive (idle, it posts every 5 s)
EYES_TIMEOUT_S = 25.0

# What people call things -> what the COCO detector calls them. Anything else is matched by name.
SYNONYMS = {
    "phone": "cell phone", "mobile": "cell phone", "iphone": "cell phone", "mug": "cup", "glass": "cup",
    "water bottle": "bottle", "ball": "sports ball", "tennis ball": "sports ball", "computer": "laptop",
    "bag": "backpack", "purse": "handbag", "controller": "remote", "tv remote": "remote", "television": "tv",
    "monitor": "tv", "screen": "tv", "someone": "person", "somebody": "person", "people": "person",
    "human": "person", "man": "person", "woman": "person", "kid": "person", "seat": "chair", "sofa": "couch",
    "plant": "potted plant", "bike": "bicycle", "puppy": "dog", "kitty": "cat", "notebook": "book",
}
COCO_NAMES = {
    "person", "bicycle", "car", "motorcycle", "bus", "train", "truck", "boat", "bench", "bird", "cat", "dog", "backpack",
    "umbrella", "handbag", "suitcase", "sports ball", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana",
    "apple", "orange", "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
}
# Classes the detector hedges between (the fisheye distorts things): asked for one, its look-alikes count too.
LOOKALIKES = {
    "backpack": {"suitcase", "handbag"}, "handbag": {"backpack", "suitcase"}, "suitcase": {"backpack", "handbag"},
    "chair": {"couch", "bench"}, "couch": {"chair", "bed"}, "cup": {"bowl", "wine glass"}, "bottle": {"cup", "vase"},
    "sports ball": {"apple", "orange", "frisbee"}, "laptop": {"tv", "keyboard"}, "tv": {"laptop"},
    "cell phone": {"remote"}, "remote": {"cell phone"}, "dog": {"cat", "teddy bear"}, "cat": {"dog", "teddy bear"},
}


# ============================================================ what the eyes service posts
def update_detections(detections: list, width: int = 0, height: int = 0, frame_age_s: float = 0.0) -> int:
    """The detector's latest boxes. Bad entries are dropped, never a crash. ``frame_age_s``: how long ago
    their frame was taken (the Pi takes about a second), so VISION["time"] is when they were there."""
    clean = []
    for d in detections or []:
        try:
            box = [max(0.0, min(1.0, float(v))) for v in d["box"]][:4]
            if len(box) != 4 or box[2] <= 0 or box[3] <= 0:
                continue
            clean.append({"label": str(d["label"]).lower()[:40], "score": float(d.get("score", 1.0)), "box": box})
        except (KeyError, TypeError, ValueError):
            continue
    try:
        age = max(0.0, min(10.0, float(frame_age_s or 0.0)))
    except (TypeError, ValueError):
        age = 0.0
    VISION.update(time=time.time() - age, detections=clean, width=int(width or 0), height=int(height or 0))
    return len(clean)


def update_freespace(strips: list, mode: str = "relative", eyes_url: str = "", circle: list | None = None,
                     frame_age_s: float = 0.0, source: str = "") -> int:
    """The eyes service's latest free-space summary. Bad strips are dropped, never a crash."""
    clean = []
    for st in strips or []:
        try:
            name = str(st["name"])
            if name not in STRIPS:
                continue
            closest = st.get("closest_m")
            near = st.get("near_frac")
            nearness = st.get("nearness")
            clean.append({"name": name,
                          "closest_m": None if closest is None else max(0.0, float(closest)),
                          "near_frac": None if near is None else max(0.0, min(1.0, float(near))),
                          "nearness": None if nearness is None else max(0.0, min(1.0, float(nearness))),
                          **{k: None if st.get(k) is None else max(0.0, min(1.0, float(st[k])))
                             for k in ("sidewalk_frac", "road_frac", "grass_frac", "grass_near_frac")}})
        except (KeyError, TypeError, ValueError):
            continue
    try:
        age = max(0.0, min(30.0, float(frame_age_s or 0.0)))
    except (TypeError, ValueError):
        age = 0.0
    source = str(source or "")[:40]
    FREESPACE.update(time=time.time() - age, strips=clean, mode=str(mode or "relative")[:16], source=source)
    POSTERS[source] = time.time() - age
    if eyes_url:  # an eyes service without Gemma (the Pi's own) posts none, so a laptop's stays known
        FREESPACE["eyes_url"] = str(eyes_url)[:200]
    try:
        vals = [float(v) for v in (circle or [])]
        cx, cy, r = vals[:3]
        rh = vals[3] if len(vals) > 3 else r  # the radius as a fraction of the height, if the eyes service says
        if 0.2 <= cx <= 0.8 and 0.2 <= cy <= 0.8 and 0.15 <= r <= 0.5 and 0.15 <= rh <= 0.6:
            FREESPACE["circle"] = [cx, cy, r, rh]
    except (TypeError, ValueError):
        pass
    return len(clean)


def wake(seconds: float = ATTENTION_S) -> None:
    """Something needs the eyes (a search, the debug page): look properly for a while."""
    ATTENTION["until"] = max(ATTENTION["until"], time.time() + seconds)


def attention_now(robot=None) -> bool:
    """Should the eyes run at full rate right now?"""
    if time.time() < ATTENTION["until"]:
        return True
    if robot is None:
        return False
    try:
        return bool(robot.following or robot.current is not None or not robot.commands.empty())
    except Exception:
        return False


def eyes_alive() -> bool:
    """Is any eyes service posting at all (idle posts count)? The data may still be stale at this
    instant: that is the gating, not a fault, and the eyes wake within half a second of a search. While the phone's
    LiDAR measures, the eyes post no depth (their depth model stands down): their segmenter's posts count then."""
    now = time.time()
    return any(now - t <= EYES_ALIVE_S for t in POSTERS.values()) or (phone_fresh() and bool(SURFACE["time"])
                                                                      and now - SURFACE["time"] <= EYES_ALIVE_S)


def others_fresh(source: str) -> bool:
    """Has a different eyes service posted free space within OTHER_FRESH_S?"""
    now = time.time()
    return any(src != source and now - t <= OTHER_FRESH_S for src, t in POSTERS.items())


def camera_height_m(robot) -> float:
    """How high the camera is right now: lying (motors idle) or standing (anything else)."""
    from robot_api import MOTORS_IDLE

    try:
        lying = robot.state_now is MOTORS_IDLE
    except Exception:
        lying = False
    return CAM_HEIGHT_LYING_M if lying else CAM_HEIGHT_STANDING_M


# ============================================================ the depth sense
# ---- the iPhone's LiDAR (vision/phone_depth.py, POST /vision/phone): measured metres for the strips it sees (the
# middle three), 10-60 times a second. Merged into fresh_freespace(): each strip takes the nearer of the phone's and
# the fisheye's, a drop (the ground falling away) counts as something in the way, and with the fisheye's summary
# too old, every strip the phone doesn't cover is closed (0 m): unknown is never open. Not a POSTER (the fisheye's
# eyes service would stand down for it). No phone posting: everything is as before.
PHONE: dict = {"time": 0.0, "strips": {}, "ground": None, "fps": None}
PHONE_FRESH_S = 0.6  # a phone summary older than this isn't used (it posts at 10 Hz)
PHONE_COVER_ALONE = 0.6  # a strip the phone sees less of than this (a diagonal, the phone upright) counts only together
#                          with the fisheye's: alone, the part it doesn't see might hold anything (then: closed)


# ---- the segmenter's surface on its own (vision/eyes.py, POST /vision/surface): while the phone measures depth, the
# fisheye's depth model stands down to free the Pi's CPU, and the segmenter (the grass rule's) posts its strips here.
# Merged onto the phone's strips the same way it rides on the fisheye's (fresh: at most FREESPACE_FRESH_S old).
SURFACE: dict = {"time": 0.0, "strips": {}}
SURFACE_KEYS = ("sidewalk_frac", "road_frac", "grass_frac", "grass_near_frac")


def update_surface(strips: list, frame_age_s: float = 0.0) -> int:
    """The segmenter's latest strips without depth: [{name, sidewalk_frac, road_frac, grass_frac, grass_near_frac}]."""
    clean = {}
    for st in strips or []:
        try:
            name = str(st["name"])
            if name not in STRIPS:
                continue
            clean[name] = {k: max(0.0, min(1.0, float(st[k]))) for k in SURFACE_KEYS if st.get(k) is not None}
        except (KeyError, TypeError, ValueError):
            continue
    try:
        age = max(0.0, min(30.0, float(frame_age_s or 0.0)))
    except (TypeError, ValueError):
        age = 0.0
    SURFACE.update(time=time.time() - age, strips=clean)
    return len(clean)


def _surface(name: str) -> dict:
    """The segmenter's own strip (POST /vision/surface), when it is fresh; else nothing."""
    if not SURFACE["time"] or time.time() - SURFACE["time"] > FREESPACE_FRESH_S:
        return {}
    return SURFACE["strips"].get(name, {})


def update_phone(strips: list, frame_age_s: float = 0.0, ground: dict | None = None, fps: float | None = None) -> int:
    """The phone LiDAR's latest strips: [{name, closest_m, drop_m}]. Bad entries are dropped, never a crash."""
    clean = {}
    for st in strips or []:
        try:
            name = str(st["name"])
            if name not in STRIPS:
                continue
            drop = st.get("drop_m")
            clean[name] = {"closest_m": max(0.0, float(st.get("closest_m", 0.0))),
                           "drop_m": None if drop is None else max(0.0, float(drop)),
                           "cover": max(0.0, min(1.0, float(st.get("cover", 1.0))))}
        except (KeyError, TypeError, ValueError):
            continue
    try:
        age = max(0.0, min(30.0, float(frame_age_s or 0.0)))
    except (TypeError, ValueError):
        age = 0.0
    PHONE.update(time=time.time() - age, strips=clean, ground=ground if isinstance(ground, dict) else None, fps=fps)
    return len(clean)


def phone_fresh() -> bool:
    return bool(PHONE["time"]) and bool(PHONE["strips"]) and time.time() - PHONE["time"] <= PHONE_FRESH_S


PHONE_LOST_S = 1.5  # the phone has sent nothing this long (it posts 10 a second, strips or none): its stream ended


def phone_lost() -> bool:
    """The phone was streaming since the server started, and has stopped (Record3D ended the stream: its record
    button pressed again, the screen locked). Not when it streams but can't see the floor (that's phone_fresh), and
    not when no phone ever posted (no phone: everything is as before)."""
    return bool(PHONE["time"]) and time.time() - PHONE["time"] > PHONE_LOST_S


def strip_metres(st: dict) -> float:
    """How far a strip is open, metres (inf: nothing seen in it), the way blind_mode.sector_ranges reads it."""
    from fisheye_geom import FAR_M, floor_m

    n = st.get("nearness")
    if n is not None:  # Lab 5's row of the nearest base -> metres (the measured camera: fisheye_geom.floor_m)
        d = floor_m(n)
        return float("inf") if d >= FAR_M else d
    if st.get("closest_m") is not None:
        return st["closest_m"]
    if st.get("near_frac") is not None and st["near_frac"] >= NEAR_FRAC_BLOCK:
        return 0.0
    return float("inf")


def _merged() -> tuple[list[dict] | None, dict[str, float]]:
    """(the strips, each strip's age) from the fisheye's summary and the phone's (see PHONE)."""
    now = time.time()
    fish_age = now - FREESPACE["time"] if FREESPACE["time"] else float("inf")
    fish = FREESPACE["strips"] if fish_age <= FREESPACE_FRESH_S else None
    if not phone_fresh():
        return fish, {n: fish_age for n in STRIPS}
    ph, ph_age = PHONE["strips"], now - PHONE["time"]
    base = {st["name"]: st for st in (fish or [])}
    out, ages = [], {}
    for n in STRIPS:
        f, p = base.get(n), ph.get(n)
        if p is not None and f is None and p.get("cover", 1.0) < PHONE_COVER_ALONE:
            p = None  # the phone sees only part of it, and nothing else looked: closed below
        if p is None:
            out.append(f if f is not None else {"name": n, "closest_m": 0.0, "near_frac": None, "nearness": None,
                                                "unknown": True, **_surface(n)})  # closed: nobody looked
            ages[n] = fish_age if f is not None else float("inf")
            continue
        pm = min(p["closest_m"], p["drop_m"] if p["drop_m"] is not None else float("inf"))
        fm = strip_metres(f) if f is not None else float("inf")
        st = dict(f) if f is not None else {"name": n, **_surface(n)}
        st.update(closest_m=round(min(pm, fm), 2), nearness=None, near_frac=None, phone=True)
        out.append(st)
        ages[n] = ph_age if pm <= fm else fish_age
    return out, ages


def fresh_freespace(max_age_s: float = FREESPACE_FRESH_S) -> list[dict] | None:
    """The strips if the depth summary is recent (its frame at most max_age_s old), else None (no depth
    sense: no rule applies). With the phone's LiDAR posting, the two merged (see PHONE)."""
    if phone_fresh():
        return _merged()[0]
    if time.time() - FREESPACE["time"] > max_age_s:
        return None
    return FREESPACE["strips"]


def freespace_age() -> float:
    """How old the latest depth summary's frame is, seconds (inf: none yet). At walking pace this is how far
    behind the depth sense is: 1 s old at 1 m/s is a metre walked since that look. The phone's, when it is fresh."""
    ages = [time.time() - FREESPACE["time"]] if FREESPACE["time"] else []
    if phone_fresh():
        ages.append(time.time() - PHONE["time"])
    return min(ages) if ages else float("inf")


def strip_ages() -> dict[str, float]:
    """Each strip's age, seconds: the phone's where its reading is the one that counts, else the fisheye's (inf:
    nothing). Navigation ages each strip by what it walked since its own look."""
    return _merged()[1]


def unknown_strips() -> set[str]:
    """The strips that read closed only because nothing has looked at them (the phone's LiDAR sees the middle three,
    and the fisheye's depth stands down while it does): never walked into, but worth turning to look at."""
    return {st["name"] for st in fresh_freespace() or [] if st.get("unknown")}


def strip_blocked(st: dict) -> str | None:
    """Why this strip counts as blocked, or None. The eyes service posts nearness (Lab 5's row of
    the base, calibrated); closest_m is the metric form the desk tests use."""
    n = st.get("nearness")
    if n is not None:
        from fisheye_geom import STOP_NEARNESS

        if n >= STOP_NEARNESS:
            return "right at my feet"
        return "very close" if n >= BLOCK_NEARNESS else None
    if st.get("closest_m") is not None:
        return f"about {st['closest_m']:.1f} m away" if st["closest_m"] <= STOP_M else None
    if st.get("near_frac") is not None and st["near_frac"] >= NEAR_FRAC_BLOCK:
        return "very close (low, by my depth sense)"
    return None


def freespace_blocked(vx: float, vy: float) -> str | None:
    """None if the depth sense shows nothing close in the way of a move at (vx, vy), else why not.
    Class-agnostic: it doesn't know what the thing is, only that it is there."""
    strips = fresh_freespace()
    if not strips:
        return None
    wanted: set[str] = set()
    if vx > 0:
        wanted |= AHEAD
    if vy > 0:
        wanted |= LEFT
    if vy < 0:
        wanted |= RIGHT
    hits = [(st, why) for st in strips if st["name"] in wanted for why in [strip_blocked(st)] if why]
    if not hits:
        return None
    st, why = max(hits, key=lambda h: (h[0].get("nearness") or 0.0, -(h[0]["closest_m"] if h[0]["closest_m"] is not None else 9.0)))
    where = "right in front of me" if st["name"] == "center" else f"ahead on my {'left' if st['name'] in LEFT else 'right'}" \
        if st["name"] in AHEAD else f"on my {'left' if st['name'] in LEFT else 'right'}"
    return (f"blocked: something low is {where}, {why}; my depth sense sees it even though I can't name it"
            " (a chair leg, a cable, a shoe?). I won't walk into it")


# ============================================================ the surface sense (navigation's sidewalk rule)
# The eyes service's segmenter (vision/eyes.py, Surface) labels the ground just ahead of the feet in each
# strip: sidewalk_frac is the share of it that is sidewalk (road_frac: road). Navigation walks only where
# it sees sidewalk (lab/nav_agent.py); no surface data (no model, stale posts) leaves the rule out of the way.
SIDEWALK_MIN = 0.5  # a strip is walkable when at least this much of its ground ahead is sidewalk


def strip_walkable(st: dict) -> bool | None:
    """Is this strip's ground ahead sidewalk? None: the strip has no surface data."""
    f = st.get("sidewalk_frac")
    return None if f is None else f >= SIDEWALK_MIN


def surface_strips() -> dict[str, float] | None:
    """{strip: sidewalk_frac} from the latest fresh summary, or None when there is no surface data."""
    out = {st["name"]: st["sidewalk_frac"] for st in (fresh_freespace() or []) if st.get("sidewalk_frac") is not None}
    return out or None


def sidewalk_seen() -> bool | None:
    """Is there sidewalk in any strip ahead? None: no surface data (the rule doesn't apply)."""
    fr = surface_strips()
    if fr is None:
        return None
    return any(f >= SIDEWALK_MIN for n, f in fr.items() if n in AHEAD)


# ---- grass: navigation never walks onto it (every other surface is fine)
# The segmenter's strips also say how much of the ground ahead is grass (green terrain or vegetation):
# grass_near_frac for 0.3-1 m ahead of the feet, grass_frac for 1-3 m. No numbers: the rule stands aside.
GRASS_MIN = 0.4  # a strip whose band is at least this much grass counts as grass that way


def grass_strips() -> dict[str, dict[str, float]] | None:
    """{strip: {"feet": grass_near_frac, "ahead": grass_frac}} from the latest fresh summary (a band with no
    number is left out), or None when there is no grass data at all."""
    out = {}
    for st in fresh_freespace() or []:
        g = {k: st[f] for k, f in (("feet", "grass_near_frac"), ("ahead", "grass_frac")) if st.get(f) is not None}
        if g:
            out[st["name"]] = g
    return out or None


# ============================================================ the detector
def in_lens(box: list) -> float | None:
    """How much of a box (0..1) is inside the camera's image disc, as the eyes service measured it.
    None until it has (no eyes service): then every box counts."""
    c = FREESPACE.get("circle") or WHOLE_FRAME
    if list(c) == WHOLE_FRAME:
        return None
    cx, cy, r, rh = c
    x, y, w, h = box
    n = 10
    inside = sum(((x + (i + 0.5) / n * w - cx) / r) ** 2 + ((y + (j + 0.5) / n * h - cy) / rh) ** 2 <= 1.0
                 for i in range(n) for j in range(n))
    return inside / (n * n)


def counts(d: dict) -> bool:
    """Does a detection count at all: sure enough, and mostly inside the image disc (not the black border)?"""
    frac = in_lens(d["box"])
    return (d["score"] >= LABEL_MIN_SCORE.get(d.get("label", ""), MIN_SCORE)
            and (frac is None or frac >= MIN_IN_LENS))


def fresh() -> list[dict] | None:
    """The detections that count, if they are recent, else None (blind: no rule applies)."""
    if time.time() - VISION["time"] > FRESH_S:
        return None
    return [d for d in VISION["detections"] if counts(d)]


def how_near(n: float | None) -> str:
    """Lab 5's row of a thing's base, in words a person understands."""
    from fisheye_geom import SLOW_NEARNESS, STOP_NEARNESS

    if n is None:
        return "at an unknown distance"
    if n >= STOP_NEARNESS:
        return "right at my feet"
    if n >= BLOCK_NEARNESS:
        return "very close"
    if n >= SLOW_NEARNESS:
        return "close"
    return "far away" if n < 0.55 else "a few steps away"


def side_of(d: dict) -> str:
    from fisheye_geom import box_bearing_deg

    b = box_bearing_deg(d["box"])
    return "to the left" if b < -12 else "to the right" if b > 12 else "straight ahead"


def how_close(d: dict) -> str:
    """How near a detected thing is: Lab 5's rule on its box's bottom edge (its base on the floor),
    with the box's size as the fallback for a box the lens model can't place."""
    from fisheye_geom import box_nearness

    n = box_nearness(d["box"])
    if n is not None:
        return how_near(n)
    x, y, w, h = d["box"]
    if h >= 0.6 or w >= 0.7:
        return "very close"
    if h >= 0.4 or (y + h >= 0.9 and w * h >= 0.08):
        return "close"
    return "a few steps away" if h >= 0.2 else "far away"


def is_close(d: dict) -> bool:
    """In the way if walked into: its base at BLOCK_NEARNESS or lower in the image (the row that
    blocks a walk), or, for a box the lens model can't place, big in the frame."""
    from fisheye_geom import box_nearness

    n = box_nearness(d["box"])
    if n is not None:
        return n >= BLOCK_NEARNESS
    return how_close(d) in ("very close", "close")


def in_ahead(d: dict) -> bool:
    """Is a detection where a forward step can hit it: within AHEAD_DEG of straight on (by its bearing)?"""
    from fisheye_geom import box_bearing_deg

    return abs(box_bearing_deg(d["box"])) <= AHEAD_DEG


def detection_blocked(vx: float, vy: float) -> str | None:
    """The detector's rule: a known thing, close, in the way (or None)."""
    dets = fresh()
    if not dets:
        return None
    for d in sorted(dets, key=lambda d: -d["box"][3]):  # the biggest (closest) first
        if not is_close(d):
            continue
        cx = d["box"][0] + d["box"][2] / 2
        ahead = in_ahead(d)
        if (vx > 0 and ahead) or (vy > 0 and cx < 0.4) or (vy < 0 and cx > 0.6):
            where = "right in front of me" if ahead else f"on my {'left' if cx < 0.5 else 'right'}"
            return f"blocked: a {d['label']} is {where}, {how_close(d)}; I won't walk into it"
    return None


def path_blocked(vx: float, vy: float) -> str | None:
    """None if nothing close is in the way of a move at (vx, vy), else why not. The detector names
    what it knows (a chair, a person); the depth sense catches anything else without naming it."""
    return detection_blocked(vx, vy) or (freespace_blocked(vx, vy) if USE_DEPTH or phone_fresh() else None)


# The depth sense can see "something low" on clear floor (it did in a new room, and every walk stopped
# short). PUPPER_DEPTH_OBSTACLES=off (robot/start.sh sets it) leaves only the detector's named things
# (a person, a chair) to stop a walk; the depth sense still picks roam directions and ranges. That was the
# fisheye's depth, a guess from one picture: the phone's LiDAR measures, so while it streams its strips always
# stop a walk, whatever this says (on 2026-12-03, with them left out, find walked straight into a chair the
# LiDAR saw, and never went around it: the detector named it only when it was touching, as an "airplane").
USE_DEPTH = os.environ.get("PUPPER_DEPTH_OBSTACLES", "on") != "off"


# ============================================================ is a thing in view?
def matches(wanted: str, label: str) -> bool:
    """Does the detector's label count as what the person asked for (synonyms and look-alikes too)?"""
    wanted = SYNONYMS.get(wanted, wanted)
    if label in LOOKALIKES.get(wanted, set()):
        return True
    return wanted == label or wanted in label.split() or label in wanted.split() or wanted == label.replace(" ", "")


def detector_knows(name: str) -> bool:
    return any(matches(name, c) for c in COCO_NAMES)


# Go get help (collapse_watch.go_get_help) looks for someone on their feet, never the person on the floor:
# a standing person's box is taller than wide; someone lying (or sitting) on the floor is not.
STANDING_PERSON = "standing person"
STANDING_RATIO = 1.2  # box height / width, in pixels, at least this


def standing_ok(name: str, box: list | None) -> bool:
    """False only when looking for a 'standing person' and ``box`` ([x, y, w, h] fractions) isn't one."""
    if name != STANDING_PERSON:
        return True
    if not box or len(box) < 4 or box[2] <= 0:
        return False
    return box[3] * (VISION["height"] or 3) >= STANDING_RATIO * box[2] * (VISION["width"] or 4)


def visible(name: str, since: float = 0.0, toward: float | None = None) -> dict | None:
    """The best fresh detection of ``name`` (seen after ``since``), or None. toward (degrees, + right): of two in view,
    the one nearest that bearing (the one being walked to: by score, it flips between two chairs)."""
    if VISION["time"] < since:
        return None
    hits = [d for d in fresh() or [] if matches(name, d["label"]) and standing_ok(name, d["box"])]
    if not hits:
        return None
    if name == STANDING_PERSON:  # with two people, the best score flips between them: commit to the nearest (tallest box)
        return max(hits, key=lambda d: d["box"][3])
    if toward is not None and len(hits) > 1:
        from fisheye_geom import box_bearing_deg
        return min(hits, key=lambda d: abs(box_bearing_deg(d["box"]) - toward))
    return max(hits, key=lambda d: d["score"])


def eyes_url() -> str:
    """Where the eyes service is: $PUPPER_EYES_URL, else what it said when it last posted free space."""
    return os.environ.get("PUPPER_EYES_URL", "").rstrip("/") or FREESPACE.get("eyes_url", "").rstrip("/")


def ask_eyes(url: str, path: str, payload: dict, timeout: float = EYES_TIMEOUT_S) -> dict:
    """POST json to the eyes service and return its json (blocking: call it in a thread)."""
    req = urllib.request.Request(url + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


async def seen_now(name: str, toward: float | None = None, ask: str = "") -> dict | None:
    """Is the thing in view right now? The detector's word, else the eyes service's /exists (Gemma,
    for a thing the detector has no class for, or misses). None when not seen, or no eyes. toward: as visible's.
    ask: what Gemma is asked, when it is more than the detector's name ('chair behind the trash cans')."""
    hit = visible(name, toward=toward)
    if hit:
        return {"source": "detector", "box": hit["box"]}
    url = eyes_url()
    if not url:
        return None
    try:
        reply = await asyncio.to_thread(ask_eyes, url, "/exists", {"name": ask or name}, 20.0)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
        log.warning("eyes /exists failed: %s", e)
        return None
    if reply.get("found") and standing_ok(name, reply.get("box")):
        return {"source": reply.get("source", "eyes"), "box": reply.get("box")}
    return None
