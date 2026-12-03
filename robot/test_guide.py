#!/usr/bin/env python3
"""Desk tests for guide mode (lab/guide_mode.py). No robot, no ROS, no eyes service.

    python3 lab/test.py guide      # just these
    python3 lab/test.py            # everything

They run in blind mode's simulated room (robot/test_blind_mode.py's Room: walls, things, the depth
strips by ray casting, the detector's boxes) with two additions: a table the depth sense sees under
(open between its legs) but the detector names, and the person on the handle, walking Pupper's own
path HANDLE_M behind it, so the checks can say whether *they* cleared everything, not only Pupper.
"""

from __future__ import annotations

import asyncio
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_blind_mode as tb  # noqa: E402  the fake robot, lab/ loaded, the room and the fake camera
import test_tools as tt  # noqa: E402
from test_tools import check, tools  # noqa: E402

import blind_mode as blind  # noqa: E402
import deaf_mode as deaf  # noqa: E402
import guide_mode as guide  # noqa: E402
import vision  # noqa: E402

PERSON_HALF_W = guide.PERSON_W / 2


class GuideRoom(tb.Room):
    """Room, plus things the depth sense sees under (open_under: a table's top is above the camera, and
    between its legs the floor is clear), wider boxes for wide things, and the person on the handle."""

    SEE_M = 4.0  # the detector sees across this small room
    R = {"dining table": 0.5, "potted plant": 0.2}  # how far its edge is from its middle

    def __init__(self, *args, open_under=(), unnamed=(), pointed="", metric=False, **kw):
        self.metric = metric  # depth in metres, as the eyes service on the robot posts it (else Lab 5's rows)
        self.open_under = set(open_under)
        self.unnamed = set(unnamed)  # things only the depth sense sees: the detector has no name for them (a trash can)
        self.pointed = pointed  # the eyes' fix on this thing too (preferred): from afar only a point, no bottom edge
        self.trail: list[tuple[float, float]] = []
        super().__init__(*args, **kw)
        self.trail.append((self.x, self.y))

    def ray(self, bearing: float) -> float:
        """Room's ray, with each thing its own size (R) and things open underneath left out."""
        a = math.radians(self.heading - bearing)
        dx, dy = math.cos(a), math.sin(a)
        ts = [t for t in ((-self.x / dx) if dx else None, ((self.w - self.x) / dx) if dx else None,
                          (-self.y / dy) if dy else None, ((self.h - self.y) / dy) if dy else None) if t is not None and t > 0]
        for name, (tx, ty) in self.things.items():
            if name in self.open_under:
                continue
            r = self.R.get(name, self.THING_R)
            fx, fy = self.x - tx, self.y - ty
            b = 2 * (fx * dx + fy * dy)
            disc = b * b - 4 * (fx * fx + fy * fy - r * r)
            if disc >= 0 and (-b - math.sqrt(disc)) / 2 > 0:
                ts.append((-b - math.sqrt(disc)) / 2)
        return min(ts) if ts else 9.0

    def strips(self) -> dict:
        if not self.metric:
            return super().strips()
        return {n.replace("-", "_"): round(min(self.ray(b0 + (b1 - b0) * k / 4) for k in range(5)), 2)
                for n, b0, b1 in zip(vision.STRIPS, self.EDGES[:-1], self.EDGES[1:])}

    def sense(self) -> None:
        tb.depth(**self.strips())
        dets = []
        for name in self.things:
            if self.visible(name) and name not in self.unnamed:
                b, d = self.bearing_to(name)
                hgt = min(0.95, 0.2 / max(d, 0.05))
                u, v = tb.frame_point(b, tb.floor_lat(d))
                if name in self.R:  # as wide as it really looks from here: its edges' bearings
                    half = math.degrees(math.atan2(self.R[name], max(d, self.R[name] + 0.01)))
                    u0, _ = tb.frame_point(b - half, tb.floor_lat(d))
                    u1, _ = tb.frame_point(b + half, tb.floor_lat(d))
                    dets.append((name, [u0, min(0.99, v) - hgt, u1 - u0, hgt]))
                    continue
                dets.append((name, tb.box(u, hgt * 0.6, hgt, min(0.99, v))))
                if name == self.pointed:
                    blind.update_target(name, dets[-1][1], source="eyes", bottom_known=d <= 1.6)
        if dets:
            tb.see(*dets)
        else:
            vision.VISION.update(time=0.0, detections=[])

    def publish(self, topic, msg):
        super().publish(topic, msg)
        if topic == "/llm_cmd_vel" and math.hypot(self.x - self.trail[-1][0], self.y - self.trail[-1][1]) > 0.01:
            self.trail.append((self.x, self.y))

    def person_path(self) -> list[tuple[float, float]]:
        """Where the person's middle was: HANDLE_M back along Pupper's path, at every point of it."""
        out, back = [], [0.0]
        for (x0, y0), (x1, y1) in zip(self.trail, self.trail[1:]):
            back.append(back[-1] + math.hypot(x1 - x0, y1 - y0))
        j = 0
        for i, s in enumerate(back):
            while j < i and s - back[j + 1] >= guide.HANDLE_M:
                j += 1
            if s >= guide.HANDLE_M:
                out.append(self.trail[j])
        return out

    def clearance(self, name: str, path: list[tuple[float, float]], half_w: float) -> float:
        """The closest path (with half_w of body on each side) came to the edge of thing name."""
        tx, ty = self.things[name]
        r = self.R.get(name, self.THING_R)
        return min((math.hypot(x - tx, y - ty) - r - half_w for x, y in path), default=float("inf"))

    def gap(self, name: str) -> float:
        tx, ty = self.things[name]
        return math.hypot(self.x - tx, self.y - ty)


def fresh_rig():
    rig = tb.make_rig()
    guide.time = tb.Wall(rig.clock)
    tb.reset()
    guide.GUIDE.update(name="", speed_i=guide.DEFAULT_SPEED_I, stops=-1, phase="", dist_m=None, walked_m=0.0)
    deaf.clear_display()
    return rig


def said(before: int) -> list[str]:
    return [e["data"]["say"] for e in deaf.EVENTS.since(before) if e["kind"] == "nav_say"]


def guide_events(before: int) -> list[dict]:
    return [e for e in deaf.EVENTS.since(before) if e["kind"] == "guide"]


async def lead_tests() -> None:
    print("Guide mode: leading")

    rig = fresh_rig()
    room = GuideRoom(rig, 5.0, 4.0, 0.6, 2.0, 0.0, {"chair": (3.2, 2.0)})
    before = deaf.EVENTS.last_id
    res = await tb.call(rig, "guide", what="the chair")
    room.close()
    evs = guide_events(before)
    words = said(before)
    check("guide queues a lead and says what it will do", res.ok and "lead" in res.message
          and "stop" in res.message, res.message)
    check("... and arrives: a 'guide' event that it got there", bool(evs) and "arrived at the chair" in evs[-1]["text"],
          str([e["text"] for e in evs]))
    check("... stopping where Lab 5's follower stops (the box's bottom edge at its stop row), short of it",
          room.THING_R + 0.05 < room.gap("chair") < 0.45, f"{room.gap('chair'):.2f} m")
    check("... and says where it is from the person's side, in steps",
          any("We're at the chair" in w and "step" in w and "in front of you" in w for w in words), str(words))
    speeds = [m.linear.x for m in tt.walk_twists(rig) if m.linear.x > 0]
    check(f"... never faster than {max(guide.SPEED_LEVELS)} m/s",
          bool(speeds) and max(speeds) <= max(guide.SPEED_LEVELS) + 1e-9, f"max {max(speeds or [0]):.2f}")

    rig = fresh_rig()
    room = GuideRoom(rig, 5.0, 4.0, 2.5, 2.0, 0.0, {"chair": (0.8, 2.0)})  # behind it
    before = deaf.EVENTS.last_id
    res = await tb.call(rig, "guide", what="chair")
    room.close()
    words = said(before)
    evs = guide_events(before)
    check("a thing behind: it says it is turning to look first, then finds it and arrives",
          any("Turning to look around" in w for w in words) and bool(evs) and "arrived" in evs[-1]["text"],
          f"{words} / {[e['text'] for e in evs]}")
    turning = [abs(m.angular.z) for m in tt.walk_twists(rig) if abs(m.angular.z) > 1e-9]
    check(f"... turning slowly (at most {guide.TURN_DEG_S:g} deg/s) so the person can turn with it",
          bool(turning) and max(math.degrees(t) for t in turning) <= guide.TURN_DEG_S + 1e-6,
          f"max {max(math.degrees(t) for t in turning or [0]):.0f} deg/s")

    # The demo's room (2026-12-02): trash cans just right of the way, which the detector has no name for, and the
    # chair beyond them, which the eyes only point at from afar (no bottom edge: the depth strip there is the cans).
    rig = fresh_rig()
    room = GuideRoom(rig, 6.0, 4.0, 0.6, 2.0, 0.0, {"chair": (4.4, 2.0), "trash can": (2.4, 2.2)},
                     unnamed={"trash can"}, pointed="chair", metric=True)
    before, buzzed = deaf.EVENTS.last_id, len(guide.nav_agent.HAPTIC.sender.history)
    await tb.call(rig, "guide", what="the chair")
    room.close()
    evs = guide_events(before)
    words = said(before)
    cues = guide.nav_agent.HAPTIC.sender.history[buzzed:]
    check("trash cans in the way, the chair only pointed at from afar: it never 'arrives' at the cans, it goes"
          " around them and arrives at the chair", bool(evs) and "arrived" in evs[-1]["text"]
          and room.THING_R + 0.05 < room.gap("chair") < 0.45
          and room.clearance("trash can", room.person_path(), PERSON_HALF_W) > 0,
          f"{[e['text'] for e in evs]}, {room.gap('chair'):.2f} m from the chair")
    check("... telling the person on the way: something in the way, which way round, and how far to go",
          any("in the way" in w for w in words) and any("Keep going" in w for w in words), str(words))
    check("... and the leash: GO as they set off, ARRIVED at the chair", cues[:1] == ["go"] and cues[-1:] == ["arrived"],
          str(cues))

    rig = fresh_rig()
    room = GuideRoom(rig, 5.0, 4.0, 2.5, 2.0, 0.0, {"bottle": (4.5, 3.8)})
    before = deaf.EVENTS.last_id
    res = await tb.call(rig, "guide", what="the chair")
    room.close()
    evs = guide_events(before)
    check("not in the room: after a full circle it says so, and never walked off with the person",
          bool(evs) and "don't see the chair" in evs[-1]["text"] and room.walk_ticks == 0,
          f"{[e['text'] for e in evs]}, walk ticks {room.walk_ticks}")

    rig = fresh_rig()
    room = GuideRoom(rig, 6.0, 4.0, 0.6, 2.0, 0.0, {"chair": (4.4, 2.0), "potted plant": (2.4, 2.0)})
    before = deaf.EVENTS.last_id
    res = await tb.call(rig, "guide", what="the chair")
    room.close()
    evs = guide_events(before)
    words = said(before)
    pupper = room.clearance("potted plant", room.trail, 0.15)
    person = room.clearance("potted plant", room.person_path(), PERSON_HALF_W)
    check("a plant in the way: it goes around it, says so, and arrives",
          bool(evs) and "arrived" in evs[-1]["text"] and any("Going around" in w for w in words),
          f"{[e['text'] for e in evs]} / {words}")
    check("... with room for the person too: they pass the plant without touching it",
          pupper > 0.0 and person > 0.0, f"Pupper {pupper:.2f} m, person {person:.2f} m")

    rig = fresh_rig()
    room = GuideRoom(rig, 6.0, 5.0, 0.6, 2.5, 0.0, {"chair": (2.9, 1.4), "potted plant": (2.0, 2.2)})
    before = deaf.EVENTS.last_id
    await tb.call(rig, "guide", what="the chair")
    room.close()
    evs = guide_events(before)
    person = room.clearance("potted plant", room.person_path(), PERSON_HALF_W)
    check("a corner: around a plant, then off to the right; the person, cutting the corner a handle-length"
          " behind, still clears it by 10 cm (with a robot's clearance alone they brush it)",
          bool(evs) and "arrived" in evs[-1]["text"] and person >= 0.1,
          f"person {person:.2f} m; {[e['text'] for e in evs]}")
    words = said(before)
    check(f"... and no cue is said twice within {guide.REPEAT_S:g} s (no 'turning right' chatter)",
          len(words) <= 6, str(words))


async def overhang_tests() -> None:
    print("Guide mode: tables and chairs (things a person walks into above the floor)")
    rig = fresh_rig()
    room = GuideRoom(rig, 6.0, 5.0, 0.6, 2.5, 0.0, {"tv": (4.4, 2.5), "dining table": (2.6, 2.5)},
                     open_under={"dining table"})
    before = deaf.EVENTS.last_id
    res = await tb.call(rig, "guide", what="the tv")
    room.close()
    evs = guide_events(before)
    person = room.clearance("dining table", room.person_path(), PERSON_HALF_W)
    pupper = room.clearance("dining table", room.trail, 0.0)
    check("a table between it and the tv, clear floor under it: Pupper never leads the person into it",
          person > 0.0 and pupper > 0.0, f"Pupper {pupper:.2f} m, person {person:.2f} m from its edge; "
          f"{[e['text'] for e in evs]}")
    check("... and still gets there, or says why it stopped", bool(evs), str(evs))

    b = tb.box(0.5, 0.5, 0.3, 0.85)
    tb.see(("dining table", b))
    tb.depth()
    check("the supervisor: a close table straight ahead blocks a step forward",
          "table" in (guide.blocked_ahead("tv") or ""), str(guide.blocked_ahead("tv")))
    check("... but not when the table is where we're going", guide.blocked_ahead("table") is None,
          str(guide.blocked_ahead("table")))
    r = guide.guide_ranges("tv", 0.0, None)
    check("... and the planner closes every direction across its width", r is not None and r[0.0] <= guide.BLOCKED_M,
          str(r))


async def control_tests() -> None:
    print("Guide mode: controls and refusals")
    rig = fresh_rig()
    res = await tb.call(rig, "guiding", action="slower")
    check("slower: one level down", res.ok and f"{guide.SPEED_LEVELS[0]:g} m/s" in res.message, res.message)
    res = await tb.call(rig, "guiding", action="slower")
    check("... and says so at the slowest, with the levels", not res.ok and "levels" in res.message,
          res.message)
    res = await tb.call(rig, "guiding", action="status")
    check("status when not leading", res.ok and "not leading" in res.message, res.message)
    res = await tb.call(rig, "guiding", action="jump")
    check("an unknown action lists the choices", not res.ok and "slower" in res.message
          and "stop" in res.message, res.message)
    vision.POSTERS.clear()
    res = await tb.call(rig, "guide", what="the chair")
    check("refuses without the eyes service, and says why", not res.ok and "eyes" in res.message,
          res.message)
    res = await tb.call(rig, "guide", what="   ")
    check("refuses an empty destination, with an example", not res.ok and "guide(what=" in res.message,
          res.message)
    names = [d["name"] for d in tools.declarations(rig.ts)]
    res = await tb.call(rig, "leash", cue="go")
    check("leash: with the leash turned off (the tests), it says nothing buzzed, and records the cue",
          not res.ok and "off" in res.message and guide.nav_agent.HAPTIC.sender.history[-1:] == ["go"], res.message)
    res = await tb.call(rig, "leash", cue="wiggle")
    check("... and an unknown buzz is refused, with the choices", not res.ok and "arrived" in res.message, res.message)
    check("Gemini gets guide, guiding and leash", "guide" in names and "guiding" in names and "leash" in names,
          str(names))


GROUPS = {"lead": lead_tests, "overhang": overhang_tests, "controls": control_tests}


def main(groups: list[str]) -> None:
    for name in groups or GROUPS:
        if name not in GROUPS:
            sys.exit(f"unknown guide mode test group {name!r}; choose from {list(GROUPS)}")
        asyncio.run(GROUPS[name]())
        print()
    if tt.FAIL:
        print(f"{tt.FAIL} check(s) failed, {tt.PASS} passed.")
        raise SystemExit(1)
    print(f"All {tt.PASS} guide mode checks passed.")


if __name__ == "__main__":
    main(sys.argv[1:])
