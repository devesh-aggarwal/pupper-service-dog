#!/usr/bin/env python3
"""Desk tests for room memory (lab/room_memory.py) and the dead reckoning it remembers by (robot_api's odom).

    python3 lab/test.py memory     # just these
    python3 lab/test.py            # everything

They run in blind mode's simulated room (robot/test_blind_mode.py's Room: walls, things, the depth strips by ray
casting, the detector's boxes), with a thing the detector has no name for (keys), which a fake Gemma names
through the eyes service's /inventory.
"""

from __future__ import annotations

import asyncio
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_blind_mode as tb  # noqa: E402  the fake robot, lab/ loaded, the room and the fake camera
import test_tools as tt  # noqa: E402
from test_tools import check  # noqa: E402

import blind_mode as blind  # noqa: E402
import room_memory as mem  # noqa: E402
import vision  # noqa: E402


class MemoryRoom(tb.Room):
    """Room, where some things only Gemma can name (unnamed: the detector has no class for them)."""

    def __init__(self, *args, unnamed=(), **kw):
        self.unnamed = set(unnamed)
        super().__init__(*args, **kw)

    def sense(self) -> None:
        tb.depth(**self.strips())
        dets = []
        for name in self.things:
            if self.visible(name) and name not in self.unnamed:
                b, d = self.bearing_to(name)
                hgt = min(0.95, 0.2 / max(d, 0.05))
                u, v = tb.frame_point(b, tb.floor_lat(d))
                dets.append((name, tb.box(u, hgt * 0.6, hgt, min(0.99, v))))
        if dets:
            tb.see(*dets)
        else:
            vision.VISION.update(time=0.0, detections=[])

    def gemma(self, on: str = "on the desk", fail: bool = False):
        """A fake eyes service: /inventory names the unnamed things in view (with where their base is)."""
        asked = []

        def ask(url, path, payload, timeout=0):
            asked.append(path)
            if path != "/inventory":
                return {"found": False, "source": "gemma"}
            if fail:
                raise OSError("the API is down")
            out = []
            for name in self.unnamed:
                if self.visible(name):
                    b, d = self.bearing_to(name)
                    u, v = tb.frame_point(b, tb.floor_lat(d))
                    out.append({"name": name, "box": [u - 0.03, v - 0.06, 0.06, 0.06], "bottom_known": True, "on": on})
            return {"objects": out}

        return ask, asked

    def in_odom(self, x0: float, y0: float, name: str) -> tuple[float, float]:
        """A thing's position in the odometry's frame (the room's, from where the robot started, facing +x)."""
        tx, ty = self.things[name]
        return tx - x0, ty - y0


def reset() -> None:
    tb.reset()
    mem.THINGS.clear()
    mem.LOOKED.update(at=0.0, running=False)


async def odometry_tests() -> None:
    print("Room memory A: dead reckoning (robot_api's odom)")
    rig = tb.make_rig()
    reset()
    room = MemoryRoom(rig, 8.0, 6.0, 2.0, 3.0, 0.0, {})
    await tb.call(rig, "move", direction="forward", duration=2.5)
    await tb.call(rig, "turn", direction="left", angle=90)
    await tb.call(rig, "move", direction="forward", duration=2.5)
    o = rig.ts.odom
    ox, oy = room.x - 2.0, room.y - 3.0
    check("forward 1 m, left 90, forward 1 m: the odometry follows the robot (within 10 cm and 5 degrees)",
          math.hypot(o["x"] - ox, o["y"] - oy) < 0.1 and abs(((o["heading"] - room.heading) + 180) % 360 - 180) < 5,
          f"odom ({o['x']:.2f}, {o['y']:.2f}, {o['heading']:.0f}) vs room ({ox:.2f}, {oy:.2f}, {room.heading:.0f})")
    room.close()
    # Follow mode and the gamepad drive the legs through cmd_vel_mux, not send_speed: what the mux sends (/cmd_vel)
    # counts, and then the speeds sent here aren't counted twice.
    import robot_api

    o = rig.ts.odom
    x0, y0 = o["x"], o["y"]
    cb = tt.ROBOT.subs["/cmd_vel"][0]
    t = robot_api.Twist()
    t.linear.x = 0.5
    for _ in range(41):  # 2 s of the person follower walking at 0.5 m/s
        cb(t)
        rig.clock.now += 0.05
        rig.ts.send_speed(0.0, 0.0, 0.0)  # Gemini's tools idle meanwhile: not counted over the follower's
    check("follow mode's walking (/cmd_vel) counts: 2 s at 0.5 m/s is 1 m", abs(math.hypot(o["x"] - x0, o["y"] - y0) - 1.0) < 0.06,
          f"{math.hypot(o['x'] - x0, o['y'] - y0):.2f} m")
    rig.close()


async def look_tests() -> None:
    print("Room memory B: look around (the detector and Gemma), where is, take me to")
    rig = tb.make_rig()
    mem.time = tb.blind.time  # the rig's clock, as blind mode's (seen ages count on it)
    reset()
    x0, y0 = 3.0, 2.5
    room = MemoryRoom(rig, 6.0, 5.0, x0, y0, 0.0, {"cup": (4.6, 3.4), "keys": (2.0, 1.4), "couch": (1.6, 1.9)},
                      unnamed=("keys",))
    room.SEE_M = 2.5
    ask, asked = room.gemma()
    vision.ask_eyes = ask
    res = await tb.call(rig, "where_is", what="my keys")
    check("before looking: where_is says it hasn't seen them, and offers to look around",
          res.ok and "haven't seen" in res.message and "look_around" in res.message, res.message)
    before = tb.deaf.EVENTS.last_id
    res = await tb.call(rig, "look_around")
    check("look_around is accepted and says it turns a full circle", res.ok and "full circle" in res.message, res.message)
    names = sorted({t["name"] for t in mem.THINGS})
    check("... it remembers the cup and the couch (the detector) and the keys (Gemma)", names == ["couch", "cup", "keys"], str(names))
    check("... asking Gemma at each of the 8 stops", asked.count("/inventory") == mem.LOOK_STEPS, str(asked))
    check("... and turned all the way round (back where it started, within 10 degrees)",
          abs(((room.heading + mem.LOOK_STEP_DEG) % 360.0 + 180) % 360 - 180) < 10 or abs((room.heading % 360) - 315) < 10,
          f"heading {room.heading:.0f}")
    errs = {}
    for t in mem.THINGS:
        tx, ty = room.in_odom(x0, y0, t["name"])
        errs[t["name"]] = round(math.hypot(t["x"] - tx, t["y"] - ty), 2)
    check("... each where it really is, within 40 cm", all(e < 0.4 for e in errs.values()), str(errs))
    check("... one of each, however many times it was seen (no duplicates)",
          len(mem.THINGS) == 3 and all(t["count"] >= 1 for t in mem.THINGS), str([(t["name"], t["count"]) for t in mem.THINGS]))
    told = [e for e in tb.events_since(before) if e["kind"] == "memory"]
    check("... and Gemini is told what it saw", told and "keys" in told[-1]["for_gemini"] and "cup" in told[-1]["for_gemini"],
          str(told[-1:]))

    # Walk away, then ask: the answer is from where Pupper stands now
    await tb.call(rig, "turn", direction="right", angle=90)
    await tb.call(rig, "move", direction="forward", duration=2.0)
    res = await tb.call(rig, "where_is", what="where are my keys")
    check("where_is: the keys, with what Gemma said they are on, and when", res.ok and "keys on the desk" in res.message
          and ("ago" in res.message or "just now" in res.message), res.message)
    t = mem.matching("keys")[0]
    words, d, b = mem.where_words(rig.ts, t)
    tb_, td = room.bearing_to("keys")
    check("... from where it stands now: the distance within 0.4 m, the direction within 20 degrees",
          abs(d - td) < 0.4 and abs(((b - tb_) + 180) % 360 - 180) < 20, f"{words}: {d:.2f} m {b:+.0f} vs {td:.2f} m {tb_:+.0f}")
    res = await tb.call(rig, "where_is", what="my mug")
    check("'my mug' is the cup (the detector's synonyms)", res.ok and "the cup" in res.message, res.message)
    res = await tb.call(rig, "where_is", what="the cup")
    check("... and a cup near the couch says so only if the couch is near it (it isn't here)", "by the couch" not in res.message,
          res.message)
    res = await tb.call(rig, "where_is", what="keys")
    check("the keys are by the couch too, but Gemma's 'on the desk' is what it says", "on the desk" in res.message, res.message)
    res = await tb.call(rig, "where_is", what="everything")
    check("where_is everything: all three, with distances", res.ok and all(n in res.message for n in ("cup", "keys", "couch"))
          and "m " in res.message, res.message)
    res = await tb.call(rig, "where_is", what="my glasses")
    check("something it never saw: says so, lists what it did see, offers look_around and find",
          "haven't seen any glasses" in res.message and "keys" in res.message and "find" in res.message, res.message)

    # Take me to the cup: turn toward it, walk most of the way, then find walks up and beeps
    res = await tb.call(rig, "take_me_to", what="my cup")
    _, d_end = room.bearing_to("cup")
    check("take_me_to: accepted, says where it saw it and that it will beep", res.ok and "beep" in res.message, res.message)
    check("... and ends at the cup (find's walk-up, within 0.8 m), beeping once there", d_end < 0.8
          and any("beeped once" in o for o in rig.outcomes()),
          f"{d_end:.2f} m; beeping {blind.beaconing()}; {rig.outcomes()[-3:]}")
    check("... never close to a wall", room.min_wall > 0.15, f"{room.min_wall:.2f} m")
    blind.stop_beacon()
    res = await tb.call(rig, "take_me_to", what="keys", lead=True)
    check("take_me_to with lead=true: hands over to guide (the person on the handle)", "leading you there" in res.message,
          res.message)
    await rig.settle()
    res = await tb.call(rig, "take_me_to", what="the piano")
    check("take_me_to something it never saw: refused, offers look_around and find",
          not res.ok and "look_around" in res.message and "find" in res.message, res.message)
    room.close()
    rig.close()


async def rule_tests() -> None:
    print("Room memory C: what it remembers, and what not")
    rig = tb.make_rig()
    reset()
    room = MemoryRoom(rig, 6.0, 5.0, 3.0, 2.5, 0.0, {"cup": (4.5, 2.5), "person": (3.0, 4.0)})
    n = mem.remember_detections(rig.ts)
    check("a person in view is never remembered (people move); the cup is", n == 1 and [t["name"] for t in mem.THINGS] == ["cup"],
          str([t["name"] for t in mem.THINGS]))
    mem.remember_detections(rig.ts)
    check("the same cup seen again is one cup, seen twice", len(mem.THINGS) == 1 and mem.THINGS[0]["count"] == 2)
    rig.ts.odom["wz"] = 60.0
    check("while turning fast nothing is remembered (the box's direction is blurred)", mem.remember_detections(rig.ts) == 0)
    rig.ts.odom["wz"] = 0.0
    mem.remember(rig.ts, "cup", 90.0, 1.0, source="detector")  # 1 m to the right: 1.8 m from the first, another cup
    check("a cup somewhere else is a second cup", sum(t["name"] == "cup" for t in mem.THINGS) == 2)
    for k in range(5):
        mem.remember(rig.ts, "cup", -90.0 + 20 * k, 2.0 + k, source="detector", now=1000.0 + k)
    check(f"at most {mem.KEEP_PER_NAME} of one kind, the newest", sum(t["name"] == "cup" for t in mem.THINGS) == mem.KEEP_PER_NAME)
    mem.THINGS.clear()
    t = mem.remember(rig.ts, "wallet", 30.0, None, source="gemma")
    check("a thing with no distance is remembered roughly, and where_is says so",
          t["rough"] and "roughly" in mem.where_is(rig.ts, "wallet").message, mem.where_is(rig.ts, "wallet").message)
    ask, _ = room.gemma(fail=True)
    vision.ask_eyes = ask
    check("Gemma failing: nothing from it, no crash", await mem.remember_gemma(rig.ts) == 0)
    res = await tb.call(rig, "where_is", what="")
    check("where_is with nothing: refused with an example", not res.ok and "e.g." in res.message, res.message)
    room.close()
    rig.close()


GROUPS = {"odometry": odometry_tests, "look": look_tests, "rules": rule_tests}


def main(groups: list[str]) -> None:
    for name in groups or GROUPS:
        if name not in GROUPS:
            sys.exit(f"unknown room memory test group {name!r}; choose from {list(GROUPS)}")
        asyncio.run(GROUPS[name]())
        print()
    if tt.FAIL:
        print(f"{tt.FAIL} check(s) failed, {tt.PASS} passed.")
        raise SystemExit(1)
    print(f"All {tt.PASS} room memory checks passed.")


if __name__ == "__main__":
    main(sys.argv[1:])
