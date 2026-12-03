"""The haptic leash: navigation cues the person feels in the leash handle, so Pupper needn't talk all the time.

The handle holds a Feather RP2040 (MicroPython, ``leash/main.py``) wired to a vibration buzzer; a USB-C cable
up the leash carries power and serial. The Pi sends one word per line, and the Feather answers at once
("OK RIGHT" or "ERR ...") and plays the pattern (a new one cuts off the one playing, so the Pi waits for each):

    RIGHT    6 steady taps            the route turns right here
    LEFT     3 tight pairs of taps    the route turns left here
    STOP     one long unbroken buzz   wait: a road to cross, or something in the way
    GO       a fast flutter           the road is clear / the way is open again
    ARRIVED  3 slow pulses            we're there

    HapticLeash().right()                 # one cue, waiting for the Feather's answer (raises LeashError)
    python3 lab/haptic_leash.py right     # the same from a shell (also: left stop go arrived ping find)

Navigation uses ``NavHaptics`` (``nav_agent.HAPTIC``): it decides when a cue is due and sends it from a
background thread, so walking never waits on USB, and a leash that isn't plugged in is only logged.
PUPPER_LEASH=off turns the leash off (the tests do); PUPPER_LEASH=/dev/ttyACM1 picks the port.
Nothing here moves the robot.
"""

from __future__ import annotations

import logging
import os
import re
import sys
import threading
import time

log = logging.getLogger("haptic_leash")

CUES = ("right", "left", "stop", "go", "arrived")
ADAFRUIT_VID = 0x239A  # the Feather's USB vendor id (any board it might be is confirmed by PING)
REPLY_S = 1.0  # the Feather answers within this (it answers before playing)
RETRY_FIND_S = 10.0  # no leash: look for it again at most this often
OBSTACLE_STOP_S = 1.0  # something in the way this long: STOP (a passer-by in a tick is not worth a buzz)
OBSTACLE_GO_S = 1.0  # ... then walking with the way open this long: GO
# How long each pattern plays (leash/main.py's PATTERNS, added up): the next cue waits for it, so none is cut off
# (LEFT and STOP come together at a road: STOP alone was felt).
PATTERN_S = {"right": 1.9, "left": 2.3, "stop": 2.0, "go": 1.72, "arrived": 1.8}
GAP_S = 0.3  # quiet between two patterns, so they don't run together


class LeashError(Exception):
    """The leash isn't there, or didn't take the cue (the message says which)."""


def candidate_ports() -> list[str]:
    from serial.tools import list_ports
    return [p.device for p in sorted(list_ports.comports(), key=lambda p: p.device) if p.vid == ADAFRUIT_VID]


class HapticLeash:
    """The leash on a serial port: found by itself (an Adafruit board that answers PING), opened for each
    cue and closed again, so a test from the shell works while the robot server runs."""

    def __init__(self, port: str | None = None) -> None:
        self.port = port

    def find(self) -> str:
        """The leash's port: the first Adafruit board that answers PING."""
        tried = []
        for dev in candidate_ports():
            try:
                if self._ask(dev, "PING") == "OK PING":
                    return dev
                tried.append(f"{dev} (didn't answer PING)")
            except Exception as e:  # busy, unplugged meanwhile, ...: try the next
                tried.append(f"{dev} ({e})")
        raise LeashError("no leash found" + (f": tried {', '.join(tried)}" if tried else
                                             ": no Adafruit board on USB; is the leash cable plugged into the Pi?"))

    @staticmethod
    def _ask(dev: str, cmd: str) -> str:
        import serial
        with serial.Serial(dev, 115200, timeout=0.1, write_timeout=REPLY_S) as s:
            s.reset_input_buffer()
            s.write(cmd.encode() + b"\n")
            end = time.monotonic() + REPLY_S
            buf = b""
            while time.monotonic() < end:
                buf += s.read(256)
                for line in buf.decode(errors="replace").splitlines():
                    if line.startswith(("OK", "ERR")):  # skip anything else (a boot message)
                        return line.strip()
        raise LeashError(f"no answer from {dev} within {REPLY_S:g} s")

    def send(self, cmd: str) -> str:
        """Send one command; the Feather's "OK ..." answer. LeashError: no leash, or it answered ERR."""
        env = os.environ.get("PUPPER_LEASH", "")
        port = self.port = self.port or (env if env.startswith("/dev/") else None) or self.find()
        try:
            reply = self._ask(port, cmd)
        except LeashError:
            raise
        except Exception as e:  # unplugged and back as another port: look again once
            self.port = None
            try:
                port = self.port = self.find()
            except LeashError:
                raise LeashError(f"the leash on {port} went away ({e})") from None
            reply = self._ask(port, cmd)
        if not reply.startswith("OK"):
            raise LeashError(reply)
        return reply

    def ping(self) -> str:
        return self.send("PING")

    def right(self) -> str:
        return self.send("RIGHT")

    def left(self) -> str:
        return self.send("LEFT")

    def stop(self) -> str:
        return self.send("STOP")

    def go(self) -> str:
        return self.send("GO")

    def arrived(self) -> str:
        return self.send("ARRIVED")


class Sender:
    """Cues to the leash from a background thread, in order, each once the one before has finished playing,
    except that STOP drops a GO still waiting (it is no longer true). A turn waiting is kept: at a road LEFT
    and STOP come together, and the person feels LEFT, then STOP. ``history`` is every cue asked
    for, sent or not (the tests read it)."""

    def __init__(self, leash: HapticLeash | None = None) -> None:
        self.leash = leash or HapticLeash()
        self.on = os.environ.get("PUPPER_LEASH", "auto").lower() != "off"
        self.history: list[str] = []
        self.pending: list[str] = []
        self.cv = threading.Condition()
        self.thread: threading.Thread | None = None
        self.missing_since = None  # when the leash was last found missing (logged once, looked for again later)
        self.lengths = PATTERN_S
        self.busy_until = 0.0  # when the pattern playing ends (time.monotonic)

    def cue(self, name: str) -> None:
        self.history.append(name)
        if not self.on:
            return
        with self.cv:
            if name == "stop":
                self.pending = [p for p in self.pending if p != "go"]
            self.pending.append(name)
            self.cv.notify()
            if self.thread is None:
                self.thread = threading.Thread(target=self._run, name="haptic-leash", daemon=True)
                self.thread.start()

    def _run(self) -> None:
        while True:
            with self.cv:
                while not self.pending or time.monotonic() < self.busy_until:
                    # Waiting here, not after popping: a STOP that comes meanwhile still drops what waits.
                    self.cv.wait(None if not self.pending else self.busy_until - time.monotonic())
                name = self.pending.pop(0)
            if self.missing_since is not None and time.monotonic() - self.missing_since < RETRY_FIND_S:
                continue  # no leash a moment ago: don't search the USB ports for every cue
            try:
                reply = self.leash.send(name.upper())
                log.info("haptic leash: %s (%s on %s)", name.upper(), reply, self.leash.port)  # felt, or at least sent
                self.busy_until = time.monotonic() + self.lengths.get(name, 0.0) + GAP_S
                if self.missing_since is not None:
                    log.info("haptic leash is back")
                self.missing_since = None
            except Exception as e:
                if self.missing_since is None:
                    log.warning("haptic leash: %s cue not felt: %s", name, e)
                self.missing_since = time.monotonic()


def turn_side(step: dict) -> str | None:
    """'left' or 'right' for a step that starts with a turn (Google's maneuver, else its words), None for
    straight on."""
    m = step.get("maneuver") or ""
    if m in ("STRAIGHT", "NAME_CHANGE", "MERGE", "DEPART"):
        return None
    if m.endswith("_LEFT"):
        return "left"
    if m.endswith("_RIGHT"):
        return "right"
    w = re.search(r"\b(?:turn|bear|keep|slight|sharp)\s+(?:slightly\s+|sharp\s+)?(left|right)\b",
                  step.get("instruction", ""), re.I)
    return w.group(1).lower() if w else None


class NavHaptics:
    """When navigation's cues are due. One per route (reset() at a new one):
    turn(step): RIGHT or LEFT once per step, as Pupper takes the turn.
    road_wait() / road_clear(): STOP as it stops at a road to check for traffic, GO once it saw it clear (not
        when the person gave the go-ahead: that was their call, and they know).
    obstacle(blocked, moving, now): every walking tick: STOP once Pupper has stood OBSTACLE_STOP_S because of
        something in the way (counting the time it turns in place to find a way around), GO once it has walked
        with the way open OBSTACLE_GO_S after that.
    arrived(): ARRIVED, once."""

    def __init__(self, sender: Sender | None = None) -> None:
        self.sender = sender or Sender()
        self.reset()

    def reset(self) -> None:
        self.turned: set[int] = set()
        self.done_arriving = False
        self.held: str | None = None  # why the person was told STOP: "road", "obstacle" or None
        self.blocked_since: float | None = None
        self.open_since: float | None = None

    def turn(self, step: dict) -> None:
        side = turn_side(step)
        if side and id(step) not in self.turned:
            self.turned.add(id(step))
            self.sender.cue(side)

    def road_wait(self) -> None:
        self.held = "road"
        self.blocked_since = self.open_since = None
        self.sender.cue("stop")

    def road_clear(self) -> None:
        self.held = None
        self.sender.cue("go")

    def obstacle(self, blocked: bool, moving: bool, now: float) -> None:
        if blocked or (not moving and self.blocked_since is not None):
            # Held by something in the way, or still standing since (turning in place to find a way around it
            # opens the view ahead, but the person still has to wait): the clock to STOP keeps running.
            self.open_since = None
            if self.blocked_since is None:
                self.blocked_since = now
            if self.held is None and now - self.blocked_since >= OBSTACLE_STOP_S:
                self.held = "obstacle"
                self.sender.cue("stop")
            return
        self.blocked_since = None
        if not moving:
            self.open_since = None
            return
        if self.held == "road":  # walking on after the person's own go-ahead at a road: nothing to say
            self.held = None
        elif self.held == "obstacle":
            if self.open_since is None:
                self.open_since = now
            if now - self.open_since >= OBSTACLE_GO_S:
                self.held = self.open_since = None
                self.sender.cue("go")

    def arrived(self) -> None:
        if not self.done_arriving:
            self.done_arriving = True
            self.held = None
            self.sender.cue("arrived")


def main(argv: list[str]) -> int:
    usage = "usage: python3 lab/haptic_leash.py right|left|stop|go|arrived|ping|find ... [--port /dev/ttyACM0]"
    port = None
    if "--port" in argv:
        k = argv.index("--port")
        port = argv[k + 1] if k + 1 < len(argv) else None
        argv = argv[:k] + argv[k + 2:]
    if not argv or any(a.lower() not in CUES + ("ping", "find") for a in argv):
        print(usage)
        return 2
    leash = HapticLeash(port)
    try:
        for n, a in enumerate(a.lower() for a in argv):
            if a == "find":
                print("leash on", leash.find())
                continue
            if n:
                time.sleep(3.0)  # one pattern at a time: a new one cuts off the one playing
            print(getattr(leash, a)())
    except LeashError as e:
        print("leash:", e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
