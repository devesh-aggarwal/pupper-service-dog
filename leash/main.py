# main.py: Pupper's haptic leash. MicroPython, on the Feather RP2040 ThinkInk in the leash handle.
#
# Why MicroPython instead of CircuitPython: the buzzer (Modulino Vibro) has no "pull-up"
# resistors, and CircuitPython refuses to talk without them. MicroPython turns on the
# chip's own built-in pull-ups, so it works with no extra parts.
#
# What it does: waits for one-line commands over USB serial (from the Pi: lab/haptic_leash.py),
# answers at once ("OK RIGHT", or "ERR ..."), and plays the matching buzz. A new command cuts off
# the one playing, so STOP never waits behind a turn. A short buzz at power-on says it's alive.
#
#   RIGHT  LEFT  STOP  GO  ARRIVED   the navigation cues
#   PING                             answers "OK PING", no buzz (the Pi uses it to find the leash)
#   TEST                             the feel-test: rising power, then other drive frequencies
#
# Upload with: python3 leash/deploy.py   (it backs up the Feather's current main.py first)

import sys
import time
import struct
import select
from machine import I2C, Pin

# ---------- Buzzer connection ----------

VIBRO_ADDRESS = 0x38                                  # Modulino Vibro
FREQ = 1000                                           # motor drive frequency (Arduino's default)
i2c = I2C(1, sda=Pin(2), scl=Pin(3), freq=100_000)    # the STEMMA QT plug on the Feather

# ---------- The patterns: every timing is here ----------
# Each step is (buzz_ms, pause_ms). Chosen by feel, holding the handle (2026-12-02):
#  - the motor keeps spinning a moment after "off": taps 120 ms apart blur together, 200 ms apart don't
#  - power 100 is the Vibro's maximum (255 felt weaker); a longer buzz is what feels stronger
#  - turns are short taps (right steady, left in pairs, like Apple Watch walking directions),
#    STOP is the only unbroken long buzz, GO is a fast flutter (its opposite), ARRIVED is slow pulses

POWER = 100

PATTERNS = {
    # Turn right: 6 steady taps                                          1.9 s
    "right":   [(150, 200)] * 5 + [(150, 0)],
    # Turn left: 3 tight pairs, "bum-bum ... bum-bum ... bum-bum"         2.3 s
    "left":    [(150, 100), (150, 550)] * 2 + [(150, 100), (150, 0)],
    # Stop (a road, something in the way): one long unbroken buzz         2.0 s
    "stop":    [(2000, 0)],
    # Go (the road is clear, the way is open): a fast flutter of 10 taps  1.7 s
    "go":      [(100, 80)] * 9 + [(100, 0)],
    # Arrived: 3 slow medium pulses                                       1.8 s
    "arrived": [(400, 300)] * 2 + [(400, 0)],
    # Power-on: one short tap ("I'm alive")
    "hello":   [(200, 0)],
}

COMMANDS = ("right", "left", "stop", "go", "arrived")


def _send(freq, length_ms, power):
    """One command to the buzzer: 12 bytes = frequency, length, power. Tried up to 3 times; False if it
    never took (a loose cable): a glitch must not swallow a cue."""
    data = struct.pack("<III", freq, length_ms, power)
    for _ in range(3):
        try:
            if i2c.writeto(VIBRO_ADDRESS, data) == len(data):
                return True
        except OSError:
            pass
        time.sleep_ms(2)
    return False


def buzz_off():
    return _send(0, 0, 0)


# ---------- The player: plays one pattern in the background, so commands are read meanwhile ----------

steps = []      # the pattern playing ([] when quiet)
k = 0           # which step of it
buzzing = False
until = 0       # when this part (buzz or pause) ends, in ticks_ms


def _begin_step():
    global buzzing, until
    ms = steps[k][0]
    buzzing = True
    until = time.ticks_add(time.ticks_ms(), ms)
    return _send(FREQ, ms, POWER)


def start(name):
    """Start a pattern now, cutting off any other. False if the buzzer didn't take the command."""
    global steps, k
    buzz_off()
    steps, k = PATTERNS[name], 0
    return _begin_step()


def tick():
    global steps, k, buzzing, until
    if not steps or time.ticks_diff(time.ticks_ms(), until) < 0:
        return
    if buzzing:
        buzz_off()
        buzzing = False
        pause = steps[k][1]
        if pause:
            until = time.ticks_add(time.ticks_ms(), pause)
            return
    k += 1
    if k >= len(steps):
        steps = []
        return
    _begin_step()


def test():
    """Feel-test: 1-second buzzes at rising power, then different drive frequencies."""
    for power in (40, 55, 75, 100, 150, 255):
        print("power", power, "...")
        _send(FREQ, 1000, power)
        time.sleep_ms(1000)
        buzz_off()
        time.sleep_ms(700)
    for freq in (200, 20000):
        print("frequency", freq, "at power 75 ...")
        _send(freq, 1000, 75)
        time.sleep_ms(1000)
        buzz_off()
        time.sleep_ms(700)
    print("test done")


def handle(line):
    """One command line -> the one-line answer."""
    cmd = line.strip().lower()
    if cmd == "ping":
        return "OK PING"
    if cmd == "test":
        print("OK TEST")
        test()
        return "OK TEST DONE"
    if cmd in COMMANDS:
        if start(cmd):
            return "OK " + cmd.upper()
        return "ERR the buzzer didn't answer: check the short cable from the Feather to the buzzer"
    return "ERR unknown command '" + line.strip() + "'; try: " + ", ".join(c.upper() for c in COMMANDS) + ", PING, TEST"


# ---------- Startup check ----------

found = i2c.scan()
if VIBRO_ADDRESS in found:
    print("Buzzer found. Ready.")
    start("hello")
else:
    print("Buzzer NOT found. Check the short cable. Devices seen:", [hex(a) for a in found])

# ---------- Main loop: read commands a character at a time (never blocks the player) ----------

poll = select.poll()
poll.register(sys.stdin, select.POLLIN)
line = ""

while True:
    tick()
    while poll.poll(0):
        ch = sys.stdin.read(1)
        if ch in ("\n", "\r"):
            if line.strip():
                print(handle(line))
            line = ""
        elif len(line) < 64:
            line += ch
    time.sleep_ms(2)
