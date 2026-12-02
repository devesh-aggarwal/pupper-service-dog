# main.py — MicroPython version, runs on the mini computer (#1, Feather RP2040 ThinkInk).
#
# Why MicroPython instead of CircuitPython: the buzzer (Modulino Vibro) has no "pull-up"
# resistors, and CircuitPython refuses to talk without them. MicroPython turns on the
# chip's own built-in pull-ups, so it works with no extra parts. (Arduino's own Modulino
# library is MicroPython too.)
#
# What it does: waits for one-word commands over USB ("left", "right", "stop", ...)
# and plays the matching buzz on the buzzer.

import sys
import time
import struct
import select
from machine import I2C, Pin

# ---------- Buzzer connection ----------

VIBRO_ADDRESS = 0x38                                  # Modulino Vibro
FREQ = 1000                                           # motor drive frequency (Arduino's default)
i2c = I2C(1, sda=Pin(2), scl=Pin(3), freq=100_000)    # the STEMMA QT plug on the Feather


def _send(freq, length_ms, power):
    """One command to the buzzer: 12 bytes = frequency, length, power."""
    i2c.writeto(VIBRO_ADDRESS, struct.pack("<III", freq, length_ms, power))


def buzz(length_ms, power=50, freq=None):
    _send(freq or FREQ, length_ms, power)


def buzz_off():
    _send(0, 0, 0)


# ---------- Buzz patterns ----------
# Each step is (buzz_ms, power, pause_ms).
# Taps are 150 ms: the motor needs time to spin up, so very short taps feel weak or get missed.
# Inspired by Apple Watch walking directions:
#   right = steady taps, left = taps in pairs. Taps mean "turn". One long buzz means "stop".

POWER = 100   # tuned by feel: weaker levels felt inconsistent. Rhythm carries the meaning, not strength.

TAP = 150

PATTERNS = {
    # Turn right: 6 steady taps
    "right":     [(TAP, POWER, 120)] * 5 + [(TAP, POWER, 0)],
    # Turn left: 3 pairs of taps (tap-tap ... tap-tap ... tap-tap)
    "left":      [(TAP, POWER, 120), (TAP, POWER, 450)] * 2 + [(TAP, POWER, 120), (TAP, POWER, 0)],
    # Stop now: one long buzz
    "stop":      [(900, POWER, 0)],
    # Arrived: two slow buzzes
    "arrived":   [(450, POWER, 300), (450, POWER, 0)],
    # Got it: one short tap
    "ok":        [(200, POWER, 0)],
}


def test():
    """Feel-test: 1-second buzzes at rising power, then different drive frequencies."""
    for power in (40, 55, 75, 100, 150, 255):
        print("power", power, "...")
        buzz(1000, power)
        time.sleep_ms(1000)
        buzz_off()
        time.sleep_ms(700)
    for freq in (200, 20000):
        print("frequency", freq, "at power 75 ...")
        buzz(1000, 75, freq)
        time.sleep_ms(1000)
        buzz_off()
        time.sleep_ms(700)
    print("test done")


def play(name):
    if name == "test":
        test()
        return
    steps = PATTERNS.get(name)
    if steps is None:
        print("unknown command:", name, "| try:", ", ".join(PATTERNS))
        return
    for length_ms, power, pause_ms in steps:
        buzz(length_ms, power)
        time.sleep_ms(length_ms)
        buzz_off()
        if pause_ms:
            time.sleep_ms(pause_ms)
    print("buzzed:", name)


# ---------- Startup check ----------

found = i2c.scan()
if VIBRO_ADDRESS in found:
    print("Buzzer found. Ready.")
    buzz_off()
    play("ok")
else:
    print("Buzzer NOT found. Check the short cable. Devices seen:", [hex(a) for a in found])

# ---------- Main loop: wait for commands ----------

poll = select.poll()
poll.register(sys.stdin, select.POLLIN)

while True:
    if poll.poll(10):
        command = sys.stdin.readline().strip().lower()
        if command:
            try:
                play(command)
            except OSError as e:
                print("buzzer error:", e, "- check the short cable")
