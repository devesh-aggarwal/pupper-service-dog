#!/usr/bin/env python3
"""Desk tests for the kiosk's network watch (robot/netwatch.py): reload the app when the network changes.

    python3 lab/test.py kiosk
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import netwatch as nw  # noqa: E402

PASS = FAIL = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    PASS, FAIL = PASS + bool(ok), FAIL + (not ok)
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f": {detail}"))


def run(script: list, seconds: float, step: float = 3.0) -> list[tuple[float, str]]:
    """Tick a NetWatch every `step` s; script: [(from_t, addresses, online)], the last entry at or before t applies."""
    state = {"addrs": frozenset(), "online": True}
    w = nw.NetWatch(lambda: state["addrs"], lambda: state["online"])
    out, t = [], 0.0
    while t <= seconds:
        for at, addrs, up in script:
            if at <= t:
                state.update(addrs=frozenset(addrs), online=up)
        why = w.tick(t)
        if why:
            out.append((t, why))
        t += step
    return out


def main() -> int:
    print("Kiosk: reload the app when the network under Gemini Live changes")
    camp, hot = ["wlan0 10.5.6.168"], ["wlan0 172.20.10.2"]
    r = run([(0, camp, True)], 120)
    check("the same network all along: no reload", r == [], str(r))
    r = run([(0, camp, True), (60, [], False), (66, hot, True)], 120)
    check("campus Wi-Fi -> the hotspot: one reload, once the new network has settled",
          len(r) == 1 and r[0][0] >= 66 + nw.SETTLE_S - 3 and "10.5.6.168" in r[0][1] and "172.20.10.2" in r[0][1], str(r))
    r = run([(0, hot, True), (30, hot, False), (90, hot, True)], 150)
    check("the hotspot slept (same address, no internet for a minute): one reload when it is back",
          len(r) == 1 and 90 <= r[0][0] <= 90 + nw.ONLINE_EVERY_S + 3 and "back" in r[0][1], str(r))
    r = run([(0, hot, True), (30, hot, False), (36, hot, True)], 120)
    check("one missed check (a blip): no reload", r == [], str(r))
    r = run([(0, camp, True), (30, hot, True), (42, camp, True), (54, hot, True)], 150)
    check("flapping between networks: at most one reload per COOLDOWN_S", len(r) >= 1
          and all(b[0] - a[0] >= nw.COOLDOWN_S for a, b in zip(r, r[1:])), str(r))
    check("addresses() leaves out Tailscale (its address stays the same across networks)",
          all(not a.startswith("tailscale") for a in nw.addresses()))
    print(f"\n{PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
