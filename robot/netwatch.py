"""When the kiosk should reload the app, because the network under Gemini Live changed (robot/kiosk.py uses it).

Gemini Live is one long WebSocket from the browser. When the Pupper's network changes (joining a hotspot from
campus Wi-Fi) or drops for a while (an iPhone hotspot sleeps when its screen locks), that socket dies without
closing: the app never sees it end, never shows WAKE PUPPER again, and hears nothing from then on. On 2026-12-02
Pupper heard nothing after it moved to the hotspot, and nothing in the logs said why. So the kiosk watches:

  - the Pupper's own addresses (any network but Tailscale's): when they change, the app is reloaded once the new
    network has had SETTLE_S to settle;
  - whether Google's API answers, every ONLINE_EVERY_S: after it hasn't for OFFLINE_CHECKS checks in a row, the app
    is reloaded when it answers again (the same address, but the old socket is dead).

The reload brings WAKE PUPPER back, which the kiosk presses as it always has. At most one reload per COOLDOWN_S.
"""

from __future__ import annotations

import socket
import subprocess

SETTLE_S = 6.0
ONLINE_EVERY_S = 10.0
OFFLINE_CHECKS = 2
COOLDOWN_S = 20.0
API_HOST = ("generativelanguage.googleapis.com", 443)


def addresses() -> frozenset[str]:
    """The Pupper's IPv4 addresses on every interface but Tailscale's (which stays the same across networks)."""
    try:
        out = subprocess.run(["ip", "-4", "-o", "addr", "show", "scope", "global"], capture_output=True, text=True,
                             timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return frozenset()
    found = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 4 and not parts[1].startswith(("tailscale", "lo")):
            found.add(f"{parts[1]} {parts[3].split('/')[0]}")
    return frozenset(found)


def online(host: tuple[str, int] = API_HOST, timeout: float = 2.0) -> bool:
    """Does Google's API answer (a TCP connection, nothing sent)?"""
    try:
        socket.create_connection(host, timeout=timeout).close()
        return True
    except OSError:
        return False


class NetWatch:
    """tick(now) every few seconds: a reason to reload the app now, or None."""

    def __init__(self, get_addresses=addresses, is_online=online) -> None:
        self.get_addresses, self.is_online = get_addresses, is_online
        self.addrs = None  # what they were at the last tick
        self.checked_at = -1e9
        self.offline = 0  # checks in a row with no answer from Google's API
        self.due_at = None  # when a reload is due, and why
        self.why = ""
        self.reloaded_at = -1e9

    def tick(self, now: float) -> str | None:
        addrs = self.get_addresses()
        if self.addrs is not None and addrs != self.addrs and addrs:
            self.due_at, self.why = now + SETTLE_S, f"the network changed ({', '.join(sorted(self.addrs)) or 'none'}" \
                f" -> {', '.join(sorted(addrs))})"
        if addrs or self.addrs is None:
            self.addrs = addrs
        if now - self.checked_at >= ONLINE_EVERY_S:
            self.checked_at = now
            if not self.is_online():
                self.offline += 1
            else:
                if self.offline >= OFFLINE_CHECKS and self.due_at is None:
                    self.due_at, self.why = now, f"the internet is back after {self.offline} checks without it"
                self.offline = 0
        if self.due_at is not None and now >= self.due_at and now - self.reloaded_at >= COOLDOWN_S:
            why, self.due_at, self.reloaded_at = self.why, None, now
            return why
        return None
