"""Put the leash firmware on the Feather (its own flash, over USB serial: no CIRCUITPY drive, no mpremote).

The Feather runs MicroPython, so files go in over its raw REPL. Every upload first backs up the
Feather's current main.py, on the Pi (leash/backups/main_<time>.py) and on the Feather (main_backup.py),
unless it is already the file being uploaded. Then it soft-resets the Feather, which starts the new
main.py: you feel its boot buzz.

    python3 leash/deploy.py                  # upload leash/main.py as main.py
    python3 leash/deploy.py --backup-only    # only back up the Feather's main.py
    python3 leash/deploy.py --restore FILE   # put FILE back as main.py (e.g. leash/main_backup_2026-12-02.py)
    python3 leash/deploy.py --port /dev/ttyACM1 ...

Stop anything else using the port first (the robot server only opens it for a moment per cue).
"""

from __future__ import annotations

import argparse
import binascii
import sys
import time
from pathlib import Path

import serial
from serial.tools import list_ports

HERE = Path(__file__).resolve().parent
ADAFRUIT_VID = 0x239A
CHUNK = 192  # bytes per write: small enough for the Feather's input buffer


class RawRepl:
    """The Feather's raw REPL: run Python on it and read what it prints."""

    def __init__(self, port: str) -> None:
        self.s = serial.Serial(port, 115200, timeout=0.5)
        self.s.write(b"\r\x03\x03")  # stop main.py
        time.sleep(0.3)
        self.s.write(b"\x01")  # raw REPL
        time.sleep(0.3)
        self.s.reset_input_buffer()

    def run(self, code: str, wait: float = 10.0) -> str:
        self.s.write(code.encode() + b"\x04")
        out, t = b"", time.time()
        while time.time() - t < wait and out.count(b"\x04") < 2:
            out += self.s.read(256)
        if out.count(b"\x04") < 2:
            raise RuntimeError(f"the Feather didn't answer in {wait:.0f} s")
        body, err = out.split(b"\x04")[:2]
        if err.strip():
            raise RuntimeError(f"the Feather said: {err.decode(errors='replace').strip()}")
        return body.decode(errors="replace").removeprefix("OK")

    def read_file(self, name: str) -> bytes | None:
        """The file's bytes, or None if there is no such file."""
        out = self.run(f"import os, ubinascii\nprint(ubinascii.b2a_base64(open({name!r}, 'rb').read()).decode()"
                       f" if {name!r} in os.listdir() else 'NOFILE')")
        out = out.strip()
        return None if out == "NOFILE" else binascii.a2b_base64(out)

    def write_file(self, name: str, data: bytes) -> None:
        """Write the file, then read it back to check every byte arrived."""
        self.run(f"import ubinascii\n_f = open({name!r}, 'wb')")
        for k in range(0, len(data), CHUNK):
            b64 = binascii.b2a_base64(data[k:k + CHUNK]).decode().strip()
            self.run(f"_f.write(ubinascii.a2b_base64({b64!r}))")
        self.run("_f.close()")
        if self.read_file(name) != data:
            raise RuntimeError(f"{name} didn't arrive intact on the Feather; the old one may be damaged: run again")

    def restart(self) -> str:
        """Leave the raw REPL and soft-reset: main.py starts. What it printed first."""
        self.s.write(b"\x02")
        time.sleep(0.2)
        self.s.write(b"\x04")
        time.sleep(1.5)
        out = self.s.read(2048).decode(errors="replace")
        self.s.close()
        return out


def find_port() -> str:
    ports = [p.device for p in list_ports.comports() if p.vid == ADAFRUIT_VID]
    if not ports:
        sys.exit("no Feather found: is the leash's USB-C cable plugged into the Pi?")
    if len(ports) > 1:
        sys.exit(f"more than one Adafruit board: {ports}; pick one with --port")
    return ports[0]


def backup(repl: RawRepl, unless: bytes | None = None) -> None:
    current = repl.read_file("main.py")
    if current is None:
        print("the Feather has no main.py: nothing to back up")
        return
    if current == unless:
        print("the Feather already has this main.py: no backup needed")
        return
    (HERE / "backups").mkdir(exist_ok=True)
    path = HERE / "backups" / f"main_{time.strftime('%Y%m%d-%H%M%S')}.py"
    path.write_bytes(current)
    repl.write_file("main_backup.py", current)
    print(f"backed up the Feather's main.py ({len(current)} bytes) to {path.relative_to(HERE.parent)}"
          " and to main_backup.py on the Feather")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port")
    ap.add_argument("--backup-only", action="store_true")
    ap.add_argument("--restore", metavar="FILE")
    a = ap.parse_args()
    new = None if a.backup_only else Path(a.restore or HERE / "main.py").read_bytes()
    repl = RawRepl(a.port or find_port())
    try:
        backup(repl, unless=new)
        if new is not None:
            repl.write_file("main.py", new)
            print(f"uploaded {a.restore or 'leash/main.py'} as main.py ({len(new)} bytes, checked)")
    finally:
        print("Feather restarted:", " | ".join(repl.restart().strip().splitlines()[-3:]))


if __name__ == "__main__":
    main()
