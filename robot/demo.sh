#!/bin/bash
# Demo day: the one command. Checks the Pupper, then starts everything for the indoor demo and stays running,
# showing what Pupper hears and does and every warning or error. Ctrl+C here (or robot/stop.sh) stops everything.
#   ~/pupper-service-dog/robot/demo.sh
# The whole run is kept in ~/pupper-logs/run-<time>/ (copied every 10 s, so a dead battery loses at most 10 s):
#   checks.log   the checks below            start.log   this screen
#   server.log, eyes.log, robot.log, kiosk.log, chromium.log, phone.log   each part's own log
#   diag.log     CPU, temperature, battery, power throttling and walking-policy timing, once a second
#   nav-*.jsonl  what guide mode, navigation and the fall watch decided: a line a second while moving
#   frames/      camera frames with the detector's boxes on them (480 px, about 20 KB), named by time and moment
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(dirname "$HERE")
cd "$REPO"
export PATH="$REPO/.venv/bin:$PATH" VIRTUAL_ENV="$REPO/.venv"  # the repo's Python, as uv run --no-project
export PUPPER_GPS=${PUPPER_GPS:-off}  # indoors: no GPS (it would grab /dev/ttyACM0, the leash's port)
# Indoors: no grass rule, so no segmenter. On the CPU it took every other depth slot, and on 2026-12-02 depth was
# stale on 21 of 22 guide ticks ("nothing open enough for both of us").
export PUPPER_GRASS=${PUPPER_GRASS:-off}
# Depth fast enough to use: with everything running, 224 px on 4 threads took 2.8 s a frame (2026-12-03), always
# older than the 2.5 s find trusts ("boxed in" in an open room); 168 px on 2 threads takes 0.8 s.
export PUPPER_DEPTH_SIZE=${PUPPER_DEPTH_SIZE:-168} PUPPER_DEPTH_THREADS=${PUPPER_DEPTH_THREADS:-2}
export PUPPER_RUN_DIR=$HOME/pupper-logs/run-$(date +%m%d-%H%M%S)
export PUPPER_NAV_LOG_DIR=$PUPPER_RUN_DIR  # the frames and the decision lines go with the run
mkdir -p "$PUPPER_RUN_DIR"

checks() {
  local bad=0
  # numpy 2 (pip put it in ~/.local with mediapipe, 2026-12-02) broke the Hailo detector: "Input buffer size 0"
  for py in python3 /usr/bin/python3; do
    $py -c "import numpy, sys; v = numpy.__version__; ok = v.startswith('1.'); print('  ok ' if ok else '  PROBLEM', sys.executable, 'numpy', v, '' if ok else '(numpy 2 breaks the Hailo detector)'); sys.exit(not ok)" || bad=1
  done
  python3 -c "import hailo_platform" 2>/dev/null && echo "  ok  Hailo library" || { echo "  PROBLEM no hailo_platform for $(command -v python3)"; bad=1; }
  echo "  disk free $(df -h --output=avail "$HOME" | tail -1 | tr -d ' '), power $(vcgencmd get_throttled 2>/dev/null) (0x0 = fine)"
  python3 lab/haptic_leash.py ping || {
    echo "  leash: putting its firmware on (leash/deploy.py)"
    python3 leash/deploy.py && sleep 2 && python3 lab/haptic_leash.py ping || echo "  leash: not working, starting without it"
  }
  # The iPhone's LiDAR is optional: with or without it. Only over its USB cable (Record3D's USB stream).
  if [ "${PUPPER_PHONE:-on}" = "on" ] && "$HOME/.venvs/phone/bin/python" -c "import record3d" 2>/dev/null; then
    echo "  ok  phone LiDAR driver: plug the iPhone in and start Record3D's USB stream, any time (or run without it)"
  else
    echo "  phone LiDAR: off (PUPPER_PHONE=off or no ~/.venvs/phone with record3d): the fisheye's depth only"
  fi
  return $bad
}
# A fresh start every time, the robot stack too: start.sh reuses a running stack, and then the legs skip the
# stack's start-up and stay where they were (2026-12-02).
echo "stopping anything still running, the robot stack too (log: $PUPPER_RUN_DIR)"
"$HERE/stop.sh" 2>&1 | tee "$PUPPER_RUN_DIR/checks.log"
echo "checking"
checks 2>&1 | tee -a "$PUPPER_RUN_DIR/checks.log"
[ "${PIPESTATUS[0]}" = 0 ] || { echo "Fix the PROBLEM above first: nothing was started."; exit 1; }

# The eyes' warnings and errors on this screen as well (the detector failing there went unseen on 2026-12-02):
# each kind once, and again while it keeps happening, once a minute.
tail -n 0 -F --pid=$$ /tmp/gemini-pupper/eyes.log 2>/dev/null | awk '/WARNING|ERROR|\[error\]|Traceback/ {
  m = $0; sub(/^[0-9-]+ [0-9:,]+ /, "", m)
  if (!(m in seen) || systime() - seen[m] >= 60) { print "EYES " m; fflush(); seen[m] = systime() } }' &
# The phone's too, and when it connects or drops (it may be plugged in or out during the demo).
tail -n 0 -F --pid=$$ /tmp/gemini-pupper/phone.log 2>/dev/null | awk '/WARNING|ERROR|Traceback|connected|stopped/ {
  m = $0; sub(/^[0-9-]+ [0-9:,]+ (phone )?/, "", m)
  if (!(m in seen) || systime() - seen[m] >= 60) { print "PHONE " m; fflush(); seen[m] = systime() } }' &

# Homing (the robot stack's start-up): each joint turns until it meets its stop. A leg that can't turn (pinned under
# Pupper) counts as homed where it is, with a wrong zero, and then pushes hard: 2026-12-02 the front legs homed in
# 0.3 s without moving and then pushed at 19 (diag.log's effort; never above 6 in the 12-01 runs, walking included).
echo ">>> Hold Pupper up so all four legs hang free until it says HOMING done (about 10 s from now). <<<"
tail -n 0 -F --pid=$$ /tmp/gemini-pupper/robot.log 2>/dev/null | grep --line-buffered -o -E "Homing actuators|Finished homing" |
  sed -u -e "s/Homing actuators/HOMING: keep its legs free.../" -e "s/Finished homing/HOMING done: you can set Pupper down./" &
tail -n 0 -F --pid=$$ "$PUPPER_RUN_DIR/diag.log" 2>/dev/null | awk -F'|' '/^[0-9][0-9]:/ {
  split($4, a, " "); e = a[4] + 0; if (e < 0) e = -e
  hi = (e >= 5) ? hi + 1 : 0
  if (hi == 3) { printf "LEGS PROBLEM: joint %s told to push at %.1f for 3 s and not getting there (normally under 5). Ctrl+C. If that leg does not move at all, its motors have no power: power Pupper off and on, check that leg'"'"'s motor cables. Then run demo.sh again holding Pupper up.\n", a[5], e; fflush() } }' &

exec "$HERE/diagnose.sh"  # start.sh, plus diag.log and the copies every 10 s; Ctrl+C stops it all
