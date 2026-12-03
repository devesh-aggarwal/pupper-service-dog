#!/bin/bash
# Run Pupper with everything logged, to debug bad walking. Same as robot/start.sh, plus:
#   robot/diag_logger.py   (read-only: never moves anything) logs CPU, policy and IMU timing, joint
#                          speeds and efforts, commanded speed, battery voltage and throttling, 1/s
#   a copy of /tmp/gemini-pupper/*.log every 10 s (they're lost if the battery dies)
# All in ~/diag/<date-time>/.
#   uv run --no-project robot/diagnose.sh                   everything as usual
#   PUPPER_EYES=off uv run --no-project robot/diagnose.sh   without the eyes service's vision models
# Ctrl+C stops everything: start.sh runs robot/stop.sh, then the logger and the copier stop.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
D=${PUPPER_RUN_DIR:-$HOME/diag/$(date +%m%d-%H%M%S)}; mkdir -p "$D"  # robot/demo.sh: ~/pupper-logs/run-<time>
ROS="source /opt/ros/jazzy/setup.bash; source $HOME/pupperv3-monorepo/ros2_ws/install/local_setup.bash; export ROS_LOCALHOST_ONLY=1"
echo "logging to $D  (PUPPER_EYES=${PUPPER_EYES:-on})"

setsid nice -n 19 bash -c "$ROS; exec python3 -u $HERE/diag_logger.py" > "$D/diag.log" 2>&1 < /dev/null &  # last in line for the CPU
LOGGER=$!
(while sleep 10; do cp -f /tmp/gemini-pupper/*.log "$D"/ 2>/dev/null; sync; done) &
COPIER=$!; disown $COPIER  # (no "Terminated" line when finish stops it)
finish() {
  kill "$COPIER" 2>/dev/null; kill -- -"$LOGGER" 2>/dev/null; kill "$LOGGER" 2>/dev/null
  cp -f /tmp/gemini-pupper/*.log "$D"/ 2>/dev/null; sync
  echo "logs saved in $D"
}
trap finish EXIT
trap ':' INT  # not ignored (start.sh must still get Ctrl+C and stop the robot): just wait for it to finish

"$HERE/start.sh" 2>&1 | tee -i "$D/start.log"
