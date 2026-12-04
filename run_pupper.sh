#!/bin/bash
# One command to run Pupper, on the Pupper:   ./run_pupper.sh [volume 0-100] [--no-lidar]
#
# Does every setup step for you: puts Node on the PATH, rebuilds the
# web app if its sources are newer than the build, installs missing Python packages,
# then starts the robot stack, the robot server and the app full-screen on Pupper's own
# screen with its mic and speaker. Then it shows every tool call, event (deaf mode's sound
# alerts) and outcome live. Ctrl+C stops everything (robot/stop.sh).
#
# Motors stay idle until someone asks Pupper to move. Keep it on the floor, hand near the
# e-stop (the right stick on the gamepad relaxes the motors).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
VOLUME=30
for arg in "$@"; do
  case "$arg" in
    -h|--help) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    --no-lidar) export PUPPER_PHONE=off ;;  # vision only: without the iPhone's LiDAR
    *[!0-9]*) echo "unknown argument: $arg (volume 0-100)"; exit 2 ;;
    *) VOLUME=$arg ;;
  esac
done
[ -d /opt/ros/jazzy ] || { echo "Run this on the Pupper (no ROS 2 here). On a laptop, ./run_local.sh runs the app with a fake robot."; exit 1; }
LOG=/tmp/gemini-pupper/server.log
export XDG_RUNTIME_DIR=/run/user/$(id -u)
export PATH=$HOME/.local/node/bin:$PATH   # robot/setup.sh installs Node there

stop_all() {
  echo; echo "stopping..."
  "$HERE/robot/stop.sh"
  exit 0
}
trap stop_all INT TERM

# --- 1. the web app build (web/dist), rebuilt when a source file is newer
need_build=0
if [ ! -f web/dist/index.html ]; then need_build=1
elif [ -n "$(find web -newer web/dist/index.html -type f -not -path 'web/node_modules/*' -not -path 'web/dist/*' -print -quit)" ]; then need_build=1
fi
if [ $need_build = 1 ]; then
  if ! command -v npm >/dev/null; then
    echo "web app not built and no npm: running robot/setup.sh first"; "$HERE/robot/setup.sh" || exit 1
  else
    echo "building the web app (sources changed)..."
    (cd web && npm ci --no-audit --no-fund --loglevel=error && npm run build --silent 2>&1 | grep -vE "chunks are larger|dynamic import|manualChunks|chunkSizeWarningLimit|^$") || { echo "web build failed"; exit 1; }
  fi
fi

# --- 2. Python packages for the robot server
if ! python3 -c "import fastapi, uvicorn, psutil, pydantic, websockets, yaml" 2>/dev/null; then
  echo "installing the robot server's Python packages..."
  python3 -m pip install --user --break-system-packages -q fastapi uvicorn psutil pydantic websockets pyyaml || exit 1
fi

# --- 2b. blind mode's eyes service (vision/eyes.py): the depth model and the object detector
if ! python3 -c "import onnxruntime, mediapipe, numpy, PIL" 2>/dev/null; then
  echo "installing the eyes service's Python packages (blind mode: depth + detector)..."
  python3 -m pip install --user --break-system-packages -q -r "$HERE/vision/requirements.txt" mediapipe "numpy<2" \
    || echo "WARNING: eyes packages failed to install; find will only turn, not walk"
fi

# --- 3. sound
if arecord -l 2>/dev/null | grep -q card; then
  echo "mic: $(arecord -l | grep card | head -1 | sed -E 's/.*\[([^]]+)\].*\[.*/\1/')"
else
  echo "WARNING: no microphone found (plug in the webcam or a USB mic); Pupper will not hear you"
fi
wpctl set-volume @DEFAULT_AUDIO_SINK@ "$(awk "BEGIN{print $VOLUME/100}")" 2>/dev/null && echo "volume: $VOLUME%"

# --- 4. start
PUPPER_DETACH=1 "$HERE/robot/start.sh" || { echo "start failed; see /tmp/gemini-pupper/*.log"; "$HERE/robot/stop.sh"; exit 1; }
echo "state: $(curl -s localhost:8000/system/mode)"
cat <<'EOF'

Talk to Pupper from about an arm's length. Try, in order:
  "Stand up."  ->  "Sit." (wait 10 s)  ->  "Shake your left paw."  ->  "Stand up."
  "I'm deaf."  ->  knock on a table or play a doorbell sound (the screen turns red: KNOCKING, DOORBELL)
  "Beep so I can find you."  ->  "Got it."   (blind mode's beacon; nothing moves)
  A cup on the floor 1 m away, clear floor:  "Find my cup."  (it walks up to it and beeps; http://localhost:8000/debug shows what it sees)
Say "stop" (or use the gamepad's right stick) to stop right away. Ctrl+C here shuts everything down.

--- live tool calls and events ---
EOF
tail -n 0 -F "$LOG" 2>/dev/null | grep --line-buffered -E "server INFO tool |robot_api (INFO|WARNING|ERROR)|(events|hearing|vision|collapse|emergency) (INFO|WARNING|ERROR)" \
  | sed -u -E 's/^[0-9-]+ ([0-9:]+),[0-9]+ (server|robot_api|events|hearing|vision) (INFO|WARNING|ERROR) /\1  /'
