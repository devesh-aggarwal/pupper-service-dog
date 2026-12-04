#!/bin/bash
# Start Pupper on the robot (./run_pupper.sh runs this for you, after its setup checks).
#   robot/start.sh              robot stack, robot server, eyes, and the app full-screen on the robot
#                               (its mic and speaker)
#   robot/start.sh --no-kiosk   without the app on the robot's screen: open it from a laptop
#                               through an SSH tunnel instead (for debugging)
#   robot/start.sh --no-lidar   vision only: the iPhone's LiDAR is left out (the same as PUPPER_PHONE=off);
#                               Pupper steers and stops by its camera alone, as in Lab 5
# It stays running once everything is up: Ctrl+C (or closing the SSH session) stops everything
# (robot/stop.sh). PUPPER_DETACH=1 returns right away instead (run_pupper.sh uses it).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(dirname "$HERE")
# Ctrl+C / hang-up at any point (even mid-start) runs robot/stop.sh
[ "${PUPPER_DETACH:-0}" = 1 ] || trap 'trap "" INT TERM HUP; echo; echo "stopping..."; "$HERE/stop.sh"; exit 0' INT TERM HUP  # once, however many Ctrl+C
stay() {  # hold the terminal and show tool calls and events live, as run_pupper.sh does
  [ "${PUPPER_DETACH:-0}" = 1 ] && exit 0
  echo "running. Ctrl+C here stops everything (robot/stop.sh)"
  echo "--- live tool calls and events ---"
  # --pid: the viewer ends with this script (background jobs ignore Ctrl+C, so it would hold the terminal)
  # plus every warning and error, from any part of the server (and its HTTP 5xx answers, and tracebacks)
  tail -n 0 -F --pid=$$ $LOG/server.log 2>/dev/null | grep --line-buffered -E "server INFO (tool|heard) |robot_api INFO|(events|hearing|vision|collapse|haptic_leash) INFO| (WARNING|ERROR|CRITICAL) |^(ERROR|WARNING|CRITICAL):|HTTP/1.1\" 5[0-9][0-9]|^Traceback|^[A-Za-z_.]*(Error|Exception): " &
  wait
}
LOG=/tmp/gemini-pupper; mkdir -p $LOG
KEY_FILE=${GEMINI_KEY_FILE:-$HOME/.config/gemini-pupper/api_key}
KIOSK=1  # --kiosk is still accepted: it is the default
for arg in "$@"; do
  case "$arg" in
    --no-kiosk) KIOSK=0 ;;
    --no-lidar) export PUPPER_PHONE=off ;;  # vision only: the phone's LiDAR driver isn't started
  esac
done
free_port() {  # stop whatever is serving port 8000 (an older robot server)
  local pids; pids=$(ss -ltnpH "sport = :8000" 2>/dev/null | grep -oP "pid=\\K[0-9]+" | sort -u)
  [ -n "$pids" ] && kill $pids 2>/dev/null && sleep 1
  return 0
}
ROS="source /opt/ros/jazzy/setup.bash; source $HOME/pupperv3-monorepo/ros2_ws/install/local_setup.bash; export ROS_LOCALHOST_ONLY=1"
# Walks stop only for things the detector names (a person, a chair): the depth sense saw obstacles on
# clear floor (lab/vision.py, USE_DEPTH). PUPPER_DEPTH_OBSTACLES=on robot/start.sh brings it back.
export PUPPER_DEPTH_OBSTACLES=${PUPPER_DEPTH_OBSTACLES:-off}
# find/guide "behind the trash can" (lab/blind_mode.py): the demo's fixed behaviour. Told a thing is behind
# something, Pupper goes round its left side and, if its eyes don't box the thing from the first look spot, walks
# to the spot right behind it anyway (BEHIND_ASSUME). PUPPER_BEHIND_ASSUME=off: it tries further and the right side.
export PUPPER_BEHIND_ASSUME=${PUPPER_BEHIND_ASSUME:-on}
# Navigation's segmenter, for the grass rule (it never walks onto grass; every other surface is fine).
# PUPPER_GRASS=off skips it (the eyes service doesn't load it, and the rule is off). The old sidewalk-only
# rule (walk only where it sees sidewalk) stays off unless PUPPER_SIDEWALK_ONLY=on.
SURFACE="--fetch-surface-model"
if [ "${PUPPER_GRASS:-on}" = "off" ] || [ "${PUPPER_SIDEWALK:-on}" = "off" ]; then SURFACE="--no-surface"; export PUPPER_GRASS=off; fi
export PUPPER_SIDEWALK_ONLY=${PUPPER_SIDEWALK_ONLY:-off}
# Navigation's field log (one JSON line a second while walking, every navigator call, junction decisions, a camera
# frame every 2 s): in ~/pupper-logs, which survives a reboot (/tmp doesn't).
export PUPPER_NAV_LOG_DIR=${PUPPER_NAV_LOG_DIR:-$HOME/pupper-logs}
# Depth: Depth Anything on the CPU (about 1 frame a second). SC-Depth v3 on the Hailo-8 is not the default: on
# 2026-12-01 it read everything outdoors as 0.3-0.5 m away, and later wouldn't load ("Invalid HEF").
# PUPPER_DEPTH_ON=hailo (or auto) tries it; HailoRT 4.N goes with Hailo's model zoo 2.(N-6): 4.20 -> 2.14.
DEPTH_ON="--depth-on ${PUPPER_DEPTH_ON:-cpu}"
# The CPU depth model's input and threads: PUPPER_DEPTH_SIZE (a multiple of 14) and PUPPER_DEPTH_THREADS. demo.sh
# uses 168 and 2: on the loaded Pi (2026-12-03) 224 px on 4 threads took 2.8 s a frame, 168 on 2 took 0.8 s.
HRT=$(hailortcli --version 2>/dev/null | grep -oE "[0-9]+\.[0-9]+\.[0-9]+" | head -1)
if [ -n "$HRT" ] && [ "${PUPPER_DEPTH_ON:-cpu}" != "cpu" ]; then DEPTH_ON="$DEPTH_ON --fetch-hailo-depth-model 2.$(( $(echo $HRT | cut -d. -f2) - 6 )).0"; fi

[ -f "$REPO/web/dist/index.html" ] || { echo "Missing $REPO/web/dist: run robot/setup.sh first (it builds the web app)"; exit 1; }
if [ $KIOSK = 1 ] && [ ! -s "$KEY_FILE" ]; then
  echo "Missing $KEY_FILE. Run robot/setup.sh, or create it with:  mkdir -p $(dirname $KEY_FILE) && (umask 077; cat > $KEY_FILE)"; exit 1
fi

if pgrep -f "[r]os2_control_node" >/dev/null; then
  echo "[1/3] robot stack already running"
else
  echo "[1/3] starting robot stack (about a minute; log $LOG/robot.log)"
  rm -f $LOG/controllers_ready
  setsid nohup bash -c "$ROS; exec ros2 launch $HERE/launch/gemini_pupper.launch.py" > $LOG/robot.log 2>&1 < /dev/null &
  # spawn_controllers.py writes this once gemini_walk and every trick controller is loaded
  for i in $(seq 1 240); do [ -f $LOG/controllers_ready ] && break; sleep 1; done
  if [ -f $LOG/controllers_ready ]; then echo "      $(cat $LOG/controllers_ready)"
  else echo "      controllers still loading after 4 min; see $LOG/robot.log"; fi
fi

echo "[2/3] starting robot server on localhost:8000 (log $LOG/server.log)"
pkill -f "[r]obot/server.py" 2>/dev/null; free_port
setsid nohup bash -c "$ROS; cd $HERE && exec python3 -u $HERE/server.py" > $LOG/server.log 2>&1 < /dev/null &
for i in $(seq 1 30); do curl -s -o /dev/null localhost:8000/health && break; sleep 1; done
curl -s -o /dev/null localhost:8000/health || { echo "robot server did not start; see $LOG/server.log"; exit 1; }

# Blind mode's eyes service, on the Pi: the object detector (5 Hz, its own loop), the depth sense (vision/eyes.py;
# up to 10 Hz on the Hailo, about 1 Hz on the CPU) and navigation's segmenter (grass; about 15 MB, fetched once, 2 Hz). Without it find only turns. Gemma (for things the detector can't name) goes through Google's API with the Gemini
# key; PUPPER_EYES_GEMMA=off for detector and depth only. PUPPER_EYES=off skips this. Log: $LOG/eyes.log.
pkill -f "[v]ision/eyes.py" 2>/dev/null
GEMMA="--no-gemma"; [ "${PUPPER_EYES_GEMMA:-on}" != "off" ] && [ -s "$KEY_FILE" ] && GEMMA="--gemma-api-key-file $KEY_FILE"
if [ "${PUPPER_EYES:-on}" = "on" ] && python3 -c "import onnxruntime, numpy, PIL" 2>/dev/null; then
  setsid nohup nice -n 10 python3 -u $REPO/vision/eyes.py $GEMMA --hz 10 --detect-hz 5 --surface-hz 2 --depth-size ${PUPPER_DEPTH_SIZE:-224} --threads ${PUPPER_DEPTH_THREADS:-4} $DEPTH_ON --fetch-depth-model --fetch-detector-model $SURFACE \
    > $LOG/eyes.log 2>&1 < /dev/null &
  for i in $(seq 1 20); do curl -s -o /dev/null localhost:8100/health && break; sleep 1; done
  curl -s -o /dev/null localhost:8100/health && echo "      eyes: detector + depth on the Pi (log $LOG/eyes.log)" \
    || echo "      eyes: not up yet; see $LOG/eyes.log"
else
  echo "      eyes: python3 -m pip install -r $REPO/vision/requirements.txt mediapipe  (blind mode can't see until then)"
fi
# The iPhone Pro's LiDAR (vision/phone_depth.py): measured depth for the middle of the view, 10 a second, merged with
# the fisheye's (lab/vision.py). It waits for an iPhone streaming over USB (Record3D's USB mode) and connects when
# one is plugged in. Needs ~/.venvs/phone with record3d (README, "The iPhone's LiDAR"). PUPPER_PHONE=off skips it.
pkill -f "[v]ision/phone_depth.py" 2>/dev/null
PHONE_PY=$HOME/.venvs/phone/bin/python
if [ "${PUPPER_PHONE:-on}" = "on" ] && [ -x "$PHONE_PY" ] && "$PHONE_PY" -c "import record3d" 2>/dev/null; then
  # Where it sits on Pupper, from the fisheye camera at the front (vision/phone_depth.py reads these): our mount,
  # upright, is 3 cm left of the middle and 8 cm behind the front. PUPPER_PHONE_YAW_DEG if it doesn't point ahead.
  export PUPPER_PHONE_RIGHT_M=${PUPPER_PHONE_RIGHT_M:--0.03} PUPPER_PHONE_FORWARD_M=${PUPPER_PHONE_FORWARD_M:--0.08}
  # Which way the picture comes turned is found by itself (auto: the rotation whose ground has the most points), so
  # the phone can be turned on its mount: on 2026-12-03 it was fixed at 270 for the phone on its side, the phone was
  # turned to 90, and it found no ground (nothing posted) until auto. PUPPER_PHONE_ROTATION=0/90/180/270 fixes it.
  # Pupper's body in the view is learnt (BodyMask); PUPPER_PHONE_MASK_BOTTOM would also always drop that share of the
  # raw picture's bottom rows.
  export PUPPER_PHONE_ROTATION=${PUPPER_PHONE_ROTATION:-auto}
  setsid nohup "$PHONE_PY" -u $REPO/vision/phone_depth.py > $LOG/phone.log 2>&1 < /dev/null &
  echo "      phone LiDAR: connects to an iPhone streaming over USB (log $LOG/phone.log)"
fi

if [ $KIOSK = 0 ]; then
  echo "[3/3] ready. From a laptop:  ssh -N -L 8000:localhost:8000 pi@<pupper>  then open http://localhost:8000"
  stay
fi
echo "[3/3] opening the app on the robot's screen"
export XDG_RUNTIME_DIR=/run/user/$(id -u) WAYLAND_DISPLAY=wayland-0
sudo -n systemctl stop pupper-gui 2>/dev/null
pkill -f "[g]emini-pupper-kiosk" 2>/dev/null; pkill -f "[r]obot/kiosk.py" 2>/dev/null; sleep 1
amixer -q sset Master 100% 2>/dev/null; wpctl set-volume @DEFAULT_SINK@ 1.0 2>/dev/null
# The app's window: maximized, with no address bar or tabs, but the desktop's top panel (its Wi-Fi menu, to join
# another network) stays visible and usable while Pupper runs. --kiosk covered the whole screen and couldn't be
# left, so a new network could only be joined with Pupper stopped. PUPPER_KIOSK_FULLSCREEN=on brings that back.
if [ "${PUPPER_KIOSK_FULLSCREEN:-off}" = "on" ]; then APP="--kiosk http://localhost:8000"
else APP="--app=http://localhost:8000 --start-maximized"; fi
# --use-fake-ui-for-media-stream lets the app use the microphone without a click; Chromium 141 shows a banner about
# it ("You are using an unsupported command-line flag") over the face. --test-type hides that banner.
setsid nohup chromium --test-type --ozone-platform=wayland --disable-features=WebRtcAllowInputVolumeAdjustment $APP --noerrdialogs --disable-infobars --no-first-run \
  --password-store=basic --use-fake-ui-for-media-stream --autoplay-policy=no-user-gesture-required \
  --remote-debugging-port=9222 --user-data-dir=$HOME/.cache/gemini-pupper-kiosk \
  > $LOG/chromium.log 2>&1 < /dev/null &
setsid nohup python3 -u $HERE/kiosk.py "$KEY_FILE" > $LOG/kiosk.log 2>&1 < /dev/null &
sleep 12; tail -2 $LOG/kiosk.log
echo "ready."
stay
