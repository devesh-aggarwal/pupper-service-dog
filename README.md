# Pupper, service dog

Talk to Pupper, and it listens, looks and does what you ask. Gemini Live is the brain: a
foundation model that hears you, sees through the camera and talks back. Trained policies are
the muscles. In between are the tools: the only way Gemini can move the robot, and the only way
it learns what really happened.

This is our CS 123 final project: our Lab 6 Gemini Pupper, with service-dog capabilities first
built at a hackathon. It has **deaf mode**, for people who are deaf or hard of hearing (see
[Deaf mode](#deaf-mode)), **blind mode**, for people who are blind or have low vision (see
[Blind mode](#blind-mode)), **collapse watch**, for someone who collapses on the floor (see
[Collapse watch](#collapse-watch)).

How the robot works, in theory (lectures) and in practice (labs), is on the
[CS 123 course site](https://cs123-stanford.readthedocs.io/en/latest/index.html): check there first
when something about Pupper is unclear.

**Gemini Pupper was created by [Peng Xu](https://scholar.google.com/citations?user=460NWeQAAAAJ&hl=en)
(Google DeepMind)**, original repo [sippeyxp/gemini-pupper](https://github.com/sippeyxp/gemini-pupper).
The CS 123 version is [cs123-stanford/gemini_pupper](https://github.com/cs123-stanford/gemini_pupper);
the lab handout is
[here](https://cs123-stanford.readthedocs.io/en/latest/schedule/labs/fall-26/lab-6.html).

## What it can do

By voice (or text, with `lab/chat.py`):

- **Walk, turn, run, sidestep and curve** (`move`, `turn`, `arc`), including shapes like squares
  and circles. Unsafe requests are refused with the limit that applies ("too fast: |vx|<=1.5 m/s").
- **Follow a person** (`follow`), using the Lab 5 follower in `~/follow_me_pupper` on the Pupper.
  Any motion ends follow mode, and Pupper says so first.
- **Play tricks** (`play_trick`): push-ups, swim, sneeze, twerk, downward dog and more.
- **Sit, stay and shake** (`sit_stay_shake`, the policy we trained in Lab 6): sits and stays as long as you like,
  shakes either paw on request (`interactive_action`), and stands up when asked.
- **Report honestly**: every tool reply says what was queued or why it was refused, and
  `robot_status` reports what really happened.

- **Deaf mode** (`deaf_mode`): say "I'm deaf", "I'm hard of hearing" or "deaf mode", and Pupper
  keeps listening. An urgent sound (siren, alarm, doorbell, knocking, crash, a baby crying) turns
  the whole screen red with what it was, in big letters, for as long as it lasts, and everything
  Pupper says is captioned on its face. If Pupper is standing, it also turns one slow circle so
  the screen can be seen from anywhere in the room. See [Deaf mode](#deaf-mode).
- **Blind mode** (`find`, `beacon`): "where is my cup?", "find my keys". Pupper looks, turns a full
  circle, roams the room if it must, walks up to the thing (going around what is in the way), and
  stops in front of it: one beep, three slow pulses in the leash handle, and the thing's name on the
  screen. "Beep so I can find you" beeps on its own. "My keys, I think they're behind the trash cans":
  Pupper walks up to the trash cans and round them to look behind. See [Blind mode](#blind-mode).
- **Collapse watch** (`collapse_watch`, `emergency_response`), on from the start: if the camera
  sees someone collapsed on the floor, Pupper walks up to them and asks out loud, "Fall detected! Is
  everything alright? Do you want me to call your emergency contact?", its screen flashing FALL
  DETECTED, and waits for the answer. "Yes, call" or "I'm hurt": its alarm sounds and it says it is
  calling their emergency contact. "I'm fine": it clears. Nobody is called on its own, and **nothing
  is really called: that part is only said.** See [Collapse watch](#collapse-watch).
- **Call for help** (`call_for_help`): "Help, I fell", "I can't get up", "call my emergency contact".
  The person asks themselves, so no camera check: the alarm and flashing HELP NEEDED screen, then
  CALLING CONTACT (only said). "I'm okay" (`emergency_response`) stops it.
- **Go get help** (`go_get_help`): someone who fell says "go get help". Pupper turns its back on them,
  searches for someone **standing** (blind mode's `find` for `standing person`: only person boxes
  taller than wide count, `vision.standing_ok`, so the person on the floor is never the one it fetches),
  walks up to them and sounds its alarm with SOMEONE NEEDS HELP on the screen. Collapse watch stays
  quiet meanwhile so it doesn't walk back. It moves on its own: clear floor, hand near the e-stop.
  Then "lead me to them" (`lead_to_fallen`): it looks for the person on the floor (turning about first,
  then 60 degrees at a time), and walks back to them with collapse watch's own careful approach (a fresh
  camera check each step, stopping about 1 m away) so the helper can follow; "stop" or "I'm okay" ends it.
- **Reminders** (`remind`, `lab/reminders.py`): "remind me to take my pills in 2 minutes". When due,
  the screen turns red with it, Pupper beeps for 10 s and says it out loud. Nothing moves; a restart
  forgets them.
- **Navigation** (`navigate`, `navigation`, `lab/nav_agent.py`, `lab/navigation.py`): outdoors, "take me to
  Green Library". A navigator agent (Gemini, function calling) takes Google Maps' walking route as its plan
  and walks it, by GPS and the IMU's compass: a local planner steers around things in the way, and when
  it is stuck the agent looks, detours, reroutes or asks. It walks only on sidewalk it can see. At a road it
  stops, watches for traffic itself (its wide camera sees both ways at once), tells the person to wait while
  there is any, and crosses when it is clear; when it can't see the road well enough, it asks the person. **Desk-tested only: never
  yet tried at a real road.** Needs a GPS source and a Google Maps key. See [Navigation](#navigation).
- **Guide mode** (`guide`, `guiding`, `lab/guide_mode.py`): indoors, for a blind person holding Pupper's short
  rigid handle: "take me to the chair". Pupper looks (turning around if it must, saying so first), then leads
  them there slowly, with room for the person, never under a table, saying "Turning left" before each turn, and
  stops just short of it: "We're at the chair. It's straight ahead, about 2 steps in front of you." It can't
  feel the handle yet. **Desk-tested only so far.** See [Guide mode](#guide-mode).
- **Indoor routes** (`teach_route`, `go_to_place`, `door`, `lab/indoor_nav.py`): teach Pupper the way to a place in
  the building once ("let me show you the way to the bathroom", then follow mode), then "walk me to the bathroom":
  it leads the person there through rooms and hallways, and at a closed door says "Hey! I'm currently at a door, can
  you open it for me? Tell me when it is open.", waits, checks the doorway itself, and goes through. **Desk-tested
  only so far.** See [Indoor routes](#indoor-routes).
- **Room memory** (`look_around`, `where_is`, `take_me_to`, `lab/room_memory.py`): "look around", then later
  "where are my keys?" -> "I saw the keys on the desk, about 2 m behind me on the left, 3 minutes ago", and "take me
  there" (it turns toward them, walks most of the way, then `find` walks up and beeps; or `guide` leads a person on the
  handle). **Desk-tested only so far.** See [Room memory](#room-memory).

**Only when called "Pupper"** (`lab/attention.py`). Gemini Live hears everyone near Pupper, and acted on
bystanders' talk (an overheard "take two steps forward" walked it; "why is it dead?" stopped a route). Now a
tool call runs only if someone said "Pupper" in the last 30 s (follow-ups like "yes, go" count), as the
transcript writes it too: Popper, Puffer, Bopper, Copper, Papa, Pup, Hopper, Pepper, Ppper, and "Upper" starting a
sentence. The robot server enforces it on every
tool call (`POST /tools/<name>`, from the transcripts at `POST /heard`; the log says "IGNORED: not addressed
as Pupper"), and the web app doesn't play Gemini's voice or captions for a turn nobody addressed to Pupper.
Always allowed, whoever speaks: `stop`, `call_for_help`, `emergency_response`, `robot_status`, and answering a
question Pupper itself asked (a road on a route), but only with a person's words from the last 10 s.
**Pupper's own voice** comes back through the microphone and Gemini transcribes it like anyone's (in the field it
heard itself say "It is safe to proceed" and tried to approve its own road crossing with it): the web app sends a
transcript heard mostly while Pupper was talking, or that repeats what it said in the last 20 s, as `own`, and
the server never takes that as anyone's answer or as "Pupper". While Pupper waits on its own question, a plain
go-ahead from a person ("go", "yes, it's clear", "keep going"; nothing with "no", "wait" or "stop" in it) answers
it after 3 s if Gemini doesn't. Messages from Pupper's own body are always spoken.
`PUPPER_WAKE_WORD=off` turns the server's rule off. Tests: `python3 lab/test.py attention`.

## What's where

```
.
├── lab/                 our Lab 6 code (Parts 1-5), plus the service-dog modes
│   ├── prompt.md        Pupper's personality and rules
│   ├── basics.py        stand_up, lie_down, stop, robot_status
│   ├── part2_walk.py    check_move, walk, turn, move, arc
│   ├── part3_follow.py  prepare_to_move, follow
│   ├── part4_tricks.py  play_trick, play_policy_trick
│   ├── part5_interactive_action.py  interactive_action
│   ├── deaf_mode.py     deaf_mode: urgent sounds turn the screen red (and Pupper turns a circle)
│   ├── blind_mode.py    find and beacon: find a thing, walk up to it, beep beside it
│   ├── vision.py        blind mode's senses: the eyes service's detector and depth, the obstacle rule
│   ├── fisheye_geom.py  Lab 5's lens calibration: where in the world a pixel looks
│   ├── debug_view.py    what the debug page (GET /debug) shows, and its STOP_BOTTOM tuning
│   ├── collapse_watch.py  someone collapses in view: walk up, ask, alarm; call_for_help, go_get_help
│   ├── reminders.py     remind: red screen, beep and said out loud when due
│   ├── navigation.py    navigate, navigation: Google walking directions, GPS + IMU compass, a step at a time
│   ├── guide_mode.py    guide, guiding: lead a person holding the handle to a thing in the room
│   ├── haptic_leash.py  navigation's cues felt in the leash handle (right, left, stop, go, arrived)
│   ├── test.py          python3 lab/test.py      (tests on a fake robot: the lab's and every mode's)
│   └── chat.py          python3 lab/chat.py      (talk to Gemini in text)
├── tricks/              one folder per trick (policy.json + trick.yaml)
│   └── sit_stay_shake/  our Lab 6 policy; covers sit and stand_sit_shake_sit_stand, so it hides them
├── robot/               the Robot API, robot server, launch files, setup/start/stop scripts
│                        (test_tools.py: the lab's tests; test_deaf_mode.py, test_blind_mode.py,
│                        test_collapse.py, test_navigation.py, test_guide.py: the modes'; debug.html: the debug page)
├── leash/               the haptic leash's firmware (main.py, MicroPython on the Feather) and deploy.py
├── hearing/             the sound detector deaf mode uses: the meter, YAMNet, calibration
├── vision/              eyes.py: blind mode's eyes service (object detector, depth, Gemma through Google's API), beside the robot server;
│                        gemini_vision.py: collapse watch's camera check
├── web/                 the web app (face + debug view, Gemini Live client; services/robotEvents.ts
│                        paints the alerts, services/siren.ts is collapse watch's alarm)
├── notebooks/           Meet the Loop (lab/chat.py in Colab)
├── docs/                architecture notes and Peng Xu's write-up
├── run_pupper.sh        on the Pupper, one command: build if needed, start the kiosk, watch tool calls and events live
└── run_local.sh         on a laptop: the whole app with a fake robot (nothing moves)
```

Each file in `lab/` has two halves: first **what the robot does** (check the request, queue a
job, report what happened), then **what Gemini reads** (the `@tool` name, description and
parameters). The Robot API (`robot.queue`, `robot.switch_to`, ...) is documented at the top of
`robot/robot_api.py`.

## Setup on the Pupper (once)

Clone this whole repo onto the Pupper and run the setup script from its root:

```bash
git clone <this repo's URL> ~/pupper-service-dog
cd ~/pupper-service-dog
robot/setup.sh
```

`setup.sh` installs Node in your home folder, builds the web app, checks the Python packages and
asks for your Gemini API key (from [Google AI Studio](https://aistudio.google.com/apikey)). The
key is saved in `~/.config/gemini-pupper/api_key`, never in this repo. It is safe to run again.

Keep `~/follow_me_pupper` (Lab 5) on the Pupper: follow mode runs it. The ROS 2 workspace that
`start.sh` sources is `~/pupperv3-monorepo`.

To update the Pupper later: `git pull` in `~/pupper-service-dog`, then restart.

## Running

On the Pupper, on the ground, with clear space around it, the quickest way is one command:

```bash
./run_pupper.sh           # kiosk on Pupper's screen, volume 30
./run_pupper.sh 50        # speaker volume 0-100
```

It does every setup step for you: puts Node on the PATH, rebuilds the web app if a
source file is newer than the build (or runs `robot/setup.sh` if there is no Node yet), installs
missing Python packages, checks the mic (a warning, not a stop), sets the volume, starts
everything, prints things to try, and then shows every tool call, event (deaf mode's sound
alerts) and outcome live. Ctrl+C stops everything (`robot/stop.sh`).

`./run_pupper.sh` is the one command you need. What it takes:

| | |
| --- | --- |
| `./run_pupper.sh` | start everything, speaker volume 30 |
| `./run_pupper.sh 50` | the same, at another volume (0-100) |
| Ctrl+C | stop everything and relax the motors |
| `robot/stop.sh` | the same stop, from another terminal (also if Pupper overheats) |
| `PUPPER_EYES_GEMMA=off ./run_pupper.sh` | blind mode's eyes send nothing to Google (detector and depth only) |
| `PUPPER_EYES=off ./run_pupper.sh` | no eyes service at all (`find` then only turns) |
| `PUPPER_DEPTH_OBSTACLES=on robot/start.sh` | walks stop for the depth sense's unnamed obstacles too (`start.sh` turns them off: on clear floor in a new room it saw "something low" and stopped every walk short; named things like a person or a chair always stop a walk). The phone's LiDAR measures, so while it streams its strips stop a walk whatever this says: on 2026-12-03, left out, `find` walked into a chair the LiDAR saw instead of going around it |

Under it, `robot/start.sh` starts the robot stack, the robot server, the eyes service and the app
on Pupper's own screen (its mic and speaker): that kiosk is the default. The app opens as a maximized window
with no address bar, and the desktop's top panel stays visible, so its **Wi-Fi menu still works while Pupper
runs** (to join a new network). `PUPPER_KIOSK_FULLSCREEN=on robot/start.sh` covers the whole screen instead,
as it used to (then a network can only be joined with Pupper stopped). `robot/wifi.sh` joins one from a
terminal or over SSH/Tailscale, running or not: `robot/wifi.sh` lists the networks in range,
`robot/wifi.sh "Andrew"` joins a saved one, `robot/wifi.sh "Name" PASSWORD` a new one; if joining fails it
goes back to the network it was on. Nothing in it moves the robot.

**Changing networks while it runs.** Gemini Live is one long connection from the app, and when Pupper's network
changes (campus Wi-Fi to a hotspot) or drops for a while (an iPhone hotspot sleeps when its screen locks), it dies
without the app noticing: on 2026-12-02 Pupper heard nothing after moving to the hotspot. So `robot/kiosk.py`
watches the network (`robot/netwatch.py`): when Pupper's address changes, or Google's API answers again after
two checks (20 s) without it, it reloads the app (after 6 s for a new network to settle; at most once in 20 s),
and presses WAKE PUPPER again as usual. The kiosk log says why: "kiosk: reloading the app: the network changed
(...)". Tests: `python3 lab/test.py kiosk`.
`robot/start.sh --no-kiosk` leaves the screen alone, for debugging from a laptop: wait for
`[3/3] ready`, then `ssh -N -L 8000:localhost:8000 pi@pupper5.local`, open http://localhost:8000,
open **Settings**, paste your key and press **WAKE PUPPER**. The debug view shows every tool call
and its result.

The e-stop is the gamepad's right stick (press it): it relaxes the motors, whatever Gemini is
doing.

Things to try: "sit, and give me your paw", "other paw", "stand up", "walk in a
square", "follow me", "I'm deaf" (then knock on a table).

Debugging: `tail -f /tmp/gemini-pupper/server.log` (your `lab/` code) and
`/tmp/gemini-pupper/robot.log` (ROS 2); `curl localhost:8000/system/mode` shows the real state.

IMU heading check: `python3 robot/imu_heading.py` (robot stack running, ROS 2 sourced as in
`robot/start.sh`) prints the IMU's yaw as a compass heading, its noise and the body tilt, twice a
second. It only listens to `/imu_sensor_broadcaster/imu` and never moves the robot. The IMU's
rotation vector is magnetometer-fused, so it may work as a compass; the motors may spoil that.
Press Enter while Pupper faces north (by a phone's compass), then point it N, E, S, W lying, standing
and walking, and compare.

### With uv, and the Mac's mic as Pupper's mic

Python packages go in a uv venv that still sees ROS 2 (numpy stays at 1.26, which ROS 2 Jazzy
needs, and so do the Hailo's Python bindings: on 2026-12-02 a `pip install mediapipe` pulled numpy 2.4.6 and the
Hailo detector failed on every frame, "Input buffer size 0 is different than expected", so `find` saw nothing.
`vision/requirements.txt` and `run_pupper.sh` now pin `numpy<2`; to repair a Pupper:
`python3 -m pip install --user --break-system-packages "numpy==1.26.4"`, then restart):

```bash
uv venv --system-site-packages --python /usr/bin/python3 && uv pip install -r requirements.txt   # once, on the Pupper
```

No mic on Pupper? Make the Mac's mic Pupper's mic. On the Mac, in this repo, **first** (the app picks
its mic when it starts), and leave it running:

```bash
uv run mac_mic.py pi@<pupper>          # ffmpeg -> ssh -> robot/laptop_mic.sh; needs brew install ffmpeg
```

It opens a push-to-talk page (http://localhost:8765): hold the button or the space bar to talk.
The rest of the time Pupper hears silence, so it never hears its own voice come back through the
Mac (that echo made it answer itself, drift into other languages and play tricks nobody asked
for). "Keep mic open" leaves it on, for deaf mode's sounds and the collapse demo's "I'm okay".

`robot/start.sh`'s live view shows what Gemini heard you say (`server INFO heard '...'`, from the
app's input transcript through `POST /heard`) next to each tool call, so a misheard command shows up
as words. `robot/stop.sh` also ends the Mac's mic stream: start `mac_mic.py` again before each start.

Then on the Pupper: `uv run --no-project robot/start.sh > ~/log1.txt 2>&1`. It holds the terminal
once everything is up; Ctrl+C there (or the SSH session closing) stops everything. Keep the Mac next to
Pupper: it is where Pupper hears from (its voice and beeps still come from its own speaker).
Ctrl+C on the Mac, or `robot/stop.sh`, puts the Pupper's own default mic back.

### Slow Wi-Fi

If Pupper answers seconds after you stop talking while deaf mode's sound alerts (which never leave
the Pi) stay quick, the Wi-Fi uplink is the bottleneck. At a venue Pupper's uplink measured
2-4 Mbit/s with 5-15 % packet loss, and three things share it while Pupper listens:

- **Gemini Live**: your voice (16 kHz PCM, continuous) and one camera frame a second, over one
  WebSocket, so a big frame delays the words behind it. The app scales frames to 512 px on the long
  side before sending (`LIVE_FRAME_PX` in `web/services/geminiLive.ts`); **Settings → Enable Vision**
  off stops the frames altogether. The session also ends a turn after about 0.6 s without speech
  (`realtimeInputConfig` there, end sensitivity high) rather than waiting for a quiet a noisy room
  never gives.
- **Collapse watch**: one frame about every 2 s to `gemini-3.5-flash-lite`, shrunk to 512 px (`MAX_PX` in
  `vision/gemini_vision.py`). "Stop watching for falls" turns it off for the session.
- **The eyes service**: a frame every 5 s while idle, about one a second while a search runs, to the
  eyes' model through Google's API (only while `find` is looking for something the detector can't name). `PUPPER_EYES_GEMMA=off ./run_pupper.sh` keeps the
  detector and depth and sends nothing.

To see it: `curl -s localhost:8000/camera/raw | wc -c` is one raw frame; `cat
/sys/class/net/wlan0/statistics/tx_bytes` twice, 10 s apart, is what actually leaves (with the app
connected and nobody talking, expect tens of KB/s, not hundreds); `ping <router>` with loss or swings over 100 ms
is the Wi-Fi itself, which no setting fixes: move Pupper nearer an access point or onto a phone's
hotspot.

## Testing without the robot

```bash
python3 -m pip install --user google-genai pyyaml
python3 lab/test.py            # every check, on a fake robot: the lab's, then each mode's
python3 lab/test.py todo9      # one TODO
python3 lab/test.py deaf       # deaf mode (robot/test_deaf_mode.py)
python3 lab/test.py blind      # blind mode (robot/test_blind_mode.py); one group: blind find
python3 lab/test.py collapse   # collapse watch (robot/test_collapse.py)
python3 lab/test.py nav        # navigation (robot/test_navigation.py: a simulated world with obstacles, GPS, routes, a scripted Gemini)
python3 lab/test.py guide      # guide mode (robot/test_guide.py: a simulated room, and the person on the handle behind Pupper)
python3 lab/test.py eyes       # the eyes service's loops (robot/test_eyes.py: fake models; needs numpy and Pillow)
python3 hearing/test_signal.py # the sound detector's signal chain (needs numpy and scipy)
python3 lab/chat.py            # your prompt and tools, on a fake robot: nothing moves
python3 lab/chat.py --show     # print every tool description as Gemini reads it, then chat
python3 lab/chat.py --robot    # your tools on the real Pupper (robot server running): it moves!
```

`chat.py` needs a Gemini key in `GEMINI_API_KEY` or `~/.config/gemini-pupper/api_key`.

### The whole app on your laptop (voice and face), with a fake robot

```bash
./run_local.sh                 # then open http://localhost:8000
PORT=8080 ./run_local.sh       # if 8000 is taken
./run_local.sh --build         # force a rebuild of the web app
```

This runs the real robot server, your `lab/` tools and prompt, and the web app on
your laptop; only ROS is replaced by the fake robot from the tests, so **nothing moves**: every
motion is printed instead (`[fake robot] legs: gemini_walk took over`, `[fake robot] walking
vx=0.4 ...`). Open the page, go to **Settings**, paste your Gemini key, press **WAKE PUPPER**, and
talk through your laptop's mic (allow mic and camera when Chrome asks). It builds the web app
first if needed (needs Node.js), and needs `fastapi uvicorn psutil pydantic pyyaml`; on NixOS,
without python3/npm, it reruns itself in a `nix-shell` that has them. Deaf mode needs the Pupper's
sound detector (PipeWire), so here it says it can't start.

| You changed | Then |
| --- | --- |
| `lab/prompt.md` | try it in text, then reconnect in the app (no restart) |
| a `.py` file in `lab/` | `python3 lab/test.py`, then `robot/stop.sh && robot/start.sh` |
| a trick (`get_trick.py` or a `trick.yaml`) | `robot/stop.sh && robot/start.sh` |

## Tricks

Every trick is a policy, so the robot is always in one simple state: locomotion, one trick, motors
idle, or fallen. Each folder under `tricks/` with a `trick.yaml` is a trick Gemini can play
(`robot/tricks.py` lists the fields). A playback trick plays one motion once; an interactive
trick is a state Pupper stays in, with `actions` Gemini can request and an `exit_clip` that
stands back up. A `replaced_by` field hides a trick while another installed trick covers it.

`sit_stay_shake` is the policy we trained for Lab 6 (Part 5) with
[pupper-mjlab](https://github.com/cs123-stanford/pupper-mjlab); the others come with the course
repo. There is no spider trick here. A new trick policy needs a TA's OK (score + simulation
viewer) before its first run on the robot. To fetch one from W&B (the Pupper must be logged in,
`wandb login`):

```bash
python3 robot/get_trick.py <entity>/mjlab/<run-id> --name sit_stay_shake
```

## Connecting to the Pupper

- Host: `pupper5.local` (hostname `pupper5`, Raspberry Pi 5, Debian Bookworm aarch64)
- User: `pi` (the password is the one set when the Pupper was imaged; ask your TA)

```sh
ssh pi@pupper5.local
```

The laptop and the Pupper must be on the same network for `.local` (mDNS) to resolve. To skip the
password from then on, set up key-based login once: `ssh-copy-id pi@pupper5.local`.

## Deaf mode

`lab/deaf_mode.py`, `hearing/`, and the red alert screen in the web app. It is added to Lab 6, like
blind mode and collapse watch.

**Turning it on.** The prompt has Gemini call `deaf_mode(enabled=true)` when the person says they
are deaf or hard of hearing, or asks for deaf mode, and `deaf_mode(enabled=false)` when they ask
to stop. It is only for people who can't hear: someone who is blind or has low vision hears the
doorbell themselves, so the prompt and the tool description tell Gemini not to turn it on for them.
It is off at every start: tell Pupper again after a restart.

**Listening.** Deaf mode starts the robot server's sound detector (`hearing/listener.py`), which
listens through PipeWire next to the kiosk:

- **Sirens, alarms, doorbells, crashes and a baby crying:** Google's YAMNet
  (`hearing/classify.py`, AudioSet's 521 classes through LiteRT, on-device, about 1.5 ms per
  0.5 s). A siren counts from a lower score (0.2, the same bar that puts its name in the
  screen's corner) and only 3 dB over the room, because YAMNet spreads a police siren over
  several classes; and it can come back 1.5 s after a gap in its wail.
- **Knocking:** the calibrated meter's rhythm detector (`hearing/meter.py`, `hearing/detect.py`),
  with thresholds in dB above the room's noise floor; YAMNet drops knocks that were really speech.
  The meter also reports bangs and shouts, but they are not urgent: on loudness alone they gave
  too many false alarms.

**Showing.** Each urgent sound (the `URGENT` list in `lab/deaf_mode.py`) becomes an event; the web
app polls `GET /events` four times a second and turns the whole screen red with what it was
(SIREN, ALARM, DOORBELL, KNOCKING, CRASH, BABY CRYING) in big letters, even while Pupper sleeps.
It stays as long as the sound goes on: every 0.5 s YAMNet's scores go to `hearing_tick`, and once
the sound stops (after at least 1 s on the screen, so a knock can be read) a `sound_end` event
clears the screen. YAMNet listens to the last second of audio, so the screen clears about a
second after the sound stops. A different urgent sound replaces the one on the screen at once. Everyday
sounds show as a small label in the top-left corner (`GET /hearing/now`). Gemini is not told
about sounds: Pupper shows them, it doesn't talk about them. Sounds while Pupper moves are taken
for its own motors and ignored.

**The mic.** Deaf mode needs a mic plugged into Pupper (the webcam's, or a USB mic). With no mic
(PipeWire's default source is then the speaker's monitor, Pupper's own voice) the detector refuses
to start and `deaf_mode` says so, rather than listen to Pupper's own speaker.

Setup and tuning:

- **Install YAMNet (once, on the Pupper):** `python3 hearing/classify.py --install` puts LiteRT in
  its own folder and the model in `~/.config/gemini-pupper/hearing/yamnet/`, so the robot's
  Python packages don't change.
- **Thresholds:** they live in `~/.config/gemini-pupper/hearing/calibration.json`, made with the
  meter page, `python3 hearing/mic_lab.py` (kiosk stopped; open http://localhost:8001 through an
  SSH tunnel). It shows the loudness, the detections and what YAMNet hears.
- **Checks:** `python3 lab/test.py deaf` (the tool and the screen, on a fake robot), `GET /hearing`
  (the detector's state on the robot), and `python3 hearing/test_signal.py` (the signal chain).
- **Mic gain:** the kiosk browser starts with `--disable-features=WebRtcAllowInputVolumeAdjustment`,
  so its auto gain can't move the mic volume.

**Turning to show it.** If Pupper is standing still in locomotion mode when an alert comes, it
also turns one slow full circle to the left (36 deg/s for 10 s, `SPIN_S`: a normal queued turn,
so `stop` cancels it and the fall checks apply) so the red screen faces everyone in the room. The
screen stays red until the circle is done, even after a short sound (a knock) has stopped. Lying
down, in a trick, following or already moving, it doesn't move: deaf mode never stands Pupper up
on its own. While it turns, other sounds are taken for its motors and ignored, so a second alert
can be missed for those 10 s. Before the first
alert on the robot, make sure there is a clear circle around Pupper and a hand near the e-stop.

## Blind mode

`lab/blind_mode.py` (the `find` and `beacon` tools), `lab/vision.py` (the senses and the obstacle
rule), `vision/eyes.py` (the eyes service) and the debug page. For someone who is blind or has
low vision: Pupper finds a thing, walks up to it, and beeps beside it.

**Finding behind a thing** (`find(what, near="behind the trash cans")`). "Can you help me find my keys? I think they're behind
the trash cans." A fixed routine with no chance in it (`search_behind` in `lab/blind_mode.py`):

1. Look for the trash cans; not in view, turn 60 degrees and look again (the usual full circle). Told it is
   behind them, Pupper goes to them first and takes no other sighting of the keys on the way: on 2026-12-03 the
   detector took a backpack across the room for the purse. No trash cans after a full circle: the usual search.
2. Walk up to the trash cans with the usual walk-up, but stop about `BEHIND_STANDOFF_M` (1 m) in front of them,
   saying nothing and beeping nothing. How far their front face then is comes from their last box and, when the
   phone's LiDAR measures, its middle strip (`range_ahead_m`).
3. From there, by the odometry (the IMU measures the turns): walk at a slight angle (about 35 degrees) to the
   spot beside their front-left corner, `BEHIND_SIDE_M` (0.7 m) to the side of their middle, then along their
   side. 0.5 m past their front, turn 60 degrees toward them (`BEHIND_LOOK_TURN_DEG`) to face the space behind
   them, and stand up to `BEHIND_LOOK_S` (12 s) for a box of the keys there: the detector's, or the eyes'
   tracker's (Gemma, asked for "keys behind the trash cans"). Not seen, 0.5 m further and look again.
4. A box counts only if it is behind the thing (`behind_ok`): no more than 30 degrees off toward the front of the
   room, 70 toward the back, and its base within `BEHIND_NEAR_M` (1.8 m). No box, but Gemma answers yes: the keys
   are taken to be right behind the middle of the thing.
5. Seen: Pupper walks the last steps itself, by sight (`close_in`): it turns to face the box, walks at most
   half a metre, looks again, until the thing's base is `BEHIND_AT_M` (0.5 m) away. Stopped by something with the
   thing no farther than 0.75 m: that something is the thing, and Pupper is there. That is arriving: one beep, the
   leash's pulses, and collapse watch is on again. Stopped farther away (the leash in the LiDAR's view, a foot):
   it tries again, and after three stops says how far short it is instead of "reached". The generic walk-up is
   not used here: on the robot it steered by the detector's backpack.
6. Not seen: back the way it came, and the same on the right side. Still nothing: it says where it looked from,
   and stops (no roaming).

Something in the way of a leg (the obstacle rule, on every tick): Pupper stands up to `BEHIND_WAIT_S` (3 s) for
it to move, then gives that leg up. A leg stopped beside the thing still ends in a look from there (the thing
looked for is often what stopped it); stopped while still in front of it, there is no look. Starting closer
than `BEHIND_ANGLE_MIN_M` (0.8 m), or when the angled leg is stopped for 2 s (the thing was nearer than it
looked), Pupper steps straight out to the side first and then forward. Guide mode walks the same path
(`peek_behind`) with the person on the handle, the last steps included.

The path walks at 0.25 m/s at most (`BEHIND_WALK`) and has its own, wider stop margin on the depth strips (the
phone's LiDAR when it measures): 0.55 m for anything ahead (`BEHIND_STOP_M`), 0.25 m in the left or right strip
(`BEHIND_SIDE_STOP_M`). On 2026-12-03 Pupper walked into the wall beside the bin with the LiDAR showing it: the
usual rule stops 0.45 m short, too late at find's 0.4 m/s. A side it can't get to (a wall there): it tries the
other side. The last steps to the thing itself keep the usual margin.

`robot/start.sh` sets `PUPPER_BEHIND_ASSUME=on` (the demo's fixed behaviour): when the eyes give no box of the
thing from the first look spot on the left side, Pupper walks to the spot right behind the thing anyway, where
the person said it is, and reports it from "where you said". `PUPPER_BEHIND_ASSUME=off`: it looks from farther
along and from the right side, and says so when it sees nothing. `PUPPER_BEHIND_TRAVEL` (default 1) lengthens the
legs on a floor where Pupper covers less ground than its speeds say; at 0.7 on 2026-12-03 it walked into the
wall beside the bin, so it is left at 1.

The left side always comes first. It needs about 1 m of floor beside the thing and 0.5 m behind it; a wall
1 m behind it is fine. The first version (2026-12-03) stepped 1.2 m to the side at 90 degrees and then 1.9 m
ahead: on the robot the sideways step ran into the handler standing beside Pupper on the leash, and the rest
would have met the wall. The distances are at the top of `lab/blind_mode.py`. Where "behind"
comes from, in this order: Gemini's `near` argument ("behind", "past", "the other side of" a thing), the same
words inside `what`, and the person's own
words as the robot server heard them in the last 20 s (`POST /heard`, `lab/attention.py`), so the routine
runs even when Gemini calls `find(what="my keys")` and drops the rest. Each sentence is used for one search.
Like every tool call it needs "Pupper" said in the last 30 s. Tests: `python3 lab/test.py blind behind`.

While Pupper walks round the thing, collapse watch waits (as it does while guiding). The moment a search
the `find` tool started ends (the thing reached, lost or not found) collapse watch is on again with no quiet time left
(`collapse_watch.rearm`): also not the five quiet minutes after an earlier "I'm okay", and also if someone
had turned it off. An emergency already in progress is left alone, and so is go get help's own search.

While the phone's LiDAR streams, anything it measures within 0.45 m ahead stops a leg (whatever
`PUPPER_DEPTH_OBSTACLES` says), and so does a person or chair the detector names. Keep the leash and cables out
of the phone's view, and stand behind Pupper, not beside it.

**Finding** (`find(what, max_seconds)`). "Where is my cup?", "find my keys". Cheapest step first:
look (the object detector's word for a thing it has a class for, else Gemma's yes or no through
the eyes service's `POST /exists`), then a full circle in place in 60-degree steps looking after
each, then the roam. Pupper has no map, so the roam is a smart Roomba: at each stop it reads the
depth sense, scores each direction by how open it is and whether it leads somewhere new (a 1 m grid
kept by dead reckoning from the speeds sent), turns that way, walks one leg of at most 1.5 m and
looks again, until found, out of time (`max_seconds`, default 120, at most 300) or boxed in. Found,
it says so (a `[search result]` Gemini hears) and walks up to the thing: it turns toward it, walks,
slows near it, and stops at arm's length, when the thing's base reaches Lab 5's stop row
(`STOP_BOTTOM` 454 of 572, `lab/fisheye_geom.py`). Where metres are wanted from a row (how far a depth strip is
open, a thing's row after walking toward it), `fisheye_geom.floor_m` gives them from the camera as measured on
2026-12-02: the lens centre 0.15 m up while standing, and the lens model's horizon 7.4 degrees too high (toes 3 ft
ahead sat at row 339; the old 0.22 m and no offset read that as 0.73 m, and 2 m as about 1 m). The rule rows
themselves didn't move. Every walk checks the obstacle rule on every tick
and stops for anything close in the way: a thing the detector can name ("a chair is right in front
of me"), or anything the depth sense sees ("something low"). The rule runs only inside `find`; the
lab's `move`, `turn` and `arc` are unchanged. `stop` cancels a search like any job. Every box the eyes post
carries its frame's age (`frame_age_s`): on the Pi a box arrives 1-3 s after its frame was taken, and
steering on it as if it were current turned the robot past the thing and then the wrong way. The
walk-up keeps what it sent tick by tick and moves each new box on by the turning and walking done
since its frame. The debug page shows each target box's age. For a thing only Gemma can find (no detector
class), the eyes service asks about each new frame and sends a box only when two answers in a row
agree; a disagreement (common while the robot turns) or a failed request (busy, rate-limited) keeps
the robot's last box instead of clearing it, and only "not there" twice in a row clears it
(`TargetTracker` in `vision/eyes.py`; its log, `/tmp/gemini-pupper/eyes.log`, says which happened).
The walk-up turns, then stands still until a box from after the turn arrives, and gives up only
after 10 s without one. Only time spent moving counts against one move's limit (about 18 s, 7 m);
standing still to look doesn't, since on the Pi it once used up the whole 18 s and the walk gave up
2 s in. The whole walk-up, standing included, is capped at 60 s (`WALK_UP_MAX_S`). Each new box is
logged (`walk-up <thing>: box from gemma, 1.8 s old, now -23 deg ...`) in run_pupper's live view.

Close to the thing the eyes give out (it fills the view at the edge of the lens, and Gemma stops
answering), so the walk-up never walks more than 0.6 m on a box no newer one has replaced
(`BLIND_WALK_M`: it stops and looks), and once the last box put the thing close (its base at the
slow-down row or lower), a while without a new one (twice the longest recent gap between boxes, 3-10 s: with Gemma on the Pi they come 4-5 s apart) counts as arrived: "it should be right in front of me,
too close for my eyes to see now", and it beeps. Losing it far away is not an arrival: the walk-up
searches again by itself once (`RETRIES`) and tells Gemini not to ask the person. `find` runs one
search at a time: called again while one is running or queued, it says it is already looking (judged
by the robot's queue, so after a `stop` a new search is fine). The desk tests run on the fake clock
(`Wall` in `robot/test_blind_mode.py`), so boxes go stale in them as they do on the robot.

**Arriving** (since 2026-12-03, for the demo). The walk-up ends with one short rising chirp from Pupper's own
speaker (`pw-play`, else `paplay`, else `aplay`), the leash's ARRIVED cue (three slow pulses) and a green card
with the thing's name for 15 s (`ARRIVED_CARD_S`), so someone who is deaf as well knows too; Gemini says it is
right in front. It used to beep once a second for 30 s, which was too long.

**Going around.** When something that is not the thing blocks the walk-up, Pupper turns 60 degrees to the more
open side (by the depth strips; on a tie, the side the thing is on), walks up to 0.8 m with the obstacle rule on
every tick, and looks for the thing again (`DETOUR_*`, at most twice). It walks while curving toward a thing up to
35 degrees off (`WALK_WITHIN_DEG`; at 20 it stood turning a few degrees at a time). The detector must be surer of
a bed (0.6, `vision.LABEL_MIN_SCORE`): it called the demo room's carpet a bed and stopped every walk-up short.

**The beacon** (`beacon(enabled, seconds)`). "Beep so I can find you" beeps a short chirp once a second
(5-120 s, default 30); "got it" (`beacon(enabled=false)`), any motion, `stop` or the e-stop end it. While it beeps, deaf mode ignores what it hears.

**The eyes service** (`vision/eyes.py`). It fetches the raw camera frame the robot server serves
(`GET /camera/raw`) and posts to it: the COCO object detector's boxes (80 everyday classes: cup,
bottle, cell phone, chair, backpack ...) to `POST /vision/detections`, and a depth summary (Depth Anything V2 Small, ONNX) to
`POST /vision/freespace`: for five strips of the view cut by bearing, where the nearest thing
standing on the floor meets the floor, and the fisheye's image disc. For a thing the detector has
no class for (keys, a wallet, glasses) it asks Gemma. `robot/start.sh` starts it on the Pi (Gemma
through Google's API with the Gemini key; `PUPPER_EYES_GEMMA=off` for detector and depth only,
`PUPPER_EYES=off` to skip it; log `/tmp/gemini-pupper/eyes.log`). `run_pupper.sh` installs its
packages the first time.

**Its loops.** Four threads, so a slow model never holds up a fast one:

| Loop | What it does | Rate on the Pi (`robot/start.sh`) |
| --- | --- | --- |
| camera | fetches a frame, crops it to the lens disc **once** (everything else reads that crop), runs the object detector and posts the boxes | `--detect-hz 5` (the Hailo takes ~12 ms): a person stepping in front is seen within about 0.2 s |
| depth | depth on the newest frame (never one it has done): SC-Depth v3 on the Hailo-8 when its HEF is there (`--depth-on auto`), else Depth Anything V2 Small on the CPU (about a second at `--depth-size 224`). Each post carries the segmenter's latest answer if its frame is within 1.5 s (`SURFACE_REUSE_S`) | at most `--hz 10`: ~10 on the Hailo, ~1 on the CPU |
| surface | the segmenter (SegFormer-B0, Cityscapes) for navigation's grass rule, on the newest frame: its own loop, so it never slows the depth posts | `--surface-hz 2` |
| gemma | the thing `find` wants, through Google's API, on the newest frame; nothing (no request, no JPEG) while nothing is wanted | about one a second while searching |

Each post carries the age of the frame it came from, so a slow depth post never looks fresh. While idle, every
loop drops to one frame every 5 s. `curl localhost:8100/health` (on the Pi; reads only) shows each loop's real
rate and time: `camera_hz`, `detect_hz`, `depth_hz`, `surface_hz`, and `frame_ms`, `detect_ms`, `depth_ms`,
`surface_ms`. Tests: `python3 lab/test.py eyes` (fake models with real delays; needs numpy and Pillow).

**Depth on the Hailo: not usable yet, so not the default.** Pupper's chip is a **Hailo-8L**
(`hailortcli fw-control identify`), so the Hailo-8 build of SC-Depth v3 didn't load ("Invalid HEF"); the 8L build
(`scdepthv3_h8l.hef`, fetched for the right chip now) loads, but on saved field frames both of the model zoo's depth
models (SC-Depth v3 and FastDepth, trained on NYU indoor scenes through a normal lens) give a nearly flat map on
Pupper's 220-degree fisheye outdoors: FastDepth put the floor at the feet 1.35 m away and the horizon 1.57 m. The
floor-base rule reads that as a wall in every direction (on 2026-12-01 Pupper walked 5% of the time with it). So
`robot/start.sh` uses Depth Anything on the CPU (about 1 frame a second). Its input and threads are `PUPPER_DEPTH_SIZE` (224) and `PUPPER_DEPTH_THREADS` (4); `robot/demo.sh` uses 168 and 2: with everything running, 224 px on 4 threads took 2.8 s a frame (always older than the 2.5 s `find` trusts) and 168 on 2 takes 0.8 s. Standing still, `find` also takes a late summary whose frame came after it stopped (`depth_while_still`), and with no depth at all it goes by what the detector names (`detector_ranges`). `python3 vision/compare_depth.py frame.jpg ...`
compares the models on saved frames; fast, real depth needs a sensor that measures it (a LiDAR or
time-of-flight sensor) or a fisheye-suited model compiled for the 8L. `PUPPER_DEPTH_ON=hailo robot/start.sh`
tries it (fetching the HEF for the installed HailoRT: HailoRT 4.N goes with model zoo 2.(N-6)); check it first with
`python3 vision/eyes.py --image frame.jpg --depth-on hailo` against `--depth-on cpu` on saved field frames. With
depth on the CPU, the segmenter runs in the depth loop after every 2nd depth frame, never beside it: running both
at once on the Pi's CPU made depth 2.6 s old (median), and the walk went blind.

**The lens's colour cast.** Each frame's colours are evened out before any model sees them (`white_balance`):
gray-world on the ground (the lower half of the disc; the sky really is blue), only for a red or a blue cast. The
old lens left frames pink; the one fitted on 2026-12-02 leaves them deep blue (blue 2-3x green on the ground), and
the segmenter then saw neither sidewalk nor road, so the grass rule had nothing to go on (on that frame: 0%
sidewalk before, 91-100% after). A frame that is mostly green (a lawn) is left alone. Fixed colour gains at the
camera for this lens (as Lab 5 set for the old one) would be better still.

**The iPhone's LiDAR** (`vision/phone_depth.py`). An iPhone Pro (12 Pro or newer) mounted on Pupper facing forward,
tilted a little down, measures distance with its LiDAR, 10-60 times a second, in the dark too, out to about 5 m:
the fisheye's depth is a guess from one picture about once every 1.7 s. The Record3D app streams it over USB to
the Pi; the driver finds the ground in each frame (so the mount's height and tilt needn't be measured), and posts
for the middle three strips (the phone sees about +-33 deg) the nearest thing standing on the ground (from 3 cm
up within 0.5 m, to a branch at a person's head, 1.9 m) and **the nearest place the ground drops away** (from
5 cm down: a curb, stairs down, a ditch; the first drop sense Pupper has), at most 10 times a second. Farther out
both thresholds rise 6 cm a metre (6 cm at 1 m, 12 cm at 2 m), so a ramp or a cambered path isn't read as a wall
(a 5% ramp read as one 1.7 m off with a flat 3 cm); tall things count at every distance
(`POST /vision/phone`). `lab/vision.py` merges it: each strip takes the nearer of the phone's and the fisheye's, a
drop counts as something in the way, every strip neither sees is closed, and each strip keeps its own age for
the distance-walked correction. In the desk test (a wall ahead, fisheye depth every 3 s) the first 5 m took 10 s
with the phone and 31 s without. No phone posting: everything is as before.

Set up once on the Pupper: `sudo apt install usbmuxd libusbmuxd-dev libusbmuxd-tools`, then
`python3 -m venv --system-site-packages ~/.venvs/phone && ~/.venvs/phone/bin/pip install record3d`. On the
iPhone: Record3D with its live streaming (USB) feature; plug the phone into the Pi, tap "Trust", and start the
USB stream in the app. **Record3D must be on the back (LiDAR) camera**, not the front (Face ID / TrueDepth) one: on
2026-12-03 it was on the front, which sends 640 x 480 depth with no confidence, looking up and back at the wall, and
the ground came out 1.3 m down. The driver now asks which camera it is and, on the front one, posts nothing and logs
"Record3D is streaming the iPhone's front (Face ID) camera" (`--once` prints the same); switch the camera in the app.
`robot/start.sh` starts the driver (it waits for the phone; `PUPPER_PHONE=off` skips it;
log `/tmp/gemini-pupper/phone.log`). Try one frame: `~/.venvs/phone/bin/python vision/phone_depth.py --once`; `--save ~/pupper-logs/phone` also
keeps a raw frame (depth, confidence, lens) every 2 s, to tune the thresholds on real point clouds.
**Mounting it.** Ours is on its side (landscape, since 2026-12-03), 3 cm left of the middle and 8 cm behind the
front. On its side it sees more: Pupper's body blocks about 15% of the view, the ground is 0.35 m down at 18 deg, and
all three middle strips are seen (the diagonals 80-100%, enough to count alone). Record3D sends the picture turned
270 deg then, and `robot/start.sh` fixes that (`PUPPER_PHONE_ROTATION=270`; turned the other way round on its mount it
would be 90: check with `--rotation auto --once`, which prints the rotation it finds). The old upright setting (0) on
the phone on its side finds no ground and posts nothing. `robot/fixtures/phone_landscape_2026-12-03.npz` is that
frame, for the tests. Before, it was upright, and Pupper's own body filled
the bottom ~60% of its view (5 cm off, where the LiDAR can't measure: it reads that part at 0.42-0.6 m, mostly with
low confidence). So the driver leaves out every pixel the LiDAR is unsure of or reads under 30 cm in most recent
frames (`BodyMask`, learnt as it goes; `PUPPER_PHONE_MASK_BOTTOM` would also always drop that share of the raw
picture's bottom rows, which only means the bottom when the phone is upright), and finds the ground in what is left
(upright on the robot: 0.33 m down, tilted 31 deg; nothing nearer than the chair and the feet 1.1-1.5 m off;
`robot/fixtures/phone_live_2026-12-02.npz` is that frame, depth only, for the tests). Each strip's cover is what it really sees at 0.8-2 m, or what stands nearer than that in it (a strip under 60% counts only with the fisheye's). A thing close in front hides the floor beyond it: on 2026-12-03 a chair under 0.8 m away left every strip unposted, so the closer it got the less the LiDAR reported it, and `find` walked into it. Now a wall at 0.7 m or 0.5 m closes all three strips at that distance.
`robot/start.sh` sets `PUPPER_PHONE_RIGHT_M=-0.03` and `PUPPER_PHONE_FORWARD_M=-0.08`
(from the fisheye camera at the front, which every other distance on Pupper is measured from). Which way is down in
the picture Record3D sends is found by itself (`orient`: of the four rotations, the one whose ground has the most
points; re-checked every 50 frames), and anything behind Pupper's front is Pupper itself, never an obstacle. Upright
(portrait) is fine too: it then sees about 55 deg across (+-27), so it measures the center strip
all and the two diagonals' inner 40%; a diagonal it sees only partly counts together with the fisheye's (the
nearer of the two), and alone (the fisheye's depth too old) it is closed. Sideways (landscape) it sees 69 deg
across. Tilt it 10-25 deg down (it finds the ground itself; pointed at the floor, steeper than about 50 deg, it
reports no ground and posts nothing). Off Pupper's middle, tell it where it is: `PUPPER_PHONE_RIGHT_M` (metres to
the right of the middle; left is negative), `PUPPER_PHONE_FORWARD_M`, and `PUPPER_PHONE_YAW_DEG` if it doesn't
point straight ahead, e.g. `PUPPER_PHONE_RIGHT_M=-0.08 robot/start.sh`. On the robot (2026-12-02): 15 frames a
second at 256 x 192, upright, about 0.26 m up and 20 deg down on the first frame.

**CPU.** On its first run beside a test (2026-12-02) the driver took 1.4 of the Pi's 4 cores (load 19): it worked
on every frame the phone sent, at full size, with a fresh ground search each time and numpy's many maths threads,
and the fisheye's depth (lower priority) fell to one frame every ~10 s, so `guide` said "the eyes service isn't
running" and `find` only turned. Now it works on the newest frame at most 5 times a second (`PROCESS_HZ`), at half
size (`STEP`), keeps last frame's ground while it still fits (`PRIOR_KEEP`: no search), with one maths thread and the
eyes service's low priority (`nice 10`): about a quarter of the work per frame. The picture's rotation is fixed in
`robot/start.sh` (`PUPPER_PHONE_ROTATION`, now 270 for the phone on its side): on that run the automatic one once read a wall as the ground
turned 90 deg and put every obstacle in the wrong strip. Automatic (`auto`) now needs a rotation to win 3 checks in a
row by 1.5x, and a plane is the ground only with 15% of the points on it.

**The phone is the depth sense while it streams.** The fisheye's depth model (about one frame every 3-5 s on the
CPU, and over 2.5 s old is never trusted) stands down while the phone posts (`GET /vision` says `phone_live`), which
gives the Pi back about a core; it comes straight back when the phone stops (its readings over 0.6 s old). The
fisheye camera, the detector and the grass segmenter keep running: the segmenter posts its strips on its own
(`POST /vision/surface`) and they ride on the phone's, so the grass rule still applies. With no depth posts to carry it, the eyes ask `GET /vision/wanted` once a second, so Gemma still tracks what `find` and `guide` want. The two sides (+-60 deg) are
then **unknown**: still closed (never walked into), but navigation and `guide` turn in place to look at one when
nothing they have seen is open, and beside an open diagonal they leave room for the body (a step toward 30 deg turns
Pupper that way, so the phone sees the side before the body gets there). On 2026-12-03 `guide` refused a gap between
a table and a chair: every strip but one read 0 m, because the fisheye's depth was too old and the phone saw too
little of two strips. **The stream stopping**: when Record3D ends the stream, or no frame comes for 3 s (`STALL_S`),
the driver starts again as a new process (a new connection in the same process never got frames again). If the app
still says "waiting for connection", force-quit Record3D, unplug and replug the phone, and start the stream again. In Record3D's USB streaming mode nothing is sent until the red **record button** is pressed; pressing it again, or
the phone's screen locking, ends the stream (set the iPhone's Auto-Lock to Never). **The stream ending while Pupper
walks** stops it at once: the robot server watches (`watch_phone` in `lab/blind_mode.py`), and when the phone, having
streamed, sends nothing for 1.5 s (`PHONE_LOST_S`) during a `find`, a walk-up, a `guide` or a `navigate`, it stops
Pupper, shows LIDAR STOPPED and has Pupper tell the person to press record in Record3D; when frames come back it says
the LiDAR is back. (On 2026-12-03 the stream ended 2 s into a `find`, which then walked on the fisheye's detector
alone, and `guide` stood still 20 s before asking "is the phone streaming?": the fisheye's depth, 4-6 s old on the busy
Pi, is never fresh enough to walk by.) Tricks and the rest are never stopped for it, and with no phone at all (it
never posted since the server started, or `PUPPER_PHONE=off`) everything is as before.

Tests: `python3 lab/test.py phone` (simulated LiDAR frames: a floor, walls, a box, a curb down, upright coverage, a real landscape frame, the front camera refused,
an off-centre mount, pointed at the floor). The phone weighs about 200 g: check walking on the stand and slowly
before a field test, and give it a bumper.

**The detector runs on the Hailo-8** (the AI accelerator on the Pi's PCIe slot) when it can:
YOLOv8s (`/usr/share/hailo-models/yolov8s_h8.hef`, from the Pi's `hailo-all` package) takes about
12 ms a frame there, against about 210 ms for EfficientDet-Lite0 through MediaPipe on the CPU, which
is the fallback (`--detector auto`, the default; `hailo` or `cpu` to choose). It shares the chip
through HailoRT's multi-process service (`hailort.service`) and never opens it directly. A program
that holds the chip directly locks out everyone else, and the robot stack's own person detector
(`hailo_detection`, for the face's eyes) does that. While it runs, the eyes service falls back to
the CPU detector (and to none if `mediapipe` is missing). The eyes service closes the chip on every
way out, SIGTERM included: leaving without that crashed `hailort.service` on the Pupper.
**Follow mode gets the chip to itself.** The Lab 5 person follower (`follow`, `teach_route`) runs its own
model on the Hailo. With the detector on the chip as well, the follower's inferences timed out and Pupper spun in
place (2026-12-03). So while follow mode is on (`GET /vision` says `"following": true`), the eyes service closes its
Hailo detector, and opens it again when follow mode ends. If that fails, it tries again every 5 s (`REOPEN_S`).
Depth and Gemma keep running, and a CPU detector is left alone. While follow mode is on, `find` relies on Gemma.

**The camera.** The robot server serves two views of the same frame. `GET /camera/image` is the
fisheye undistorted to a normal-looking 700-pixel, 220-degree view (`robot/fisheye_converter.py`,
Lab 5's lens model): this is what Gemini sees, both Gemini Live and collapse watch's check.
`GET /camera/raw` is the frame as the camera took it (1400 x 1050), for the eyes service and the
debug page: the lens model, the image disc and the stop row above are all measured on it. The
launch file sets Lab 5's fixed white balance from `robot/camera_params.yaml`, so neither is pink.

Two fixes to the detector, both found on the debug page: "ahead" is a box's bearing within 45
degrees of straight on (`AHEAD_DEG`, the same as the depth sense), since on this fisheye the middle
half of the frame's width spans about 90 degrees each side and a person beside the robot blocked
every walk; and a box only counts if at least 55% of it is inside the image disc (`MIN_IN_LENS`),
since on the black border around the disc the detector sometimes sees one huge "person" (false
boxes were 36-45% inside, real things 62-100%).

**The debug page.** Open **http://localhost:8000/debug** (on a laptop, through the same SSH tunnel)
to see the camera live with what the rules see drawn on it: each detection's box (red: blocks a
forward walk; orange: close but off to the side; grey dashed: ignored, with the reason), the lens
disc, the depth strips (red when blocking), the stop row (green), the block row (red dashed), the
slow-down row, the edges of "ahead" (yellow) and what `find` is walking up to. Beside it: the verdict
a forward walk would get right now and which sense gave it, and tables of detections and strips.
`STOP_BOTTOM` can be changed there (380-520; lower stops farther from the thing) until the server
restarts; to keep a new value change it in `lab/fisheye_geom.py`. Keeping the page open keeps the
eyes awake. Nothing on the page moves the robot.

**Before using it on the robot.** `find` and its walk-up move the robot: clear floor, a person
watching with a hand near the e-stop, and start with `max_seconds=30` and a cup a metre away. The
one hazard the depth sense cannot see is a drop (stairs, a stage edge). Tests:
`python3 lab/test.py blind` (the rules, the walk-up and the search in simulated rooms, the LiDAR stopping mid-walk (`blind lidar`), the beacon,
the debug page).

## Collapse watch

`lab/collapse_watch.py`, `vision/gemini_vision.py`, and the flashing screen and siren in the web
app. **It moves the robot on its own**, so it falls under the safety rules: try it with Pupper on
the ground and a hand near the e-stop.

**Watching.** It is on from the moment the robot server starts (`collapse_watch(enabled=false)`
turns it off; the prompt has Gemini do that when someone asks it to stop watching for falls).
About every 2 s (`CHECK_EVERY_S` 1 s apart, each call about 1 s) the server's watcher sends Pupper's latest camera frame to Gemini
(`gemini-3.5-flash-lite`, or `$PUPPER_VISION_MODEL`; `gemini-flash-latest` thinks first and took 7-10 s a check) and asks whether a person is lying or slumped
on the floor and may have collapsed: not sitting, not on a bed or sofa, not exercising. It needs
internet and the Gemini key (`~/.config/gemini-pupper/api_key` or `$GEMINI_API_KEY`); without a
key it stays off and the server log says so. Each check is one Gemini API call, about 1,800 an
hour, and the frames go to Google (the undistorted view, at most 512 px on the long side, `MAX_PX`
in `vision/gemini_vision.py`; see [Slow Wi-Fi](#slow-wi-fi)).

**What happens.** Seen twice in a row (one odd frame isn't enough):

1. **Walk up, carefully.** One short turn or one short step at a time (at most 0.4 m, at
   0.2 m/s), each decided on a fresh camera check, stopping about 1 m from the nearest part of
   anyone's body, feet and legs included (Gemini's estimate from one frame, hence the margin). A
   step forward needs two things: Gemini saying the floor straight ahead is clear, and blind
   mode's obstacle sense (`vision.path_blocked`: the eyes service's depth and object detector)
   seeing right now. That sense is checked on every tick of the step, which stops the moment
   anything is close ahead, as `find`'s walks do. Without the eyes service, Pupper only turns to
   face them. Turns use the `move` code; the move limits, fall checks and `stop` apply to both.
   If the way isn't clear, or it can't walk (fallen over, stopped, lost sight of them), it asks
   from where it is.
2. **Ask, and wait.** The screen turns red and flashes FALL DETECTED, and Pupper says out loud, with
   the browser's own speech (`web/services/speak.ts`, so it asks even if Gemini isn't connected or
   stays quiet): "Fall detected! Is everything alright? Do you want me to call your emergency
   contact?" Gemini is told it asked, and listens. Pupper then waits for the answer for as long as
   it takes: no timer, no siren, and nobody is called on its own.
3. **The answer.** "I'm fine" / "no, don't call" (Gemini calls `emergency_response(okay=true)`)
   clears the screen, and Pupper doesn't check on anyone for 5 minutes. "Yes, call" / "I'm hurt" /
   "help" (`okay=false`) sounds the alarm: a two-tone siren (Web Audio, `web/services/siren.ts`)
   for 5 s while the screen keeps flashing, so people nearby come. It is turned down to about the
   loudness of blind mode's beep, for demos in a crowded room; `SIREN_GAIN` in that file sets it.
4. **"Calling your emergency contact".** After the alarm, the screen says CALLING CONTACT and Gemini
   says it is calling their emergency contact. **Nothing is called: that is only said.** Don't rely
   on it for a real emergency. Afterwards it waits 2 minutes before watching again.

Notes:

- The question is spoken by the app itself, so it is asked even when Gemini isn't connected; the
  answer still goes through Gemini (`emergency_response`).
- Deaf mode ignores sounds while the emergency is on the screen, so the siren isn't shown as a
  SIREN alert.
- Turns aim from where the person is across the picture, taking the undistorted view as 220 degrees wide
  (`CAMERA_HFOV_DEG`); each turn looks again, so they correct themselves.
- **Checks:** `python3 lab/test.py collapse` (on a fake robot, with a fake camera check).

## Navigation

`lab/nav_agent.py` (the navigator and the `navigate` / `navigation` tools) on `lab/navigation.py` (GPS, the
compass, Google's routes), with `GET`/`POST /gps` on the robot server. Outdoors only: GPS needs open sky.
**It moves the robot a long way on its own**, so walk beside it with the gamepad (right stick = e-stop),
and try it first on a short path with no street to cross.

**Three layers.** Google's route is the plan, not the commands:

| Layer | What it does |
| --- | --- |
| Navigator agent | Gemini with function calling (`PUPPER_NAV_MODEL`, default `gemini-3.5-flash-lite`, the Gemini key), deciding between moves and whenever the layer below reports: `follow_route` (walk the current step), `detour` (a few metres to one side), `reroute` (a new Google route from here), `look` (a question about the camera's view), `surroundings`, `wait`, `say`, `ask_person`, `finish`. It never sends a speed. Without Gemini, or when a call fails, `RuleBrain` decides by fixed rules (detour each side, then reroute, then ask); `PUPPER_NAV_BRAIN=rules` uses only the rules |
| Local planner | 20 Hz, no LLM: steers toward the subgoal (along the route, or a detour point) through what is open, by the depth strips and the detector's boxes (`choose_heading`): straight when the way is open, else the open direction nearest the goal with room for its body, keeping to one side while going around something. It walks like a person (below): about 1 m/s, slowing for what is close in the way it goes, curving around things while walking. Reports `stuck` when nothing is open for 15 s or it gets no closer for 15 s; the first two times it steps aside by itself (no decision) |
| Safety supervisor | In code, below the agent: the move limits; blind mode's obstacle stop on every tick (`vision.path_blocked`, following `PUPPER_DEPTH_OBSTACLES`: when it blocks, Pupper only turns in place); falls and the e-stop; GPS lost 20 s; a geofence 40 m around the route's line; never walking a stairs step; a crossing gate: before a step that crosses something ("Cross ...") or turns onto a named road ("onto Serra St", "onto Samuel Morris Way") Pupper stops and checks for traffic itself, and crosses only when it is clear ("toward ..." and paths, malls and axes aren't roads; see "Crossing a road" below); and a battery guard: `navigate` refuses below 30%, warns when the route is probably longer than the battery lasts (about 2% a minute of walking, plus a 15% reserve), and a walk stops and asks the person below 20%; the grass rule (below); and "arrived" only where the route ends (`finish(arrived)` is refused more than 15 m from it by GPS: `not_there_yet`; in the field Gemini said "arrived" too early) |

Outgoing calls (Gemini, Google's routes, Gemma) try IPv4 before IPv6 (`prefer_ipv4` in `robot/server.py` and `vision/eyes.py`): on a phone's hotspot the Pi gets IPv6 addresses that go nowhere, and the navigator's first Gemini call hung for a minute. GPS sentences can be GGA or RMC (GPS2IP can be set to send only RMC; RMC has no accuracy, so the rough-GPS checks don't apply to it).

Between GPS fixes (an iPhone's GPS2IP sends one every 5-6 s) the position is dead reckoned from the speeds
sent and the compass, and pulled toward each new fix. One navigation is one queued job: `stop` and the
e-stop end it. When the agent asks the person something, the job ends and the plan waits (nobody answers: it
asks once more after 20 s); `navigation(action=
"continue", reply="...")` carries their answer back (and opens a road Pupper couldn't check itself), `skip` moves past a step they
carried Pupper over (stairs), `status` says where it is, `stop` ends it. Collapse watch is held off while it
walks (people sit and lie on lawns). `navigate` refuses without the eyes service, a GPS fix good to 20 m, a
compass reading or a Maps key, and refuses a route over 2 km (probably the wrong place).

**Walking like a person** (`lab/nav_intent.py`, `follow_path`). Google's steps become intentions: a direction,
a rough length, the street, and what to do at the end ("walk south about 80 m along North-South Axis, then turn
left onto Jane Stanford Way"). `follow_path` walks that the way a person would: along the sidewalk it sees,
roughly in the step's direction, curving with the path, preferring the way with more sidewalk. GPS only nudges
it back toward the route when it is more than 8 m off (`CORRECT_M`; within that it is within GPS's own error),
and stops it at 25 m (`OFF_COURSE_M`). It hands back to the agent when the turn is close (`decision_zone_m`, a
quarter of the step, 15-30 m), at the end of a straight-on step, when the path leads well away from the route
(`path_diverges`), or when it is off course. A step goes where Pupper faces: with something close straight ahead
it turns in place toward the way on before stepping. At the destination it counts as arrived when level with it
(within 3 m) and within GPS's error (8 m) of it; farther to one side, it walks to it.

**Walking pace, without stop-and-go** (the 2026-12-01 field test: it crawled at 0.25-0.4 m/s, 393 m took 21
minutes, and it stopped, turned, second-guessed itself and stopped again, with 37 Gemini decisions on one
route). Now: **0.5 m/s** by default (`NAV_SPEED`; "slower" / "faster" step through 0.3, 0.4, 0.5, 0.65, 0.8, 1.0).
It was 1.0 for one field test, where Pupper walked into a planter wall with stale depth and broke the camera
lens; see "It never walks blind" below. The speed follows the clear space in the way it goes and straight ahead
(full at 2 m, nothing below 0.6 m: it turns instead of stepping), counting what it has walked since the depth frame
was taken (a wall seen 1.5 m off a second ago at 0.5 m/s is 1.0 m off now; a crawl at most if it has turned more than
25 deg since, as the strips point elsewhere then), never faster than it could stop in with the
depth sense's last look (clear space less 0.6 m, over that frame's age + 0.5 s), a crawl at most on a look over 2 s
old, slower in a sharp curve, and it speeds up gently (1 m/s a second). It steers by the planner's choice smoothed
(a noisy depth frame flipping the best way doesn't jerk it), and turns in place only for a change of more than 70
deg, or with something close straight ahead. The legs don't stop between one walking tool and the next, and the
obvious next steps need no decision: stuck -> step 2 m aside toward the more open side, then back to walking (twice
before the navigator is asked); only grass ahead -> step toward the side with less grass. Pupper stands still only
while the navigator really decides (a reroute, a road, a missed turn, something that stays in the way).

**Finding the turn by what it sees** (`approach_turn`, `inspect_junction`, `take_turn`, `continue_past`). Near a
turn (`follow_path`'s decision zone) Pupper walks on slowly watching the turn's side: the depth strip that looks
across at it (60 deg) reads a wall, hedge or building line beside the path (under 3 m), and a path going off shows
as a gap in it (over 3.5 m for 0.4 m of walking); side ranges may be up to 4 s old (with 1 Hz depth the
junctions in the field never got any). Within 12 m of the turn by GPS it also asks the camera about the junction
every 3 s **while walking** (Gemini, JSON: which ways there are, what they are (a path, or a driveway, which
isn't), where each starts (right beside, within 5 m, further on), whether there is a road crossing and any
street sign), so a path the camera says starts right beside it is an opening too, and the inspection usually
has an answer at hand (at most 4 s old) instead of standing still for one. At an opening, or at the GPS corner
when there is no wall to see a gap in, it looks properly; for a sharp turn with no fresh answer it first turns 45
deg toward it to look. A path that starts further on isn't this turn yet. It takes the turn only when a path is on the expected side **and** GPS puts the turn within
8 m (`TURN_GPS_M`): vision and depth say whether there is a turn, GPS whether it is this one. "Not this one"
walks on 5 m and looks again (3 times at most); more than 15 m past the corner is a missed turn (it reroutes). A
crossing or a road: it checks for traffic first (below). Without the camera, depth and GPS together decide. `take_turn` walks up to the
middle of the gap (3 m on if the camera said the path starts within 5 m; 2 m on at a corner only GPS found: in the
field it turned a few metres short, onto grass), turns by the compass, checks the way is open, and **resets its
position at the corner**,
learning how far GPS reads off so later fixes don't drag it back (`Pose.relocate`). The obvious steps happen
without a Gemini decision; the navigator is asked when it is unclear (and `RuleBrain` has the same rules).

**Turn-by-turn narration** (`lab/nav_narration.py`). While it walks, Pupper tells the person what is coming,
in their steps (about 0.75 m each, rounded): "Let's go. Head north on Lomita Mall. Then in about 80 steps, turn
left onto the path."; "In about 40 steps, turn left onto Serra Street. I'll stop there and check for
traffic."; "In about 15 steps..."; "Turn left onto the path now."; "A bench on your right."; "Something's in the
way. Going around it on the left."; "This way is blocked. Finding another way."; "Arriving in about 40 steps";
"We've arrived at ...". Street names are said in full ("Serra St" -> "Serra Street"). A thing close by is said
once while it stays in view. These cues are `nav_say` events (no display, no `for_gemini`): the web app says
them in the browser's own voice (`speakWhenQuiet` in `web/services/speak.ts`), once Gemini Live stops talking
(a turn cue waits at most 6 s, any other is dropped after 4 s), and captions them. So they are instant, word
for word, and work without Gemini; Gemini is told not to repeat them. Verbosity: `detailed` (the default:
turns, arrival, detours, things close by, and "Still on Lomita Mall, about 100 steps to go" every 50 m or a
minute on a long stretch), `normal` (no reminders), `quiet` (turns, roads and arrival only).

**Crossing a road** (`crossing_gate`, `ask_traffic`, `traffic_verdict` in `lab/nav_agent.py`). Which steps are
road steps is decided as before (the route's words, or a crossing the camera sees at a junction). What is new is
what happens there: Pupper no longer asks the person whether it is safe; it checks itself, because its wide
camera sees both ways at once and a blind person can't.

1. It stops, says "We're at Serra Street. Wait here while I check for traffic.", and faces the road, so both of
   its directions are in the 220 degree view: for a turn onto a road ("onto Serra St") or a crossing seen at a
   junction it stays as it arrived, head-on to the road; for a step that crosses ("Cross ...", "Turn left and
   cross ...") it turns in place to face across.
2. It looks, again and again. One look is two camera frames 0.7 s apart (`CROSS_FRAME_GAP_S`), sent together to
   Gemini (`PUPPER_VISION_MODEL`, JSON): is the road visible both ways, is anything moving on it (a vehicle in a
   different place in the second frame is moving; parked ones aren't), from which side, does a pedestrian signal
   say don't walk, is it clear, and how sure.
3. Traffic: "Traffic from the left. Don't cross yet. Wait here.", then "Still traffic from the left. Keep waiting." every 10 s.
   It stands still and keeps looking.
4. Clear, three looks in a row (`CLEAR_LOOKS`, each at least 0.7 sure and answered within 4 s of its frames):
   "It's clear. Crossing now.", and it walks on in the same motion, with no decision in between (a step that
   turns onto the road turns first, a second or two). One look with traffic and the count starts over.
5. No gap in the traffic for 2 minutes (`CROSS_WAIT_MAX_S`): it asks "Should I keep waiting, or stop here?". The
   answer never opens the road: on "continue" it looks again. Pupper doesn't cross into traffic it can see
   because someone said go.
6. It can't see well enough to tell, three looks in a row (`CROSS_FAILS_MAX`): no camera frame, a camera that
   sent no new frame, no Gemini key or answer, a road hidden by something parked, an unsure answer. Only then
   does it do what it did before: "I can't make sure the road is clear. Check for traffic, and tell me when
   it's safe to cross.", and the person's go-ahead opens the road.

So the gate opens on a run of clear looks, or on the person's word when Pupper couldn't see; this is in the
code, below the navigator (if the navigator asks the person early, their "it's safe" opens nothing and Pupper
still looks). "Stop" ends the wait like any walk. While it watches, `navigation(action="continue")` just answers
that it is checking.

**What this can't do yet. Read before trying it at a road.** It is tested only at the desk, with a fake camera
answer: no real road, no real traffic, and none of the numbers above are measured. The camera is 20 cm above the
ground, so a parked car, a kerb or a hedge hides the road (the model is told to say so, which sends it to asking
the person). A look takes a second or two and sees about 700 pixels across 220 degrees, so a fast car far
away may not be seen; crossing a two-lane road at 0.4 m/s takes about 20 s, far longer than the gap it checked.
It doesn't keep watching for traffic once it is crossing (the obstacle stop still stops it for a car in front
of it). It stops where GPS puts the corner, which can be a few metres short of the kerb, or past it. Its words
are spoken by the web app once Gemini Live is quiet, so "Don't cross yet" or "Crossing now" can come up to 6 s
late if Gemini is talking; Pupper itself moves at once. Which way the road lies is taken from the route (it is
not seen), so on an odd corner Pupper may face along the road; the model is asked whether it sees the road both
ways, and "no" sends it to asking the person. Until it
has been tried and tuned on a quiet road, a sighted person must be beside it with a hand on the e-stop, and
decides for themselves when to cross.

**Voice controls** (`navigation`'s actions, also while walking): "slower" / "faster" (0.5, 0.65, 0.8, 0.9, 1.0 m/s;
the planner reads it every tick), "the grass is fine" (`grass_ok`: walks on grass until the next turn), "talk
less" / "more detail" (`quieter` / `more_detail`), and "where are we?"
(`status`: "We're on Lomita Mall, heading north. In about 40 steps we turn right onto Panama Mall. About 70
steps to go."). After changing `web/`, rebuild it (`./run_pupper.sh` does; `robot/start.sh` doesn't).

**It never walks blind** (the crash of 2026-12-01, at night: depth summaries too old to use counted as "every way
2 m open", 34 of 60 walking seconds were blind, and Pupper walked into a wall at 0.6 m/s). Now the walk fails
closed: no depth summary under 2.5 s old (`DEPTH_STALE_S`) means no step forward, only turning in place; still none
after 5 more seconds, it stops with `no_depth` (the navigator waits once, then asks the person: "I can't see what's
ahead of me right now..."); `local_ranges` reads every direction as 0 m open, not 2 m, when there is no depth; the
walk to a corner (`take_turn`) stops the same way. And the depth sense's "something very close ahead" stops a step
at once in navigation, whatever `PUPPER_DEPTH_OBSTACLES` says (that setting, `off` by default in
`robot/start.sh`, is for `find` indoors, where depth saw obstacles on clear floor): outdoors a wall isn't anything
the detector can name. Named things (people, bikes, cars, benches) stop it as before.

**Never on grass** (the grass rule; every other surface is fine: concrete, brick, asphalt, plaza tile, gravel, dirt
and decomposed-granite paths, wooden bridges). In the field Pupper walked off a path into a ditch and turned onto
a lawn at a corner. The eyes service's segmenter (SegFormer-B0 trained on Cityscapes, `Surface` in
`vision/eyes.py`, about 15 MB, fetched once by `robot/start.sh`) labels each frame, and each depth strip carries
`grass_near_frac` (the ground 0.3-1 m ahead of the feet) and `grass_frac` (1-3 m ahead). A pixel is grass when the
model calls it terrain or vegetation **and** it is green: Cityscapes' "terrain" is grass and soil alike, and
campus has dirt paths. Grass at the feet closes that way to the planner (never walked into); grass 1-3 m ahead is
a soft wall (still open, but it prefers ways without it), so it curves away from a lawn while still walking; and
the supervisor never steps forward with grass right in front of its feet (it turns toward the way on instead).
Only grass ahead for 5 s, or grass alone keeping it from getting closer: `grass_ahead`. It steps toward the side
with less grass (twice by itself, once more by `RuleBrain`), then reroutes, then asks: "There's only grass ahead,
and I don't walk on grass. Can you guide me back onto the path, or say the grass is fine?" "The grass is fine"
(`navigation(action="grass_ok")`, or a reply saying so) lifts the rule until the next turn; it is also lifted on
a road step checked clear or approved (a crossing). No grass data (no segmenter, or its answer older than 1.5 s): the rule
stands aside. `PUPPER_GRASS=off robot/start.sh` skips the segmenter and the rule. Dry brown grass won't count as
grass (the colour check). To see what it sees: `python3 vision/eyes.py --image frame.jpg` prints each strip's
grass at the feet and ahead. The old sidewalk-only rule (walk only where the model sees sidewalk, which also kept
Pupper off brick and plazas) is off unless `PUPPER_SIDEWALK_ONLY=on`.

**The field log.** `robot/start.sh` sets `PUPPER_NAV_LOG_DIR=~/pupper-logs` (it survives a reboot; `/tmp` doesn't):
`nav-YYYYMMDD.jsonl` gets a line a second while walking (the speed and turn sent, heading, GPS and its age, how old
the depth frame is, the depth ranges, the grass numbers, and *why* it slowed or stopped: "something 1.1 m ahead",
"depth 1.4 s old", "grass at my feet", "turning toward the way", ...), one per navigator call with its result and
whether it was decided (`auto`, `RuleBrain`, `GeminiBrain`), and every junction decision with the camera's answer
and the side ranges; `frames/` gets a camera frame every 2 s while walking (3000 a day at most), for tuning the
grass and junction thresholds on real campus pictures.

**Stairs.** Google's walking routes can't avoid stairs ("Turn right / Take the stairs" came up on the first
real route on campus). `navigate` says up front which steps take them; Pupper never walks one: the agent
reroutes once, then asks to be carried and the person says skip.

These walks are longer than one `move` may be (`MoveLimits.distance_max`, 7 m): like `find`'s roam, they are
many short ticks with the obstacle rule on each, capped per run (`JOB_MAX_S`, 900 s; 40 decisions). The
speed and turn limits are unchanged.

**Where it is: GPS.** The robot server reads NMEA when it starts: by default from an iPhone running GPS2IP whose
Personal Hotspot Pupper is on (`tcp://172.20.10.1:11123`, `PHONE_GPS` in `lab/navigation.py`), or from
`$PUPPER_GPS` (`off` for none). It no longer reads `/dev/ttyACM0` on its own: on this Pupper that is the haptic
leash's board.

| Source | How |
| --- | --- |
| iPhone with GPS2IP (the default) | in GPS2IP, turn on the TCP server (port 11123) and put Pupper on the iPhone's Personal Hotspot: no setting needed. A phone on other Wi-Fi: `PUPPER_GPS=tcp://<phone-ip>:11123` (campus Wi-Fi often blocks it). GPS2IP Lite sends a new fix only every 5-6 s (it repeats the old one in between; repeats are ignored, so a fix up to 8 s old counts, `GPS_STALE_S`), and its server stopped when the app was in the background: keep it open with the screen on |
| USB receiver (u-blox, e.g. a VK-162) | plug it into a black USB 2.0 port (USB 3 noise can stop a fix) and start with `PUPPER_GPS=/dev/ttyACM1` (or whichever port it gets; the leash is usually `/dev/ttyACM0`) |
| By hand or a phone page | `POST /gps` with `{"lat": .., "lon": .., "accuracy_m": ..}` |

`curl localhost:8000/gps` shows the fix, its age, the source's state, the compass heading and the route, and
`status`: `fix`, `no_fix` (connected, no fresh position), `not_connected` or `off`, with a line saying why. The
app's **Settings** shows the same ("GPS & compass": a green, yellow, red or gray dot, the line and the heading,
refreshed every 2 s while Settings is open) and has a **Recalibrate north** button (`POST /gps/facing_north`):
point Pupper's nose north first.

**Which way it faces: the IMU's compass, calibrated facing north at start-up.** The IMU's yaw is not fixed to
north across boots: north read yaw -44 deg one day and +149 deg after a later boot (measured on the robot), so a
saved offset sent Pupper nearly the opposite way. So **start Pupper facing north** (by a phone's compass): when
the robot server starts it waits for the IMU, averages the yaw over a second and takes that as north
(`calibrate_north_at_start` in `lab/navigation.py`; the server log says "compass: calibrated at start-up").
Recalibrate any time with Pupper facing north: say "you're facing north" (`navigation(action="facing_north")`)
or `curl -X POST localhost:8000/gps/facing_north`. `GET /gps` shows `north_yaw_deg` and `north_source`.
`PUPPER_NORTH_AT_START=off` keeps the saved north instead (`~/.config/gemini-pupper/heading.json`, else
`NORTH_YAW_DEG`). Clockwise still lowers the yaw (the IMU's mounting), so one offset is all it needs.

**The Google Maps key.** Not the Gemini key: a Google Cloud project with billing on and the Routes API
enabled (Google's monthly free usage covers testing), and the **Places API (New)** for names the Routes API can't
route to as an address: campus buildings like "Shriram Center" and "Huang Engineering Quad" got "no walking
route" in the field. Such a name is looked up as a place within about 3 km of Pupper (`find_place` in
`lab/navigation.py`) and routed to by its position; Gemini is told which place it found. Put the key in
`~/.config/gemini-pupper/maps_api_key` on the Pupper (or `$GOOGLE_MAPS_API_KEY`), never in the repo.
Read Google Maps Platform's Service Specific Terms before relying on it: older versions of the terms
forbade using directions for autonomous vehicle control.

**Checks:** `python3 lab/test.py nav` walks routes in a simulated world: the fake robot moves by the speeds it
sends, and the IMU, the GPS and the depth strips (from obstacles placed in the world) report back. It covers
walking around a bin, a wall that needs a reroute, the road gate (a clear road crossed unasked, waiting out traffic and going on by itself, a clear count that starts over when a car comes, traffic that never stops (and "go" not opening it), a road it can't see (and "it's safe" opening that), stop while waiting, a crossing seen at a junction), stairs, a chair that never moves, lost GPS, every narration cue in order and at the right distance, the voice controls,
walking pace with no stop on an open route, the speed cap for old depth frames, one noisy depth frame, a curving
path between lawns and a path that ends at one ("the grass is fine"), the automatic sidesteps, "arrived" 50 m
short, the camera seeing the turn while walking, the place lookup, the re-asked road question,
a scripted Gemini (each result goes back as a functionResponse), Gemini being unreachable, and stop.

## Haptic leash

While navigating, Pupper tells the person what's coming through buzzes in the leash handle, so it needn't
talk all the time. The handle holds an Adafruit Feather RP2040 ThinkInk running **MicroPython** (not
CircuitPython: the Modulino Vibro buzzer, on the STEMMA QT plug at I2C 0x38, has no pull-ups, and only
MicroPython turns on the chip's own) and a USB-C cable up the leash to the Pi carries power and serial.
A short tap at power-on says the leash is alive.

| Cue | Feels like | When |
| --- | --- | --- |
| RIGHT | 6 steady taps | the route turns right (also slight, sharp, keep, fork right) |
| LEFT | 3 tight pairs of taps | the route turns left |
| STOP | one long unbroken buzz (2 s) | Pupper stops at a road to check for traffic, or has stood 1 s because of something in the way (turning in place to find a way around counts) |
| GO | a fast flutter | Pupper saw the road clear, or has walked on 1 s after something was in the way |
| ARRIVED | 3 slow pulses | we're there |

Every timing is in `PATTERNS` in `leash/main.py`, chosen by feel holding the handle. When a person gives the
go-ahead at a road Pupper couldn't see, there is no GO: that was their call. The Feather cuts off a pattern
when a new cue comes, so the Pi waits for each to finish (`PATTERN_S`, plus 0.3 s) before sending the next:
at a road LEFT and STOP come together, and the person feels all of LEFT, then STOP. STOP drops a GO still
waiting (it is no longer true).

**How it works.** `lab/haptic_leash.py`'s `NavHaptics` (`nav_agent.HAPTIC`) decides when a cue is due, from
`lab/nav_agent.py`'s walk; a background thread sends it, one word per line over serial, so walking never waits
on USB. The Feather answers `OK RIGHT` (or `ERR ...`) at once. The leash is found by itself (an Adafruit
board that answers `PING`); a leash that isn't plugged in is only logged, and looked for again every 10 s.
`PUPPER_LEASH=off` turns it off (the tests do); `PUPPER_LEASH=/dev/ttyACM1` picks the port. Nothing here
moves the robot.

**Try it (nothing moves):**

```bash
python3 lab/haptic_leash.py ping                 # OK PING: the leash is there (no buzz)
python3 lab/haptic_leash.py right left stop go arrived   # each cue, 3 s apart
python3 leash/deploy.py                          # put leash/main.py on the Feather (backs up the old one
                                                 # to leash/backups/ and main_backup.py on the Feather)
python3 leash/deploy.py --restore FILE           # put a backup back
```

Stop anything else using the serial port before `deploy.py` (the robot server only opens it for a moment
per cue). **Checks:** `python3 lab/test.py nav` starts with the leash: which cue each step gets, STOP and GO
around obstacles and roads, no cue cut off by the next, and walks where each cue comes at the right place.

## Indoor routes

`lab/indoor_nav.py`: teach and repeat, not a map. A place inside the building is learnt once by walking there, and
walked again from the same start.

- **Teaching** (`teach_route`): `start` with the place's name records from where Pupper stands and the way it faces;
  the person walks there with Pupper in follow mode (or drives it); `door` at each door (the person says "this is a
  door"), `landmark` for a corner worth noting, `end` at the place. The walk is kept as its corners (Douglas-Peucker,
  30 cm) with the doors pinned, relative to the start, in `~/.config/gemini-pupper/routes.json`
  (`PUPPER_ROUTES_FILE`). `list` says which places it knows; `cancel` drops a teach.
- **Going** (`go_to_place`, `lead=true` by default: a person on the handle): from the same start, facing the same
  way. Each leg is navigation's local planner and supervisor (`nav_agent.drive`, with the odometry for the position
  and heading instead of GPS and the compass): it curves around people and things, slides along a wall to the next
  opening, turns to look at what it can't see, and never steps without fresh depth. Leading, it walks at guide mode's
  pace and room for the person, says "Turning left." at each corner, and buzzes the leash.
- **A door**: it walks to just before where the door was noted, faces through it and walks up slowly until something
  is 0.7 m ahead (a closed door) or 2.5 m walked (it was open). Closed: it says "Hey! I'm currently at a door, can you
  open it for me? Tell me when it is open.", buzzes STOP, and waits (asking again every 30 s, giving up after 3
  minutes and telling Gemini to ask the person). Gemini calls `door` with `open` when the person says so; Pupper then
  checks for itself (the way ahead open 1.3 m within 2 s, else "I still see the door closed in front of me"); a door
  opened without a word is seen too. Through the doorway it goes slowly with the door frame's narrower room (0.9 m
  ahead, 0.2 m beside, only straight ahead setting the speed), says "We're going through a doorway now", and puts
  its position back onto the route's line there.

**Where it is** is the odometry (`robot_api`'s `odom`): dead reckoning from what the legs are told (cmd_vel_mux's
`/cmd_vel`, so follow mode and the gamepad count), with the IMU's yaw for the turning. It drifts: about a metre over
a room. The planner slides along walls to the next opening, and each doorway puts it back side to side. Never stairs
or elevators; long featureless hallways and doors that swing toward it are the risks to rehearse.

Tests: `python3 lab/test.py indoor` (a simulated floor: two rooms and a doorway with a door; teach the way to the
bathroom, then lead there with the door closed: asked, opened, through, arrived; the door opened without a word;
already open; "it's open" while still closed; odometry reading 8% short).

## Room memory

`lab/room_memory.py`: Pupper remembers what it has seen in the room and where, so a person can ask later.

- **`look_around`** turns a full circle in 45-degree steps. At each stop it remembers what the detector names (cup,
  bottle, backpack, phone, book, laptop, chair, couch ...: its distance from where its base meets the floor, Lab 5's
  rule) and asks the eyes service's Gemma what small things are in the picture (`POST /inventory` on port 8100: keys,
  a wallet, glasses, anything, with what each is on). About 8 Gemma calls; without Gemma (no key, no internet) it
  still remembers the detector's things.
- **Everything the detector names while Pupper does anything else** is remembered too: `robot/server.py` calls
  `remember_detections` on every detector post (not while turning fast: the box's direction is blurred then).
- **`where_is(what)`** moves nothing: where it saw the thing, from where Pupper stands now, what it is on (Gemma's
  words) or the nearest furniture ("by the couch"), and when. `what="everything"`: all it remembers.
- **`take_me_to(what)`** turns toward where it saw it, walks most of the way (to about 2 m, at most 5 m, the obstacle
  rule on every tick), then hands over to `find`, which looks, walks up to it and beeps. `lead=true` hands over to
  `guide` instead (the person on the handle; it only turns first).

People are never remembered (they move). The same thing seen again within 0.8 m is the same thing; at most 3 of one
kind are kept (the newest). **Where**: there is no map. The position is dead reckoning from the speeds sent
(`robot_api`'s `odom`, the IMU's yaw for the turning): good to about a metre across a room, worse after a long
walk, and moves made with the gamepad aren't counted. So `take_me_to` never claims it has arrived from memory:
`find` or `guide` does the last metres by looking. The memory lasts until the robot server restarts.

Tests: `python3 lab/test.py memory` (the simulated room: a cup and a couch the detector sees, keys only a fake
Gemma names; look around, walk away, where is, take me to the cup and beep there, the rules).

## Guide mode

`lab/guide_mode.py`: the `guide` and `guiding` tools. For a blind person holding Pupper's **short rigid handle**
(a stiff handle, like a guide dog's harness, not a floppy leash: turns reach their hand directly). "Take me to
the chair", "lead me to the door". Blind mode's `find` walks up to a thing alone and beeps; `guide` walks
there with the person behind it.

**What it does.** It looks for the thing (the detector, else Gemma), and if it isn't in view says "I don't see
the chair yet. Turning to look around. Stay with me." and turns a full circle in 60-degree steps. It never
roams with someone holding on: not found after the circle, it says so. Found, it leads at 0.25 m/s (`guiding`
slower/faster: 0.2, 0.25, 0.3), tracking the thing as `find`'s walk-up does (boxes moved on by the motion since
their frame). It stops 0.5 m short of it (`ARRIVE_M`; the person is about 0.8 m behind, `HANDLE_M`) and says
where it is from the person's side: "We're at the chair. It's straight ahead, about 2 steps in front of you,
just past me." The cues are said at once in the web app's own voice (navigation's `nav_say` events);
Gemini doesn't repeat them.

**Told where it is.** "Take me to the chair behind the trash cans": Gemini passes `near="behind the trash
cans"` (or `guide` reads it from `what` itself), and Pupper trusts the person, even when it can't see the thing
or another one is in view. It finds the landmark (the detector, else Gemma), leads there ("I see the trash
cans, straight ahead. Going there first, then to the chair behind it."), and is there when the landmark's own
strip has been closed ahead for 1 s (`LANDMARK_HOLD_S`). For "behind", "past", "beyond" or "the other side of"
it walks the same fixed path round it as `find` does (`peek_behind` in `lab/blind_mode.py`, see "Finding behind
a thing"), slowly and saying each step ("Going around the trash cans on the left. Stay with me.", "Turning right
to look behind the trash cans."): to the spot beside its front-left corner, along its side, and there it turns
to face the space behind it and looks, asking Gemma for "the chair behind the trash cans" (not just "chair"),
and walks the last steps to it itself.
Not there: back, and the same on the right. It only ever looks across the back of the landmark, never around
the room: a sighting off toward the front of the room (more than `BEHIND_FRONT_DEG`, 25 degrees) is not the
one. On 2026-12-03 the version before this turned a full circle at the trash can and led the person to a
backpack behind them. Nothing behind the landmark: it says so and stops. While leading it keeps to the one it
set off toward (by score, two chairs swap places). Collapse watch waits while guide mode walks and is on again
the moment a guide ends.
The path stops for the phone's LiDAR whenever it measures, also with `PUPPER_DEPTH_OBSTACLES=off` (`blocked_round`).
If Gemini leaves `near` out, guide reads "behind the trash cans" from the person's own words of the last 20 s, as `find` does.
For "next to", "by", "near" and the like it looks from the landmark without going around.
A gap in the depth sense (the phone losing the floor) is waited out, standing, or turning in place toward the
thing when it is off to one side; only 20 s without depth (`NO_DEPTH_S`) stops it.

**Room for the person.** The local planner is navigation's (`nav_agent.choose_heading`), asked for more room:
a direction must be open 1.2 m with 0.8 m in its neighbours (`CLEAR_M`, `SIDE_M`; a robot alone needs 1.0 and
0.5). The person walks Pupper's path a handle-length late and cuts corners; in the desk tests' corners the wider
clearance keeps them 15-45 cm off what Pupper went around, where a robot's clearance let them brush it.
Turns in place are slow (30 deg/s) and announced ("Turning left.", then a 1 s pause); curves while walking are
at most 20 deg/s. When nothing has room on both sides, it turns toward the most open side to look past it.

**Never under a table.** The camera is 22 cm up and the depth sense sees only where things meet the floor, so
between a table's legs looks clear. A table, bed, couch, bench, chair or toilet the detector sees within about
1.4 m closes its whole width, plus 15 degrees each side, to the planner and to the step-forward check
(`OVERHANG`), unless it is where we're going. Tables the detector doesn't name (a desk, a shelf, an open
cabinet door) are not covered.

**What it can't do yet.** It can't feel the handle: it doesn't know if the person let go, stopped or stumbled,
so "stop" (or the gamepad e-stop) is the only way to stop it; a dead-man button or a load cell in the handle
mount is the next step. It can't see drops (stairs, a step down). It can't go to places out of view ("the
kitchen") or take them back. Dead reckoning drifts, and nothing indoors corrects it. At most 7 m and 120 s per
guide.

**Before using it on the robot.** Not yet tried on the Pupper. Start with a sighted tester, eyes open, holding
the handle, a chair 2 m away on clear floor, someone else with a hand on the e-stop. Then one thing in the way,
then a corner, then a table between. Check that a tug on the handle doesn't trip the tilt e-stop. Only then a
blindfolded tester, with a spotter. Tests: `python3 lab/test.py guide`.

## Safety

- Test on the ground, never on a table, with a hand near the e-stop.
- Coding agents must not move the robot (`start.sh`, `chat.py --robot`, POST `curl`,
  `ros2 topic pub`), raise limits, or weaken tests without explicit approval at the robot.
- Never commit an API key. The Gemini key lives in `~/.config/gemini-pupper/api_key`.

## More

- [Peng Xu's write-up: Interactive Robot Dog with Gemini Live](docs/interactive-robot-dog.md)
- [System architecture](docs/architecture.md)
- [Notes for coding agents](AGENTS.md)
