# Notes for coding agents (Pupper, service dog: Lab 6 + deaf mode, blind mode, collapse watch)

This repository is our CS 123 final project: Gemini Pupper with our own Stanford
CS 123 Lab 6 (Parts 1-5: the team wrote the TODOs in `lab/part2_walk.py` ...
`lab/part5_interactive_action.py` and the rules in `lab/prompt.md`; leave that code as
the team wrote it unless asked. The one addition is blind mode's `stop_beacon()` hook in
`prepare_to_move`, `lab/part3_follow.py`) that Gemini Live talks through, plus
**deaf mode**. When a person says they are deaf or hard of
hearing, Pupper keeps listening, and an urgent sound (siren, alarm, doorbell,
knocking, crash, shouting, a baby crying) turns its whole screen red with what
it was. And **blind mode**: for someone who is blind or has low vision, `find`
looks for a thing, walks up to it and beeps beside it (`beacon`). `README.md` says what the robot does and how to run it; read it first.
Keep it that small: don't add features nobody asked for. Explain what you
change and why, and keep changes small enough to review.

## The CS 123 course site: check it first

<https://cs123-stanford.readthedocs.io/en/latest/index.html> is the CS 123
homepage. It explains everything about this robot: the theory from the
lectures (kinematics, control, locomotion, learned policies, perception) and
the practical skills from the labs (setup, ROS 2, the controllers, training
and deploying policies, Lab 6 itself). **If you are ever confused or need
clarification about how Pupper works, check this site first**, before
guessing or changing shared code.

## Keep the README current

`README.md` is the one place a person reads to learn what this repo does and
how to run it. Whenever you add or change important functionality (a new tool
or trick, a retrained policy, a new script or setup step, a changed command,
a moved folder), update `README.md` in the same change: what it does, how to
run or test it, and anything someone needs to know before using it on the
robot. Describe how things work now; keep it accurate.

## What this repo is

Pupper is a real robot dog: 12 motors, a Raspberry Pi 5, a fisheye camera.
Gemini Live (in the browser, `web/`) talks with people and calls **tools**. The
tools are Python, in `lab/`: the web app gets Gemini's prompt (`lab/prompt.md`)
and tool list from the robot server (`robot/server.py`, port 8000), and sends
every tool call back to it. Each `lab/` file has two halves: behaviors (what
the robot does: check the request, queue a job, return a Result) and the
`@tool`s Gemini calls. `robot/robot_api.py` runs the jobs one at a time and
drives the ROS 2 controllers. Trick policies are trained in pupper-mjlab
and fetched from W&B with `robot/get_trick.py`; `tricks/sit_stay_shake` is the
team's own Lab 6 policy.

| Where | What |
| --- | --- |
| `lab/prompt.md`, `basics.py`, `part2_walk.py` ... `part5_interactive_action.py` | the Lab 6 tools: walking (`move`, `turn`, `arc`), `follow`, tricks, `interactive_action`. The `TODO n` cards in these files are the lab's numbering; every TODO is written, and `python3 lab/test.py todo3` tests one |
| `lab/deaf_mode.py` | deaf mode: the `deaf_mode` tool, the urgent-sound list, the event bus and the red alert screen |
| `hearing/` | the sound detector deaf mode uses: the meter, the detector and YAMNet |
| `lab/blind_mode.py`, `lab/vision.py`, `lab/fisheye_geom.py`, `lab/debug_view.py` | blind mode: the `find` and `beacon` tools (`find(what, near="behind the chair")` walks round the thing in the way and looks behind it: a fixed routine, `search_behind`), the senses and the obstacle rule `find` walks by, Lab 5's lens model, and what the debug page (`GET /debug`) shows |
| `vision/eyes.py` | blind mode's eyes service: the object detector, depth and Gemma, posting to the robot server. Four loops on their own threads (camera + detector, depth (the Hailo's SC-Depth v3, else the CPU's Depth Anything), the segmenter for navigation's grass rule, Gemma); tests `python3 lab/test.py eyes` |
| `lab/collapse_watch.py`, `vision/` | collapse watch (on by default): someone collapsed in view -> walk up, "Fall detected! Is everything alright? Do you want me to call your emergency contact?", then wait for the answer; "yes, call" -> siren, then "calling your emergency contact" (only said: nothing is ever called) |
| `lab/nav_agent.py`, `lab/navigation.py` | navigation: `navigate` and `navigation`. A navigator agent (Gemini function calling, or `RuleBrain`) plans on Google's walking route; a local planner steers around obstacles; a safety supervisor (limits, obstacle stop, geofence, stairs, the road gate: at a road Pupper checks for traffic itself and crosses when it is clear) sits below. `navigation.py` is GPS (NMEA or `POST /gps`), the IMU's compass and the routes; tests `python3 lab/test.py nav` |
| `lab/guide_mode.py` | guide mode: `guide` and `guiding`. Lead a person holding the rigid handle to a thing in the room: blind mode's tracking, navigation's planner with room for the person, the never-under-a-table rule; tests `python3 lab/test.py guide` |
| `lab/room_memory.py` | room memory: `look_around`, `where_is`, `take_me_to`. What Pupper saw and where (the detector, Gemma's `/inventory`), by dead reckoning (`robot_api`'s `odom`); tests `python3 lab/test.py memory` |
| `lab/indoor_nav.py` | indoor routes: `teach_route`, `go_to_place`, `door`. A route taught once (follow mode), walked again with navigation's planner on the odometry; asks for closed doors to be opened; tests `python3 lab/test.py indoor` |
| `lab/haptic_leash.py`, `leash/` | the haptic leash: navigation's cues (RIGHT, LEFT, STOP, GO, ARRIVED) buzzed in the leash handle by a Feather RP2040 running MicroPython (`leash/main.py`, uploaded with `leash/deploy.py`); tested in `python3 lab/test.py nav` |
| `robot/` | the Robot API, the tool registry, the robot server, the tests, the launch files and scripts |
| `web/` | the web app (TypeScript): the face, the debug view and the Gemini Live client |
| `tricks/` | one folder per trick (`policy.json` + `trick.yaml`; `robot/tricks.py` lists the fields) |

`robot/` and `web/` are the shared base everything runs on. Change them
deliberately, say why, and keep every test passing; don't patch them to make a
symptom go away, and never weaken a test to make it pass.

## Safety rules (these override everything else)

1. **Never move the robot without an explicit OK from the person at the
   robot, right then.** That includes `robot/start.sh`, `./run_pupper.sh`,
   `python3 lab/chat.py --robot`, `curl` to any POST endpoint of the robot
   server, `ros2 topic pub`, `ros2 control switch_controllers`, and anything
   that activates a controller. Say what will happen and wait. Someone must be
   at the robot with a hand near the e-stop.
2. **Simulate first.** A new or changed motion goes through the motion report
   and the physics replay (`play_motion.py`, verdict HOLDS UP / WOBBLES /
   FALLS) before it goes anywhere near the robot. A trained policy is scored
   the same way (`play_motion.py --checkpoint`) and watched in the viewer.
3. **New trained policies need a TA's OK** before their first run on the
   robot. A badly trained contact-heavy trick can slam a paw or the body into
   the ground.
4. **Respect the limits.** Don't raise `MoveLimits`, `max_body_angle_deg`,
   joint limits, speed caps or gains to make something
   "work". Motion design reports should show IK error under 2 mm, nothing below
   the ground, joint speeds under about 15 rad/s and no joint at its limit.
5. **Heat.** The motors and the Pi get hot. If the robot is hot or a motor
   faults, stop testing and let it cool; don't retry in a loop.
6. **No secrets in files.** Never write an API key, a password or a token into
   the repo, a commit, a log or the web app. The Gemini key lives in
   `~/.config/gemini-pupper/api_key` on the robot (and in the browser's
   Settings); W&B uses `wandb login`. Hearing calibration lives outside the
   repo (`~/.config/gemini-pupper/hearing/`).

## Starting the robot

One command, on the Pupper: `./run_pupper.sh` (see `README.md`, "Running").
Everything runs on the Pupper itself, the eyes service included. It starts the
robot, so it falls under safety rule 1: only with an OK from the person at the robot.

## How to check work without the robot

- `python3 lab/test.py`: every check, on a fake robot. Run it after every
  change in `lab/` or `robot/`. It checks what the tools do, not how they are
  written. Groups: `todo1` ... `todo11`, `part1` ... `part7`, `robot`,
  `deaf` (deaf mode, `robot/test_deaf_mode.py`), `blind` (blind mode,
  `robot/test_blind_mode.py`; one of its groups: `python3 lab/test.py blind find`),
  `collapse` (collapse watch, `robot/test_collapse.py`), `nav` (`robot/test_navigation.py`),
  `guide` (guide mode, `robot/test_guide.py`), `attention` (the wake word, `robot/test_attention.py`) and
  `eyes` (the eyes service's loops, `robot/test_eyes.py`; needs numpy and Pillow).
- `python3 hearing/test_signal.py` (needs numpy and scipy): the sound detector.
- `python3 lab/chat.py`: talk to Gemini in text with the prompt and tools, on
  the fake robot (nothing moves). It shows each tool call, the reply Gemini
  hears, and what the fake robot did. Never `--robot` without an OK (see the
  safety rules).
- `./run_local.sh`: the whole app on a laptop, with the fake robot.
- In pupper-mjlab: `uv run python -m mjlab.tasks.tracking.config.pupper.tricks.sit_stay_shake`
  checks the clip code and builds the library;
  `uv run python -m mjlab.tasks.tracking.config.pupper.play_motion <motion>.npz`
  replays a motion with physics (add `--checkpoint` to score a trained policy).

## Conventions

- Every tool returns a Result (`{success, message}`), and Gemini reads the
  message word for word: it is all Gemini learns. Say what happened, or what
  was wrong *and* the limit or the real choices (the tests check for these:
  "too fast: |vx|<=1.5 m/s", "unknown trick 'x'; available: [...]"). A bare
  "too fast" leaves Gemini guessing.
- Rules are enforced on the robot, not only in the prompt: the prompt and the
  tool descriptions tell Gemini what to do; the code makes sure it happens.
- Motion goes through the queue (`robot.queue`): check now, queue a job, and
  the job checks again, acts and reports. Wait with `await robot.sleep(...)`,
  never `time.sleep`.
- Things the robot notices on its own (an urgent sound, a search result) go on
  the event bus (`lab/deaf_mode.py`), and the web app paints them on the screen.
  Blind mode's events also carry a line for Gemini (`for_gemini`), so Pupper
  says how a search went.
- Units: metres, seconds, degrees. Directions use the robot's convention:
  +y is left, and a positive turn is to the left.
- After changing a `.py` file in `lab/`, restart the server
  (`robot/stop.sh`, then `robot/start.sh`). After changing `prompt.md`,
  reconnect in the app.
- The robot is called Pupper. Gemini Pupper was created by Peng Xu (Google
  DeepMind); keep his credit in the README and the app.
