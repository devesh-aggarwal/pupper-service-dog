# Demo script: Pupper, the service dog (~10 min)

Pupper helps three kinds of people: someone who is **deaf**, someone who is **blind**, and someone who
**falls**. Everything is by voice through the push-to-talk page on the Mac.

## Roles

| Who | Does |
| --- | --- |
| **Presenter** | talks to Pupper (holds the push-to-talk button), narrates |
| **Teammate A** | the person who falls (section 5) |
| **Teammate B** | plays the sound clips (section 1), then the helper Pupper fetches (section 5) |
| **Spotter** | gamepad in hand, thumb on the right stick (e-stop) the whole time |

## Before the demo

- [ ] Battery charged (it died once). Charge between runs.
- [ ] 3 x 3 m of clear floor. A **chair**, a **backpack**, a **pill bottle** with a readable label.
- [ ] Phone with clips ready: smoke alarm, doorbell, baby crying, police siren.
- [ ] Start, in this order. Mac first:
      `uv run mac_mic.py pi@<pupper>` and wait for `laptop mic: ready`; the push-to-talk page opens.
      Then on the Pupper: `cd ~/pupper-service-dog && uv run --no-project robot/start.sh 2>&1 | tee -i ~/log.txt`.
      Wait for `ready.`; the face says CONNECTED.
- [ ] Nobody sits or lies on the floor in view until section 5: collapse watch is always on.

**Talking to Pupper:** hold the button (or space), wait half a second, say it, let go. Short commands.
**"Keep mic open"** is only for sections 1 and 5.

---

## 0. Opening (45 s)

**Presenter:** "This is Pupper, a robot service dog for people who are deaf, blind, or at risk of
falling. Everything you'll see is by voice."

| Say | Pupper |
| --- | --- |
| "Stand up." | stands |
| "What can you do?" | two sentences: sound alerts for deaf people, describing and finding things for blind people, fall response, getting help, reminders |

## 1. For someone who is deaf (2 min)

Turn **keep mic open ON**.

| Say / do | Pupper |
| --- | --- |
| "I'm deaf." | turns on deaf mode and says so; **its words are captioned on the screen** (point at it) |
| Knock hard 3-4 times on a table **next to the Mac** | whole screen red: **KNOCKING**, and it turns one slow circle so the whole room can see |
| (wait for the circle to finish, about 10 s) B plays the **smoke alarm** near the Mac | **ALARM** |
| B plays the **doorbell** | **DOORBELL** |
| B plays the **baby crying** | **BABY CRYING** |

**Presenter:** "A deaf person never misses the door, the smoke alarm or the baby. It all runs on the
robot, with a sound model on the Pi."

Turn **keep mic open OFF**. Say "Turn off deaf mode."

## 2. For someone who is blind (3 min)

| Say / do | Pupper |
| --- | --- |
| "I'm blind. What's in front of me?" | obstacles first, with clock directions: "a chair at 2 o'clock, about a meter away" |
| Hold the pill bottle up to the camera: "What does this say?" | reads the label |
| "Beep so I can find you." | beeps once a second. Presenter closes eyes and walks to it. After about 6 s: "Got it." |
| Put the chair about 1.5 m away, the backpack half in the way. "Find me a chair." | looks, turns, walks, **stops for or steers around the backpack**, walks up to the chair, beeps beside it |
| Walk to the beep, touch the chair: "Got it." | stops beeping |

**Presenter:** "It sees with a camera, an object detector and a depth model, and stops for anything
in its way."

## 3. Reminders, for everyone (45 s)

| Say | Pupper |
| --- | --- |
| "Remind me to take my pills in 30 seconds." | confirms |
| (narrate for 30 s, below) | screen red: **TAKE YOUR PILLS**, it beeps, and says "Reminder: take your pills." |

**Presenter, while waiting:** "A reminder reaches everyone: the screen for someone who can't hear,
the beep for someone who can't see, and it says it out loud."

## 4. Heel (30 s, optional)

| Say | Pupper |
| --- | --- |
| "Follow me." | walks after the presenter (walk slowly, in a straight line) |
| "Stop following." | stops, standing |

## 5. Someone collapses, and Pupper goes for help (2 min)

**Setup:** Pupper standing. Put the Mac on the floor where A will lie, about 2 m in front of Pupper,
and turn **keep mic open ON**. **B stands still about 2 m behind Pupper**, in clear view.

| Do / say | Pupper |
| --- | --- |
| **A lies down flat, face up, still**, in front of Pupper | after about 6-10 s: walks up in short careful steps, stops about 1 m away, asks **"Are you okay?"**; the screen flashes red, the alarm sounds |
| **A:** "Go get help!" | says it is getting help, **turns its back on A**, looks for someone **standing** (it ignores A on the floor), walks up to B |
| (B stays still) | at B: siren, **SOMEONE NEEDS HELP**, and "Someone has fallen and needs help, please come with me." |
| **B:** walks over to A | |

**Presenter:** "Pupper only fetches someone standing. It can tell the person on the floor from a
helper, so it never goes back to the person who fell."

*If it doesn't spot A within 20 s:* A lies fully in view, 1.5-2.5 m away, face up. Or skip to section 6.

## 6. Calling for help by voice (45 s)

The presenter **stands** next to the Mac. Turn keep mic open OFF and use the button.

| Say | Pupper |
| --- | --- |
| "Help, I fell and I can't get up!" | alarm, flashing **HELP NEEDED**, then **CALLING 911**, and it says it is calling 911 and the emergency contacts (it only says this; it never really calls) |
| "I'm okay, false alarm." | everything stops and the screen clears |

**Presenter:** "The camera can catch a fall, and the person can also just ask for help."

## 7. Close (15 s)

| Say | Pupper |
| --- | --- |
| "Lie down." | lies down |

**Presenter:** "Sound alerts for the deaf, sight for the blind, and a dog that watches for falls,
calls for help and goes to get someone. That's Pupper."

---

## Keep this order

- **Section 5 before 6.** "I'm okay" pauses collapse watch for 5 minutes, and a finished alarm
  pauses it for 2.
- **Reminders in their own beat.** A reminder's beep replaces any beep already going.
- Deaf mode's circle only happens when Pupper is **standing still**.

## If something goes wrong

| Problem | Do |
| --- | --- |
| It doesn't react | hold the button, pause, repeat louder; the face must say CONNECTED |
| It does the wrong thing | "Stop!" (or the spotter's right stick) |
| `find` takes too long | "Stop", put the chair 1 m straight ahead, ask again |
| `go_get_help` wanders | "Stop" / e-stop; B steps into its view |
| It fell over | set it upright, then "Stand up" |
| Dead or frozen | Ctrl+C on start.sh, restart mac_mic.py, then start.sh |
