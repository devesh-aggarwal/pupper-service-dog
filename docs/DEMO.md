# Demo script: Pupper, the service dog (3 min)

**People:** you (the presenter, wearing the DJI transmitter) and **B**, a teammate who stands still
about 2 m behind Pupper the whole time. A spotter with the gamepad (right stick = e-stop) if you have one.

**Before:** Pupper on the floor, charged, DJI receiver plugged in, transmitter on. On the Pupper run
`cd ~/pupper-service-dog && uv run --no-project robot/start.sh 2>&1 | tee -i ~/log.txt` and wait for
`ready.` and CONNECTED. 2 m of clear floor in front of Pupper. Nobody on the floor until 1:55. The **rubber duck straight in front of Pupper,
1-1.5 m away** (straight ahead, not off to the side: it walks straight to it).

Lines in quotes are said **to Pupper**. Lines in italics are said **to the audience**.

---

**0:00 - Intro**

*"Millions of people rely on service dogs, but they cost tens of thousands of dollars and take
years to train. This is Pupper, a robot service dog for people who are deaf, blind, or at risk of
falling. Everything is by voice."*

"Pupper, stand up."
→ Pupper stands.

**0:20 - Deaf**

*"First, someone who is deaf."*

"Pupper, I'm deaf."
→ Pupper turns on deaf mode and says so. Its words appear as captions on its screen.

*"Everything it says is captioned. And it listens for me."*

Knock hard on the floor 3-4 times, right next to you (the transmitter).
→ The whole screen turns red: **KNOCKING**. Pupper turns one slow circle so everyone in the room can see it.

*"Knocking, doorbells, smoke alarms, sirens, a baby crying. A sound model runs right on the robot,
so a deaf person never misses them."* (Let the circle finish, about 10 s.)

"Pupper, turn off deaf mode."

**0:55 - Blind**

*"Now someone who is blind."*

Close your eyes.

"Pupper, I'm blind. Find my rubber duck."
→ It says it sees it and is walking to it, walks up to the duck (stopping for anything in the way)
and only then beeps beside it.

*"If you can't see, a dropped thing is gone. Pupper finds it, walks to it, and beeps right next to
it so you can walk to the sound."* Walk to the beep with your eyes closed and pick up the duck.

"Got it."
→ The beeping stops.

**1:35 - Reminders**

"Pupper, remind me to take my medicine in 10 seconds."
→ It confirms.

*"Reminders reach everyone: the screen for someone who can't hear, a beep for someone who can't
see, and it says them out loud."*
→ About 10 s later: the screen turns red with the reminder (**TAKE YOUR MEDICINE**), it beeps, and it says "Reminder: take your medicine."

**1:55 - Falls**

*"Finally, the scariest one: falling. Pupper watches for falls on its own."*

Lie down flat on your back about 2 m in front of Pupper, and stay still.
→ Within about 5 s Pupper notices, walks up in short careful steps, stops about 1 m away and asks **"Fall detected! Is everything alright? Do you want me to call your emergency contact?"** The screen flashes FALL DETECTED, and it waits for your answer.

"Pupper, go get help!"
→ It turns its back on you, looks for someone **standing**, walks to **B**, sounds its siren, flashes **SOMEONE NEEDS HELP** and says "Someone has fallen and needs help, please come with me."

*"It knows the person on the floor isn't the one to fetch. It only goes to someone standing."*

**B:** "Pupper, lead me to them."
→ It turns around, finds you on the floor, and walks back to you carefully (stopping about 1 m away),
with B following. Then: **HERE THEY ARE**, and "Here they are."

Stand up.

**2:50 - Close**

*"Deaf alerts, guidance for the blind, reminders, and a dog that watches for falls and goes to get
help. That's Pupper."*

---

**Plan B for 1:55** (if go get help acts up, or hasn't had a clean dry run): stay standing and say
"Pupper, help, I fell and I can't get up!" → **HELP NEEDED** alarm, then **CALLING CONTACT** (it only says
it is calling your emergency contact; it never really calls) → "I'm okay, false alarm." → it clears.

**If anything goes wrong:** say "Pupper, stop!" (or the spotter presses the right stick). If it
doesn't react, keep the transmitter near your mouth, repeat the command short, and let Pupper finish
talking first.
