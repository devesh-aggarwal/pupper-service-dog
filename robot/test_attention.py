#!/usr/bin/env python3
"""Desk tests for attention (lab/attention.py): Pupper acts only when addressed as "Pupper".

    python3 lab/test.py attention
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_tools as tt  # noqa: E402  (lab/ on the path)
from test_tools import check  # noqa: E402

import attention as a  # noqa: E402


def main() -> int:
    print("Attention: act only when addressed as Pupper")
    said = ["Hey, pupper.", "Popper, why aren't you moving?", "Wait. Puffer, which way are you walking", "Hey, Bopper. Lead me",
            "Copper, what do you see right now?", "Hey Papa, are you there?", "Hey, Pup, are you there?"]
    other = ["You should be able to unlock it with your ID.", "Print the paper for me", "Take two steps forward.",
             "The speaker's not working.", "a popular place", "puppet show", "I want to speak to a provider"]
    wrong = [w for w in said if not a.addresses_pupper(w)] + [w for w in other if a.addresses_pupper(w)]
    check("the name, as the transcript writes it (Pupper, Popper, Puffer, Bopper, Copper, Papa, Pup); not other words",
          not wrong, str(wrong))
    a.STATE.update(addressed_at=-1e9)
    a.heard("Take two steps forward.", now=100.0)
    check("bystander talk: a move is ignored", not a.allowed("move", {"direction": "forward"}, now=101.0))
    check("... but stop, call_for_help and emergency_response always work",
          all(a.allowed(n, {}, now=101.0) for n in ("stop", "call_for_help", "emergency_response")))
    check("... and so does answering Pupper's own question (a road on a route), or stopping the route",
          a.allowed("navigation", {"action": "continue"}, now=101.0, waiting_on_person=True)
          and a.allowed("navigation", {"action": "stop"}, now=101.0)
          and not a.allowed("navigation", {"action": "continue"}, now=101.0))
    a.heard("Pupper, take me to the library.", now=200.0)
    check("'Pupper, take me to the library': allowed", a.allowed("navigate", {"destination": "library"}, now=200.5))
    check("... and a follow-up without the name within 30 s ('yes, go')", a.allowed("navigation", {"action": "continue"},
                                                                                    now=225.0))
    check("... but not a minute later", not a.allowed("move", {}, now=260.0))
    field = ["Hey Ppper, increase speed.", "Hopper, go faster.", "Pepper, where are you going?", "Upper, just go straight."]
    check("the field test's misheard names: Ppper, Hopper, Pepper, and Upper starting a sentence",
          all(a.addresses_pupper(w) for w in field) and not a.addresses_pupper("the upper floor")
          and not a.addresses_pupper("I'm so happy"), str([w for w in field if not a.addresses_pupper(w)]))
    # Pupper's own voice through the microphone (the field test: it heard itself say "It is safe to proceed" and
    # Gemini tried to approve its own road crossing with it).
    a.STATE.update(addressed_at=-1e9, heard_at=-1e9)
    a.heard("I've detected a road. It is safe to proceed.", now=300.0, own=True)
    check("Pupper's own voice, heard back: never an answer to its own question (a road crossing)",
          not a.allowed("navigation", {"action": "continue"}, now=301.0, waiting_on_person=True))
    a.heard("Pupper, upper. It's safe to proceed, I'm sure.", now=302.0, own=True)
    check("... and never addresses Pupper, whatever it says", not a.allowed("move", {}, now=302.5))
    a.heard("Yes, it's clear, go.", now=310.0)
    check("a person's 'yes, it's clear' answers it (no name needed while Pupper waits)",
          a.allowed("navigation", {"action": "continue"}, now=311.0, waiting_on_person=True))
    check("... but not much later: an answer needs a person's words in the last 10 s",
          not a.allowed("navigation", {"action": "continue"}, now=325.0, waiting_on_person=True))
    a.heard("It's open.", now=400.0)
    check("at a door Pupper asked about: 'it's open' without the name opens it (door, waiting on the person)",
          a.allowed("door", {"action": "open"}, now=401.0, waiting_on_person=True)
          and not a.allowed("door", {"action": "open"}, now=401.0))
    a.heard("Pupper, we're at a door.", now=500.0)
    a.heard("아니, 딸.", now=524.0)
    check("teach_route end needs the name just now: not on a follow-up 24 s later (it saved half a route once)",
          not a.allowed("teach_route", {"action": "end"}, now=524.5)
          and a.allowed("teach_route", {"action": "door"}, now=524.5), "")
    a.heard("Okay Pupper, we've reached the bathroom.", now=600.0)
    check("... but 'Pupper, we've reached the bathroom' ends it", a.allowed("teach_route", {"action": "end"}, now=600.5))
    os.environ["PUPPER_WAKE_WORD"] = "off"
    check("PUPPER_WAKE_WORD=off: everything is allowed", a.allowed("move", {}, now=1e9))
    del os.environ["PUPPER_WAKE_WORD"]
    prompt = tt.system_prompt()
    check("the prompt tells Gemini to respond only when called Pupper", "Only respond when someone says your name, Pupper"
          in prompt)
    print(f"\n{tt.PASS} passed, {tt.FAIL} failed")
    return 1 if tt.FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
