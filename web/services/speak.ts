/**
 * Pupper says a line out loud with the browser's own speech, no Gemini needed: collapse watch's
 * "Fall detected! Is everything alright?" (App.tsx, when an event's display carries `say`), and the navigator's turn-by-turn
 * cues (an event's `data.say`, through speakWhenQuiet below).
 */
export function speak(text: string, rate = 0.9) {  // 0.9: a little slow, someone on the floor may be dazed
  if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;  // the screen still shows it
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.rate = rate;
  utterance.volume = 1;
  window.speechSynthesis.speak(utterance);
}

/**
 * The navigator's cue, said once Gemini Live has stopped talking (so the two voices don't talk over
 * each other). A "turn" cue (a turn, a road, arriving) is said anyway after TURN_WAIT_MS; any other
 * cue ("a bench on your right") is dropped after INFO_WAIT_MS, since late it is wrong.
 */
const TURN_WAIT_MS = 6000;
const INFO_WAIT_MS = 4000;
const NAV_RATE = 1.0;

export function speakWhenQuiet(text: string, priority: string, geminiSpeaking: () => boolean) {
  const started = Date.now();
  const tryNow = () => {
    const waited = Date.now() - started;
    if (!geminiSpeaking()) {
      speak(text, NAV_RATE);
    } else if (priority === 'turn' && waited >= TURN_WAIT_MS) {
      speak(text, NAV_RATE);
    } else if (priority !== 'turn' && waited >= INFO_WAIT_MS) {
      return;  // stale: drop it
    } else {
      setTimeout(tryNow, 200);
    }
  };
  tryNow();
}
