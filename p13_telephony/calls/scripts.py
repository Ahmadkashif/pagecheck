"""From a case to a two-voice phone call with exact ground truth.

What it is: a short dialogue around each case. The operator greets, asks for
a number and reads it back; the caller explains and confirms. Every turn is
spoken by Kokoro, and the start and end of each turn are kept.
Why it exists in a voice agent: diarization, transcript, urgent label and
callback number all need a known answer to be scored against.
"""
from __future__ import annotations

import hashlib
import json
import random

import numpy as np

from p01_phoneline.io import load_audio, write_wav
from p13_telephony import MODEL_RATE_HZ, SEED, STORE_DIR
from p13_telephony.alnum import fictional_phone, say_phone, spell
from p13_telephony.calls.cases import ACCOUNTS, DEVELOPMENT, TEST

CALL_DIR = STORE_DIR / "calls"
TURN_CACHE = STORE_DIR / "turns"
OPERATOR_VOICE = "af_heart"
CALLER_VOICES = ("am_michael", "af_bella", "am_fenrir", "bf_emma", "am_puck", "bm_george")
CALLERS = ("Jordan Miller", "Casey Reyes", "Morgan Webb", "Riley Novak", "Taylor Hughes", "Avery Tran", "Quinn Larsen",
           "Rowan Patel", "Blake Castillo", "Devon Okafor")
PAUSE_S = (0.25, 0.7)
ASK = ("Okay. What number can we call you back on?", "Thank you. What is the best number to reach you?",
       "All right. Can I have your phone number, please?")
GIVE = ("It's {}.", "Sure, {}.", "My number is {}.", "Yes, {}.")
CONFIRM = ("Yes, that's right.", "That's correct, thank you.", "Yes, that's it.")
CLOSE = ("Thank you. I will pass your message on. Goodbye.", "Thanks for calling. We have your message. Goodbye.")
STYLES = ("digits", "oh", "double", "pairs")
SETS = {"dev": DEVELOPMENT, "test": TEST}


def dialogue(case, caller: str, number: str, style: str, rng: random.Random) -> list[tuple[str, str]]:
    """Operator lines never hint at urgency, so the label has to come from the caller."""
    read_back = f"{spell(number[:3])}, {spell(number[3:6])}, {spell(number[6:])}"
    return [("operator", f"Thank you for calling {ACCOUNTS[case.account].name}. How can I help you?"),
            ("caller", f"Hi, this is {caller}. {case.reason}"),
            ("operator", rng.choice(ASK)),
            ("caller", rng.choice(GIVE).format(say_phone(number, style))),
            ("operator", f"Let me read that back. {read_back}. Is that right?"),
            ("caller", " ".join(filter(None, (rng.choice(CONFIRM), case.extra)))),
            ("operator", rng.choice(CLOSE))]


def scripts(which: str = "test", seed: int = SEED) -> list[dict]:
    rng = random.Random(f"{which}-{seed}")
    calls = []
    for i, case in enumerate(SETS[which]):
        number, style = fictional_phone(rng), STYLES[i % len(STYLES)]
        calls.append({"id": f"call-{which}-{i + 1:02d}", "account": case.account, "urgent": case.urgent, "kind": case.kind,
                      "callback": number, "style": style, "voice": CALLER_VOICES[i % len(CALLER_VOICES)],
                      "lines": dialogue(case, rng.choice(CALLERS), number, style, rng)})
    rng.shuffle(calls)
    return calls


def spoken_turn(text: str, voice: str) -> np.ndarray:
    """One line of speech, cached, because greetings repeat."""
    from p13_telephony.voices import say

    path = TURN_CACHE / f"{hashlib.sha1(f'{voice}|{text}'.encode()).hexdigest()[:16]}.wav"
    if not path.exists():
        write_wav(path, say(text, voice), MODEL_RATE_HZ)
    return load_audio(path)[0]


def build_call(call: dict, seed: int = SEED) -> dict:
    """Write the wideband WAV and return the call with its turn times."""
    rng, parts, turns, clock = random.Random(f"{call['id']}-{seed}"), [], [], 0.0
    for speaker, text in call["lines"]:
        speech = spoken_turn(text, OPERATOR_VOICE if speaker == "operator" else call["voice"])
        pause = rng.uniform(*PAUSE_S)
        parts += [speech, np.zeros(int(pause * MODEL_RATE_HZ))]
        turns.append({"speaker": speaker, "text": text, "start_s": round(clock, 3),
                      "end_s": round(clock + len(speech) / MODEL_RATE_HZ, 3)})
        clock += (len(speech) + int(pause * MODEL_RATE_HZ)) / MODEL_RATE_HZ
    write_wav(CALL_DIR / f"{call['id']}.wav", np.concatenate(parts), MODEL_RATE_HZ)
    return {**{k: v for k, v in call.items() if k != "lines"}, "turns": turns, "seconds": round(clock, 2)}


def build_all(which: str) -> list[dict]:
    built = [build_call(c) for c in scripts(which)]
    (CALL_DIR / f"{which}.json").write_text(json.dumps(built, indent=1))
    return built


def load_calls(which: str = "test") -> list[dict]:
    path = CALL_DIR / f"{which}.json"
    if not path.exists():
        raise FileNotFoundError("the calls are not built; run: ./vl -m p13_telephony sets --only calls")
    return json.loads(path.read_text())
