"""The alphanumeric test set: phone numbers, emails, postcodes and codes.

What it is: 200 clips with exact ground truth. Half are human: real Speech
Commands speakers, one speaker per clip, with ten digit recordings joined into
a phone number. Half are synthetic Kokoro voices, which cover what the human
half can't: letters, "at", "dot", "oh" and "double five".
Why it exists in a voice agent: a caller's number is useless if one digit is
wrong, and the average word error rate hides that.

Honest limits: the human voices are real but the joins are not, and synthetic
speech is clearer than a caller. The two halves are always reported apart.
Every phone number is fictional (555-0100 to 555-0199).
"""
from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from p01_phoneline.io import load_audio, write_wav
from p13_telephony import MODEL_RATE_HZ, SEED, STORE_DIR
from p13_telephony.fetch import BORROWED, ENGLISH_VOICES

HUMAN_CLIPS = 100
SYNTHETIC_COUNTS = {"phone": 40, "email": 20, "postcode": 20, "code": 20}
OWNER_PROMPTS = 20
OWNER_DIR = STORE_DIR / "owner"
DIGIT_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
GAP_MS = (60, 140)                      # silence between joined digits
TRIM_DB = 30.0                          # cut anything this far below the clip's loudest frame
TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety"}
TEENS = ("ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen")
PHONE_STYLES = ("digits", "oh", "double", "pairs")
CODE_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"      # I and O left out, as real codes do
FIRST = ("jordan", "casey", "morgan", "riley", "taylor", "avery", "quinn", "rowan", "blake", "devon")
LAST = ("miller", "okafor", "reyes", "larsen", "patel", "novak", "hughes", "tran", "webb", "castillo")
DOMAINS = ("example.com", "example.org", "example.net")
UK_AREAS = ("SW", "SE", "NW", "EC", "BS", "LS", "EH", "CF", "GL", "NE")


def fictional_phone(rng: random.Random) -> str:
    """Ten digits: an area code, then 555-01xx, the block reserved for fiction."""
    area = f"{rng.randint(2, 9)}{rng.randint(0, 8)}{rng.randint(0, 9)}"
    return f"{area}55501{rng.randint(0, 99):02d}"


def pair_words(two: str) -> str:
    tens, unit = int(two[0]), int(two[1])
    if tens == 0:
        return f"oh {DIGIT_WORDS[unit]}" if unit else "double oh"
    if tens == 1:
        return TEENS[unit]
    return TENS[tens] + (f" {DIGIT_WORDS[unit]}" if unit else "")


# [S19] one number, four ways a person might say it
def say_phone(number: str, style: str) -> str:
    area, middle, last = number[:3], number[3:6], number[6:]
    zero = "zero" if style == "digits" else "oh"

    def digits(part: str) -> str:
        return " ".join(zero if d == "0" else DIGIT_WORDS[int(d)] for d in part)

    if style == "double":
        return f"{digits(area)}, double five five, {digits(last)}"
    if style == "pairs":
        return f"{digits(area)}, {digits(middle)}, {pair_words(last[:2])} {pair_words(last[2:])}"
    return f"{digits(area)}, {digits(middle)}, {digits(last)}"


def spell(text: str) -> str:
    return " ".join(DIGIT_WORDS[int(c)] if c.isdigit() else c for c in text)


def synthetic_items(seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    items = []
    for i in range(SYNTHETIC_COUNTS["phone"]):
        number, style = fictional_phone(rng), PHONE_STYLES[i % len(PHONE_STYLES)]
        items.append({"type": "phone", "value": number, "style": style,
                      "text": f"My callback number is {say_phone(number, style)}."})
    for i in range(SYNTHETIC_COUNTS["email"]):
        first, last, domain = rng.choice(FIRST), rng.choice(LAST), rng.choice(DOMAINS)
        digits = f"{rng.randint(10, 99)}" if i % 2 else ""
        name, ending = domain.split(".")
        items.append({"type": "email", "value": f"{first}.{last}{digits}@{domain}", "style": "digits" if digits else "plain",
                      "text": f"My email address is {first} dot {last}{' ' + spell(digits) if digits else ''} at {name} dot {ending}."})
    for i in range(SYNTHETIC_COUNTS["postcode"]):
        if i % 2:
            value = "".join(str(rng.randint(0, 9)) for _ in range(5))
            items.append({"type": "postcode", "value": value, "style": "us", "text": f"The zip code is {spell(value)}."})
        else:
            tail = "".join(rng.choice("ABDEFGHJLNPQRSTUWXYZ") for _ in range(2))
            out, back = f"{rng.choice(UK_AREAS)}{rng.randint(1, 9)}", f"{rng.randint(1, 9)}{tail}"
            items.append({"type": "postcode", "value": out + back, "style": "uk",
                          "text": f"The postcode is {spell(out)}, {spell(back)}."})
    for _ in range(SYNTHETIC_COUNTS["code"]):
        value = "".join(rng.choice(p) for p in (CODE_LETTERS, "23456789", CODE_LETTERS, "23456789", CODE_LETTERS, CODE_LETTERS))
        items.append({"type": "code", "value": value, "style": "code",
                      "text": f"The confirmation code is {spell(value[:3])}, {spell(value[3:])}."})
    for i, item in enumerate(items):
        item.update(id=f"alnum-s{i:03d}", voice_kind="synthetic", voice=ENGLISH_VOICES[i % len(ENGLISH_VOICES)])
    return items


def full_digit_speakers() -> list[dict[str, list[Path]]]:
    """Official test speakers who recorded all ten digits: digit word -> files."""
    listing = BORROWED["Speech Commands"]
    speakers: dict[str, dict[str, list[Path]]] = defaultdict(lambda: defaultdict(list))
    for line in listing.read_text().split():
        word, name = line.split("/")
        if word in DIGIT_WORDS:
            speakers[name.split("_")[0]][word].append(listing.parent / line)
    return [dict(speakers[s]) for s in sorted(speakers) if len(speakers[s]) == len(DIGIT_WORDS)]


def trim(x: np.ndarray, rate_hz: int) -> np.ndarray:
    """Cut the silence at both ends, keeping 40 ms of margin."""
    from p13_telephony.telephony import FRAME_MS, frame_powers

    powers = frame_powers(x, rate_hz)
    loud = np.flatnonzero(powers > powers.max() * 10 ** (-TRIM_DB / 10))
    size, margin = rate_hz * FRAME_MS // 1000, 2
    return x[max(0, loud[0] - margin) * size:(loud[-1] + 1 + margin) * size]


# [S19] a human phone number: ten real recordings by one speaker, joined
def splice(files: list[Path], rng: random.Random) -> np.ndarray:
    parts = []
    for path in files:
        x, rate_hz = load_audio(path)
        spoken = trim(x.astype(np.float64), rate_hz)
        parts += [spoken / (np.abs(spoken).max() + 1e-9) * 0.5, np.zeros(rate_hz * rng.randint(*GAP_MS) // 1000)]
    return np.concatenate(parts)


def human_items(seed: int = SEED) -> list[dict]:
    rng = random.Random(seed + 1)
    speakers = full_digit_speakers()
    items = []
    for i in range(HUMAN_CLIPS):
        number, speaker = fictional_phone(rng), i % len(speakers)
        files = [rng.choice(speakers[speaker][DIGIT_WORDS[int(d)]]) for d in number]
        items.append({"id": f"alnum-h{i:03d}", "type": "phone", "value": number, "style": "spliced",
                      "text": " ".join(DIGIT_WORDS[int(d)] for d in number), "voice_kind": "human-spliced",
                      "voice": f"speaker {speaker + 1}", "files": files, "seed": rng.randint(0, 10 ** 9)})
    return items


def owner_items(seed: int = SEED) -> list[dict]:
    """The slot for the owner's own voice: 20 prompts, silent until recorded."""
    pool = synthetic_items(seed + 2)
    chosen = pool[:8] + pool[40:44] + pool[60:64] + pool[80:84]
    return [{**item, "id": f"alnum-o{i:03d}", "voice_kind": "owner", "voice": "owner"}
            for i, item in enumerate(chosen[:OWNER_PROMPTS])]


def build_audio(item: dict, folder: Path) -> None:
    from p13_telephony.voices import say

    path = folder / f"{item['id']}.wav"
    if not path.exists():
        x = splice(item["files"], random.Random(item["seed"])) if "files" in item else say(item["text"], item["voice"])
        write_wav(path, x, MODEL_RATE_HZ)


def record_owner(prompt: int, seconds: float) -> None:
    from p01_phoneline.player import record

    items = owner_items()
    if not 1 <= prompt <= len(items):
        raise ValueError(f"--prompt goes from 1 to {len(items)}")
    item = items[prompt - 1]
    OWNER_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Prompt {prompt} of {len(items)}. Recording now. Read this aloud:\n\n    {item['text']}\n")
    path = OWNER_DIR / f"{item['id']}.wav"
    if not record(path, seconds, MODEL_RATE_HZ):
        raise ValueError("no recorder found (arecord)")
    print(f"saved to {path.relative_to(STORE_DIR.parent.parent)}; it is never committed")
