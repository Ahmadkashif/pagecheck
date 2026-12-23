"""Finding the phone number, email, postcode or code inside a transcript.

What it is: one small reader per type. Each returns the value in a fixed form
(only digits, only capitals), or nothing when no well-formed value is there.
Why it exists in a voice agent: the two ways to fail differ. "No number found"
makes the operator ask again. A complete but wrong number is saved and called,
and nobody notices.

The reader knows which type to expect, as a form field would. Letter names
written as words ("bee", "kay") are accepted from every engine.
"""
from __future__ import annotations

import re

from p13_telephony.normalize import normalize

EXACT, WRONG, MISSED = "exact", "wrong", "missed"
PHONE_DIGITS = 10
LETTER_NAMES = {
    "ay": "A", "be": "B", "bee": "B", "see": "C", "sea": "C", "cee": "C", "dee": "D", "ee": "E", "eff": "F", "ef": "F",
    "gee": "G", "aitch": "H", "jay": "J", "kay": "K", "cay": "K", "ell": "L", "el": "L", "em": "M", "en": "N",
    "pee": "P", "pea": "P", "queue": "Q", "cue": "Q", "kyu": "Q", "are": "R", "ar": "R", "ess": "S", "tee": "T",
    "tea": "T", "you": "U", "yu": "U", "vee": "V", "ex": "X", "why": "Y", "wye": "Y", "zee": "Z", "zed": "Z",
}
POSTCODE_UK = re.compile(r"[A-Z]{2}\d\d[A-Z]{2}")
POSTCODE_US = re.compile(r"\d{5}")
CODE = re.compile(r"[A-Z0-9]{6}")
LEAD_IN = re.compile(r"^.*\b(?:is|code)\b")


def read_phone(text: str) -> str | None:
    """The last run of ten digits. A leading 1 (country code) is dropped."""
    runs = re.findall(r"\d(?: \d)*", normalize(text))
    for run in reversed(runs):
        digits = run.replace(" ", "")
        if len(digits) == PHONE_DIGITS + 1 and digits[0] == "1":
            digits = digits[1:]
        if len(digits) == PHONE_DIGITS:
            return digits
    return None


def spelled(text: str) -> str:
    """Letters and digits after the lead-in ("the code is"), as one string of capitals."""
    words = LEAD_IN.sub("", normalize(text)).split()
    return "".join(LETTER_NAMES.get(w, w).upper() for w in words)


def read_postcode(text: str) -> str | None:
    value = spelled(text)
    return value if POSTCODE_UK.fullmatch(value) or POSTCODE_US.fullmatch(value) else None


def read_code(text: str) -> str | None:
    value = spelled(text)
    return value if CODE.fullmatch(value) else None


def read_email(text: str) -> str | None:
    words = re.sub(r"^.*\baddress is\b|^.*\bis\b", "", normalize(text)).split()
    joined = "".join({"dot": ".", "at": "@"}.get(w, w) for w in words)
    return joined if re.fullmatch(r"[a-z0-9.]+@[a-z0-9]+\.[a-z]+", joined) else None


READERS = {"phone": read_phone, "email": read_email, "postcode": read_postcode, "code": read_code}


# [S18] exact, wrong or missed
def judge(kind: str, truth: str, text: str) -> tuple[str, str | None]:
    found = READERS[kind](text)
    if found is None:
        return MISSED, None
    return (EXACT if found == truth else WRONG), found
