"""One written form for the reference and for every engine, before any scoring.

What it is: Whisper's published English rules for contractions, titles and
British spelling, plus our own rules for numbers. Whisper's number rules are
switched off because they drop leading zeros: "oh one four two" became "142".
Brackets go first, because Whisper's rules delete what is inside them, and
"(212) 555-0142" lost its area code.
Why it exists in a voice agent: without it an engine is punished for writing
"402" where the reference says "four oh two". That is a style, not an error.

The rules, in order: symbols to words ("@" to "at"), number words to figures,
every figure alone, spelled letters joined. The same rules run on every engine
and on the reference. P11 builds an ASR scoring kit from scratch; here the
word errors come from `jiwer`.
"""
from __future__ import annotations

import re
from functools import lru_cache

REPEATS = {"double": 2, "triple": 3}
UNITS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
        "eighty": 80, "ninety": 90}
TEENS = {"ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
         "seventeen": 17, "eighteen": 18, "nineteen": 19}
SCALES = {"hundred": 100, "thousand": 1000}
OH = ("oh", "o")


@lru_cache(maxsize=1)
def _whisper_rules():
    """Whisper's normalizer with its number step replaced by "do nothing"."""
    from whisper.normalizers import EnglishTextNormalizer

    rules = EnglishTextNormalizer()
    rules.standardize_numbers = lambda text: text
    return rules


def is_number(words: list[str], i: int) -> bool:
    return 0 <= i < len(words) and (words[i].isdigit() or words[i] in UNITS or words[i] in TENS or words[i] in TEENS
                                    or words[i] == "zero" or words[i] in REPEATS)


def cardinal(words: list[str], i: int) -> tuple[str, int]:
    """Read "two hundred and five" or "3 thousand" from position i. Returns (figures, words used)."""
    total, current, used, scaled = 0, 0, 0, False
    for j in range(i, len(words)):
        word = words[j]
        value = UNITS.get(word) or TENS.get(word) or TEENS.get(word) or (int(word) if word.isdigit() else None)
        if value is not None and (current % 100 == 0 or (word in UNITS and current % 10 == 0 and current % 100 >= 20)):
            current += value
        elif word == "hundred" and 0 < current < 100:
            current, scaled = current * SCALES[word], True
        elif word == "thousand" and 0 < current < 1000:
            total, current, scaled = total + current * SCALES[word], 0, True
        elif not (word == "and" and scaled and is_number(words, j + 1)):
            break
        used = j - i + 1
    return (str(total + current), used) if scaled else ("", 0)


# [S17] spoken numbers to figures: "double five", "forty two", "oh one", "two hundred"
def spoken_numbers(words: list[str]) -> list[str]:
    out, i = [], 0
    while i < len(words):
        word, after = words[i], words[i + 1] if i + 1 < len(words) else ""
        figures, used = cardinal(words, i) if is_number(words, i) else ("", 0)
        if used:
            out.append(figures)
        elif word in REPEATS and (after in UNITS or after in OH or after == "zero" or re.fullmatch(r"\d", after)):
            out.append(str(UNITS.get(after, after if after.isdigit() else 0)) * REPEATS[word])
            used = 2
        elif word in TENS and after in UNITS:
            out.append(str(TENS[word] + UNITS[after]))
            used = 2
        elif word in OH and (is_number(words, i + 1) or (out and out[-1].isdigit())):
            out.append("0")      # "oh" is a zero only beside another number
        elif word == "zero" or word in UNITS or word in TENS or word in TEENS:
            out.append(str({**UNITS, **TENS, **TEENS}.get(word, 0)))
        else:
            out.append(word)
        i += used or 1
    return out


def symbols_to_words(text: str) -> str:
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)             # 1,000
    text = re.sub(r"\s*@\s*", " at ", text)
    text = re.sub(r"(?<=[a-z0-9])\.(?=[a-z])", " dot ", text)     # jordan.blake, example.com
    return re.sub(r"(?<=\d)(st|nd|rd|th)\b", r" \1", text)


def join_letters(words: list[str]) -> list[str]:
    """Runs of single letters become one token, so "S W" equals "SW"."""
    text = " ".join(words)
    return re.sub(r"\b[a-z](?: [a-z]\b)+", lambda run: run[0].replace(" ", ""), text).split()


def normalize(text: str) -> str:
    """The form that WER and CER are computed on."""
    text = re.sub(r"[()\[\]<>]", " ", text.lower().replace("’", "'"))    # "(212)" must keep its digits
    text = symbols_to_words(text)
    text = re.sub(r"(?<=\d)(?=[a-z])|(?<=[a-z])(?=\d)", " ", text)
    text = _whisper_rules()(re.sub(r"(?<=\w)-(?=\w)", " ", text))
    figures = " ".join(spoken_numbers(text.split()))
    return " ".join(join_letters(re.sub(r"(?<=\d)(?=\d)", " ", figures).split()))


def bare(text: str) -> str:
    """What a careless script does: lower case and nothing else. Kept as a fault."""
    return " ".join(text.lower().split())
