"""Was this call urgent? A short list of rules anyone can read.

What it is: danger phrases taken from the accounts' instruction cards, plus
two ways to cancel one: a "no" or "not" just before it, and a sign that it is
over ("fixed yesterday", "last month"). Written on the 16 development calls,
then frozen in its own commit before any test call was scored.

A known weakness: one author wrote the rules and the test calls. Phrases that
came from a test call and not from an instruction card were taken out before
the freeze, but the author had read them.
Why it exists in a voice agent: a supervisor has to be able to ask why a call
was marked urgent and get an answer in words. P10 builds the language-model
version of such a decision.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# [S7] each rule: a name the supervisor sees, and what it looks for
DANGER = (
    ("gas or alarm", r"\b(smell\w*|leak\w*) (of |like )?gas\b|\bgas (smell|leak)\b|\bcarbon monoxide\b"),
    ("fire or burning", r"\b(smoke|fire|flames?|burning|sparks?)\b"),
    ("no heat or cooling", r"\bno (heat|heating)\b|\b(heat|heating|furnace|boiler|air conditioning)\b.{0,25}\b(out|off|dead|broke\w*|stopped|died)\b|\bfreezing\b"),
    ("water escaping", r"\b(water|pipe|ceiling|tub|bath)\b.{0,40}\b(pour\w*|burst\w*|ris\w*|flood\w*|spray\w*|gush\w*|overflow\w*|leaking)\b|\bflood\w*\b|\bburst\b"),
    ("no water or power", r"\bno (water|power|electricity)\b|\bpower\b.{0,15}\bout\b"),
    ("sewage", r"\bsewage\b|\btoilets?\b.{0,20}\bback\w* up\b"),
    ("broken lock", r"\b(broke\w*|smashed|forced)\b.{0,20}\b(lock|door|window)\b|\block\b.{0,15}\bbroken\b"),
    ("stuck in a lift", r"\b(stuck|trapped)\b.{0,30}\b(elevator|lift|car|floors?)\b|\belevator\b.{0,30}\b(stuck|trapped)\b"),
    ("open lift door", r"\bdoors?\b.{0,20}\bopen\b"),
    ("poison", r"\bpoison\w*\b"),
    ("bleeding", r"\bbleed\w*\b"),
    ("breathing", r"\b(can't|cannot|can not|trouble|hard to|struggl\w*)\b.{0,15}\bbreath\w*\b"),
    ("chest pain", r"\bchest\b.{0,20}\b(pain|tight\w*|hurts?|pressure)\b"),
    ("collapse", r"\b(collaps\w*|unconscious|passed out|seizure)\b"),
    ("birth", r"\bin labou?r\b"),
    ("bad reaction", r"\bswell\w*\b|\ballergic reaction\b"),
    ("fever in a baby", r"\b(baby|newborn|infant|weeks old)\b.{0,50}\bfever\b|\bfever\b.{0,50}\b(baby|newborn|infant)\b"),
    ("vital medicine", r"\b(out of|missed|no more)\b.{0,15}\b(insulin|heart (pills|medicine)|oxygen)\b"),
)
BLOCKED_BEFORE = re.compile(r"\b(no|not|isn't|never|nobody|without|wasn't)\b(\W+\w+){0,2}\W*$")
OVER = re.compile(r"\b(fixed|repaired|cleared|cancel|working again|last (week|month|year)|yesterday)\b")
RISK_WORDS_IN_RULE = re.compile(r"^(no|not|isn't|can't|cannot)\b")


@dataclass(frozen=True)
class Decision:
    urgent: bool
    cues: tuple[str, ...]
    cancelled: tuple[str, ...]


def tidy(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s'.?!]", " ", text.lower().replace("’", "'")))


def decide(caller_text: str) -> Decision:
    text, cues, cancelled = tidy(caller_text), [], []
    over = OVER.search(text)
    for name, pattern in DANGER:
        for found in re.finditer(pattern, text):
            sentence_start = max(text.rfind(mark, 0, found.start()) for mark in ".?!") + 1
            blocked = BLOCKED_BEFORE.search(text[sentence_start:found.start()]) and not RISK_WORDS_IN_RULE.match(found[0])
            (cancelled if blocked or over else cues).append(name)
    return Decision(bool(cues), tuple(dict.fromkeys(cues)), tuple(dict.fromkeys(cancelled)))
