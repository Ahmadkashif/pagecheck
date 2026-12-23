"""The one-page buying memo, written from results.json.

What it is: tables filled by script, and picks that follow stated rules, so
the memo changes when the results do.
Why it exists in a voice agent: a buyer needs one page, not a results folder.
"""
from __future__ import annotations

import json

from p13_telephony import OUTPUT_DIR
from p13_telephony.calls.analytics import HEADLINE_CONDITION
from p13_telephony.engines import ENGINES
from p13_telephony.report import read_results, with_interval

NOTES_FILE = OUTPUT_DIR / "memo.md"


def pick_line(purpose: str, scores: dict[str, dict], paired: dict) -> str:
    """The highest score, and every engine whose clip by clip difference from it is unclear."""
    top = paired["best"]
    close = ", ".join(ENGINES[e].label for e, d in paired["difference"].items() if not d["clear"])
    return f"| {purpose} | {ENGINES[top].label} | {with_interval(scores[top])} | {close or 'nobody'} |"


def failure_lines(examples: dict) -> list[str]:
    out = []
    for category, shown in list(examples.items())[:4]:
        e = shown[0]
        out.append(f"- **{category}.** Said \"{e['said']}\". {ENGINES[e['engine']].label} wrote \"{e['heard']}\".")
    return out


# [S27] rules first, then names
def write_memo(results: dict, latency: dict) -> str:
    calls, entities, grid = results["calls"]["scores"], results["entities"], results["grid"]
    noisy = HEADLINE_CONDITION
    paired = {**results["comparisons"][noisy], **results["calls"]["paired"][noisy]}
    numbers = {e: calls[e][noisy]["callback_exact"] for e in ENGINES}
    spelled = {e: entities[e][noisy]["synthetic all"]["exact"] for e in ENGINES}
    human = {e: entities[e][noisy]["human-spliced phone"]["exact"] for e in ENGINES}
    words = {e: {k: 1 - grid[e]["accent"][noisy]["wer"][j] for k, j in (("rate", "rate"), ("low", "high"), ("high", "low"))} for e in ENGINES}
    lines = ["# Memo: which speech engine should an answering service use?", "",
             f"All figures: 8 kHz phone audio at {noisy} of noise, percent with 95% intervals. Scripted and public clips, not your calls.", "",
             "| What you need | Highest score | Its score | Not clearly worse |", "|---|---|---|---|",
             pick_line("Callback number in a call", numbers, paired["callback"]), pick_line("Digits read by many people", human, paired["exact, human-spliced"]),
             pick_line("Emails, codes, postcodes (synthetic voices)", spelled, paired["exact, synthetic"]), pick_line("Words, accented speech (100 minus WER)", words, paired["WER, accent"]), "",
             "\"Not clearly worse\": the difference from the top engine, taken clip by clip, has an interval that touches zero.",
             "Whisper small.en heard a fixed half of the clips outside the calls, and is compared on that half.", "",
             "## Speed on one CPU thread", "", "| Engine | Times real time | Wait after the caller stops, median |", "|---|---|---|",
             *(f"| {ENGINES[e].label} | {latency[e]['rtfx']:.1f} | {latency[e]['wait_p50_s']:.2f} s |" for e in ENGINES), "",
             f"Only the streaming Zipformer writes while the caller talks: first words after {latency['zipformer_stream']['first_partial_s']:.2f} s.",
             "All engines are free to run. The cost is the computer, and nothing leaves the building. No paid API was tested.", "",
             "## How it fails", "", *failure_lines(results["failures"]["clean"]["examples"]), "",
             "## What to do whichever you pick", "",
             "1. Read every number back on the call. The operator's copy is a second chance.",
             "2. Check the length. A phone number with nine digits is a miss you can catch by counting.",
             "3. Test on 50 of your own calls before you sign anything."]
    return "\n".join(lines) + "\n"


def run_memo(args) -> None:
    path = OUTPUT_DIR / "latency.json"
    if not path.exists():
        raise FileNotFoundError("no timings yet; run: ./vl -m p13_telephony latency")
    NOTES_FILE.write_text(write_memo(read_results(), json.loads(path.read_text())))
    print(NOTES_FILE.read_text())
