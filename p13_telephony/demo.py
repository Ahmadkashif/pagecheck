"""The live demo: one urgent call from sound to verdict, then the whole table.

What it is: eight steps. One call is diarized and transcribed while you watch.
The other calls and the bake-off come from stored runs.
Why it exists in a voice agent: a supervisor believes a verdict once they have
heard the call and seen the log line behind it.
"""
from __future__ import annotations

import time

from p01_phoneline.io import write_wav
from p01_phoneline.player import play
from p13_telephony import MODEL_RATE_HZ, STORE_DIR
from p13_telephony.calls import analytics, paging
from p13_telephony.calls.verdict import FAIL, WITHIN_MIN
from p13_telephony.engines import ENGINES, load_engine
from p13_telephony.report import print_table, read_results, with_interval
from p13_telephony.run_calls import judge_all, print_qa, world

PAUSE_S = 2.0
HEADLINE = analytics.HEADLINE_CONDITION
SHOWN_ROWS = 14
OPENING_REASON = "paged an old number"          # the demo's own call has the fault that a form cannot see


class Stage:
    def __init__(self, args) -> None:
        self.args, self.number = args, 0

    def step(self, title: str) -> None:
        if self.number and not self.args.no_pause:
            time.sleep(PAUSE_S)
        self.number += 1
        print(f"\n== {self.number}. {title} ==", flush=True)

    def hear(self, x, label: str) -> None:
        print(f"{'would play' if self.args.no_play else 'playing'}: {label}", flush=True)
        if not self.args.no_play:
            play(write_wav(STORE_DIR / "made/demo.wav", x, MODEL_RATE_HZ))


def spaced(number: str | None) -> str:
    return "not heard" if number is None else f"{number[:3]}-{number[3:6]}-{number[6:]}"


def pick_call(rows: list[dict], wanted: int | None) -> int:
    if wanted is not None:
        if not 1 <= wanted <= len(rows):
            raise ValueError(f"--call goes from 1 to {len(rows)}")
        return wanted - 1
    return next(i for i, r in enumerate(rows) if r["true_reason"] == OPENING_REASON and r["agrees"])


def show_join(entry, roster) -> None:
    duty = paging.on_call(roster, entry.account, entry.started)
    print(f"call started      {entry.started:%a %H:%M}")
    print(f"on call then      {duty.person}, {spaced(duty.number)}, from {duty.start:%a %H:%M} to {duty.end:%a %H:%M}")
    for page in entry.pages:
        minutes = (page.at - entry.started).total_seconds() / 60
        right = page.number == paging.on_call(roster, entry.account, page.at).number
        print(f"page sent         {page.at:%a %H:%M}, {minutes:.0f} min later, to {page.person}, {spaced(page.number)}: {'current' if right else 'NOT the current number'}")
    if not entry.pages:
        print("page sent         none")


# [S2] the whole product in one run
def run_demo(args) -> None:
    results, stage = read_results(), Stage(args)
    if "calls" not in results:
        raise FileNotFoundError("no stored results; run: ./vl -m p13_telephony reproduce")
    calls, log, roster = world()
    stored = judge_all(args.engine, HEADLINE)
    at = pick_call(stored, args.call)
    call, entry = calls[at], log[at]
    label = ENGINES[args.engine].label

    stage.step("What a quality form sees")
    print("greeting used: yes    name taken: yes    number read back: yes    polite close: yes    score: 100 of 100")
    print("The form has no line for: did anybody get paged? Every name, number and call here is invented.")

    stage.step(f"One call, live, {HEADLINE} of noise on the line")
    stage.hear(analytics.phone_audio(call, 10.0), f"{call['id']}, {call['seconds']:.0f} s, synthetic voices")
    began = time.perf_counter()
    heard = analytics.hear_call(call, 10.0, load_engine(args.engine), whole=True)
    for line in heard["lines"]:
        print(f"{line['start_s']:6.1f} s  {line['speaker']:8s}  {line['text']}")
    print(f"{label}, who and what in {time.perf_counter() - began:.0f} s including loading")

    stage.step("Urgent or routine?")
    row = analytics.qa_row(call, heard["lines"], entry, roster)
    print(f"{'URGENT' if row['urgent'] else 'routine'}   because of: {', '.join(row['cues']) or 'no danger phrase'}")
    print(f"callback number heard: {spaced(row['callback'])}, passed on: {spaced(entry.callback_passed)}, {row['callback_check']}")

    stage.step("The join: paging log and roster")
    show_join(entry, roster)
    print(f"verdict: {row['verdict_result']}, {row['verdict_reason']}")

    stage.step(f"The QA table: every call, paged within {WITHIN_MIN:g} minutes at the current number?")
    print_qa(stored, SHOWN_ROWS)
    bad = [r for r in stored if r["verdict_result"] == FAIL]
    print(f"... {len(stored)} calls in all, {len(bad)} fail. The callback number is a separate check and never changes the verdict.")

    stage.step("The same phone number, six engines, 0 dB")
    print(f"said: {spaced(call['callback'])}")
    for engine, entry_ in ENGINES.items():
        lines = analytics.heard_calls(engine, "0 dB").get(call["id"], {}).get("lines", [])
        number, _ = analytics.callback_number(lines)
        print(f"  {entry_.label:26s} {spaced(number):14s} {'right' if number == call['callback'] else 'WRONG' if number else 'missed'}")

    stage.step("The bake-off: callback number exact, and verdicts that agree with the labels")
    scores = results["calls"]["scores"]
    print_table(["engine", *(f"number, {c}" for c in analytics.CALL_CONDITIONS), f"verdict, {HEADLINE}"],
                [[ENGINES[e].label, *(with_interval(scores[e][c]["callback_exact"]) for c in analytics.CALL_CONDITIONS), with_interval(scores[e][HEADLINE]["agrees"])]
                 for e in ENGINES if e in scores])
    print(f"yardstick: pass every call agrees on {with_interval(scores['pass every call']['any']['agrees'])} % and finds no bad call")

    stage.step("Where it is wrong")
    wrong = [r for r in stored if not r["agrees"] or r["urgent"] != r["true_urgent"]]
    for r in wrong:
        print(f"{r['id']}: label {'urgent' if r['true_urgent'] else 'routine'}, heard as {'urgent' if r['urgent'] else 'routine'}, "
              f"verdict {r['verdict_result']}, should be {r['true_result']}")
    print(f"{len(wrong)} of {len(stored)} calls. Scripted calls with clear voices: real calls will be harder.")
