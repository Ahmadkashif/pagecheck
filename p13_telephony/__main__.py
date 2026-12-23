"""Command line for every experiment: ./vl -m p13_telephony <command> --help"""
from __future__ import annotations

import argparse
import sys

from p13_telephony import OUTPUT_DIR, SETS, one_thread
from p13_telephony.bench import CONDITIONS, FRONT_ENDS
from p13_telephony.calls.analytics import CALL_CONDITIONS, HEADLINE_CONDITION
from p13_telephony.calls.verdict import WITHIN_MIN
from p13_telephony.engines import ENGINES
from p13_telephony.fetch import AMI_MEETINGS, GROUPS
from p13_telephony.telephony import NOISE_SCENES

BENCH_FAULTS = ("none", "no-normalizer", "wrong-rate", "snr-by-peak")
CALL_FAULTS = ("none", "stale-roster", "clock-skew", "swapped-speakers")
DEFAULT_ENGINE = "parakeet"


def condition(text: str) -> str:
    """Accept 10dB as well as "10 dB"."""
    return text if " " in text else text.replace("dB", " dB")


def add_data(sub) -> None:
    p = sub.add_parser("fetch", help="download models and data, pinned")
    p.add_argument("--only", choices=GROUPS)
    p.add_argument("--list", action="store_true", help="show what is here, download nothing")
    p = sub.add_parser("sets", help="build the three test sets and the calls")
    p.add_argument("--only", choices=(*SETS, "calls"))
    p = sub.add_parser("record", help="your own voice for the alphanumeric set")
    p.add_argument("--list", action="store_true")
    p.add_argument("--prompt", type=int, default=1)
    p.add_argument("--seconds", type=float, default=8)
    p = sub.add_parser("telephony", help="put one recording through the phone line")
    p.add_argument("wav")
    p.add_argument("--snr", type=float)
    p.add_argument("--noise", choices=NOISE_SCENES)
    p.add_argument("--loss", type=float, default=0.0, help="fraction of 20 ms packets lost")
    p.add_argument("--no-bandpass", action="store_true")
    p.add_argument("--plot", action="store_true")


def add_bench(sub) -> None:
    p = sub.add_parser("bench", help="run the grid; stops and resumes")
    p.add_argument("--engine", nargs="+", choices=ENGINES)
    p.add_argument("--set", nargs="+", choices=SETS)
    p.add_argument("--condition", type=condition, nargs="+", choices=CONDITIONS)
    p.add_argument("--front", nargs="+", choices=FRONT_ENDS, default=["none"])
    p.add_argument("--half", action="store_true", help="only the reserve half, fixed by seed")
    p.add_argument("--limit", type=int, help="clips for --inject")
    p.add_argument("--inject", choices=BENCH_FAULTS, default="none")
    p = sub.add_parser("table", help="word error rates and whole entities, with intervals")
    p.add_argument("--set", nargs="+", choices=SETS)
    p = sub.add_parser("ablation", help="does cleaning the audio first help?")
    p.add_argument("--run", action="store_true")
    sub.add_parser("findings", help="failure categories with examples")
    p = sub.add_parser("probe", help="rough speed of each engine")
    p.add_argument("--engine", nargs="+", choices=ENGINES)
    p.add_argument("--set", nargs="+", choices=SETS)
    p.add_argument("--clips", type=int, default=10)
    p = sub.add_parser("latency", help="speed and time to first words, one process")
    p.add_argument("--engine", nargs="+", choices=ENGINES)
    p.add_argument("--clips", type=int, default=10, help="clips per set")
    p.add_argument("--chunk-ms", type=int, default=100)
    sub.add_parser("plots", help="draw the figures")
    sub.add_parser("memo", help="write the one-page buying memo from the results")


def add_calls(sub) -> None:
    p = sub.add_parser("hear", help="diarize and transcribe the scripted calls")
    p.add_argument("--engine", nargs="+", choices=ENGINES)
    p.add_argument("--condition", type=condition, nargs="+", choices=CALL_CONDITIONS)
    p.add_argument("--which", choices=("dev", "test"), default="test")
    p = sub.add_parser("calls", help="the QA table for one engine")
    p.add_argument("--engine", choices=ENGINES, default=DEFAULT_ENGINE)
    p.add_argument("--condition", type=condition, choices=CALL_CONDITIONS, default=HEADLINE_CONDITION)
    p.add_argument("--within-min", type=float, default=WITHIN_MIN)
    p.add_argument("--oracle-text", action="store_true", help="use the script instead of an engine")
    p.add_argument("--inject", choices=CALL_FAULTS, default="none")
    p.add_argument("--show", type=int, default=12)
    p.add_argument("--all", action="store_true")
    p = sub.add_parser("score-calls", help="every engine against the labels")
    p.add_argument("--within-min", type=float, default=WITHIN_MIN)
    p.add_argument("--engine", choices=ENGINES, default=DEFAULT_ENGINE, help="whose table goes into qa_table.csv")
    p = sub.add_parser("within", help="how the limit of N minutes moves the count")
    p.add_argument("--minutes", nargs="+", type=float, default=[5, 10, 15, 20, 30, 45, 60])
    p = sub.add_parser("misses", help="calls judged wrongly, with the words heard")
    p.add_argument("--engine", nargs="+", choices=ENGINES)
    p.add_argument("--condition", type=condition, choices=CALL_CONDITIONS, default=HEADLINE_CONDITION)
    p = sub.add_parser("score-call", help="transcript, urgency and number for one recording")
    p.add_argument("wav")
    p.add_argument("--speakers", type=int, default=2)
    p = sub.add_parser("diarize", help="diarization error on AMI meetings")
    p.add_argument("--meeting", nargs="+", choices=AMI_MEETINGS)
    p.add_argument("--band", nargs="+", choices=("wide", "phone"), default=["wide"])
    p.add_argument("--engine", choices=("own", "sherpa"), default="own", help="our three steps, or the ready-made ones")
    p.add_argument("--collar-s", type=float, default=0.0)
    p.add_argument("--skip-overlap", action="store_true")
    p.add_argument("--threshold", type=float)
    p = sub.add_parser("verify", help="same speaker or not: equal error rate, wide and phone")
    p.add_argument("--threshold", type=float)
    p.add_argument("--fresh", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="./vl -m p13_telephony", description="Pagecheck: was the urgent call paged in time, and can the transcript be trusted?")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("demo", help="the live demo")
    p.add_argument("--call", type=int, help="another test call, 1 to 48")
    p.add_argument("--engine", choices=ENGINES, default=DEFAULT_ENGINE)
    p.add_argument("--no-play", action="store_true")
    p.add_argument("--no-pause", action="store_true")
    add_data(sub)
    add_bench(sub)
    add_calls(sub)
    p = sub.add_parser("reproduce", help="run everything that is missing, then compare a sample bit for bit")
    p.add_argument("--check", action="store_true", help="only the comparison")
    p.add_argument("--sample", type=int, default=2, help="clips per cell to transcribe again")
    p = sub.add_parser("deck-data", help="write the numbers and clips for the deck, outside this repo")
    p.add_argument("--to", required=True, metavar="FOLDER")
    for p in sub.choices.values():
        p.add_argument("--jobs", type=int, default=1, help="processes, one thread each; results do not change")
        p.add_argument("--yield-to", metavar="FILE", help="drop to one process while this file or folder exists")
        p.add_argument("--budget-s", type=float, help="stop starting new work after this many seconds")
    return parser


def handler_for(command: str):
    from p13_telephony import demo, memo, plots, reproduce, run_bench, run_calls, run_voice

    if command == "bench":
        return run_bench.run_bench_command
    if command == "deck-data":
        from p13_telephony.deck_data import run_deck_data
        return run_deck_data
    name = f"run_{command.replace('-', '_')}"
    return next(getattr(m, name) for m in (demo, memo, plots, reproduce, run_bench, run_calls, run_voice) if hasattr(m, name))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    one_thread()
    try:
        return handler_for(args.command)(args) or 0
    except (FileNotFoundError, ValueError) as error:
        print(f"cannot run: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
