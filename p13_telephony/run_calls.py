"""Commands for the answering-service half: hear the calls, judge them, score the judge."""
from __future__ import annotations

import csv
import json
from collections import Counter

from p13_telephony import OUTPUT_DIR, STORE_DIR, one_thread
from p13_telephony.calls import analytics, paging
from p13_telephony.calls.scripts import load_calls
from p13_telephony.calls.verdict import FAIL, WITHIN_MIN
from p13_telephony.engines import ENGINES
from p13_telephony.metrics import rate_with_interval, share_with_interval
from p13_telephony.report import against_best, percent, print_table, save, with_interval

TRUE_TRANSCRIPT = "true transcript"
STALE_ROSTER_DAYS = 2           # an outdated list still shows the person before the last change
CLOCK_SKEW_MIN = 12.0
FAULTS = ("none", "stale-roster", "clock-skew", "swapped-speakers")


def world(which: str = "test"):
    """The calls with their log and roster. The same every time."""
    calls = load_calls(which)
    roster = paging.build_roster()
    return calls, paging.build_log(calls, roster), roster


def swap_sides(lines: list[dict]) -> list[dict]:
    other = {"operator": "caller", "caller": "operator"}
    return [{**line, "speaker": other[line["speaker"]]} for line in lines]


def judge_all(engine: str, condition: str, within_min: float = WITHIN_MIN, inject: str = "none", which: str = "test") -> list[dict]:
    """The QA table for one engine, or for the script itself."""
    calls, log, roster = world(which)
    heard = None if engine == TRUE_TRANSCRIPT else analytics.heard_calls(engine, condition, which)
    options = {"within_min": within_min}
    if inject == "stale-roster":
        options["roster_shift_days"] = STALE_ROSTER_DAYS
    if inject == "clock-skew":
        options["clock_skew_min"] = CLOCK_SKEW_MIN
    rows = []
    for call, entry in zip(calls, log):
        if heard is not None and call["id"] not in heard:
            continue
        lines = analytics.true_lines(call) if heard is None else heard[call["id"]]["lines"]
        if inject == "swapped-speakers":
            lines = swap_sides(lines)
        rows.append(analytics.qa_row(call, lines, entry, roster, **options))
    return rows


# [S8] how good is the check itself? Beside it, two yardsticks
def score_rows(rows: list[dict]) -> dict:
    found_fail = [r["verdict_result"] == FAIL for r in rows]
    true_fail = [r["true_result"] == FAIL for r in rows]
    return {"calls": len(rows),
            "agrees": share_with_interval([r["agrees"] for r in rows]),
            "callback_exact": share_with_interval([r["callback"] == r["true_callback"] for r in rows]),
            "callback_wrong": sum(r["callback"] is not None and r["callback"] != r["true_callback"] for r in rows),
            "callback_missed": sum(r["callback"] is None for r in rows),
            "callback_check_right": share_with_interval([r["callback_check"] == r["true_callback_check"] for r in rows]),
            "urgent_right": share_with_interval([r["urgent"] == r["true_urgent"] for r in rows]),
            "urgent_missed": sum(r["true_urgent"] and not r["urgent"] for r in rows),
            "urgent_false": sum(r["urgent"] and not r["true_urgent"] for r in rows),
            "bad_calls": sum(true_fail), "bad_calls_found": sum(f and t for f, t in zip(found_fail, true_fail)),
            "false_alarms": sum(f and not t for f, t in zip(found_fail, true_fail))}


def compare_engines(tables: dict[str, list[dict]]) -> dict:
    """Each engine minus the best one, call by call."""
    tests = {"callback": lambda r: r["callback"] == r["true_callback"], "verdict": lambda r: r["agrees"]}
    totals = {r["id"]: 1.0 for rows in tables.values() for r in rows}
    return {name: against_best({e: {r["id"]: float(test(r)) for r in rows} for e, rows in tables.items()}, totals, more_is_better=True)
            for name, test in tests.items()}


def baseline(rows: list[dict]) -> dict:
    """Pass every call, which is what a greeting score does."""
    return {"agrees": share_with_interval([r["true_result"] != FAIL for r in rows]),
            "bad_calls": sum(r["true_result"] == FAIL for r in rows), "bad_calls_found": 0, "false_alarms": 0}


def run_hear(args) -> None:
    from p13_telephony.pool import run_jobs

    calls = load_calls(args.which)
    for engine in args.engine or ENGINES:
        jobs = [(engine, call, condition, args.which) for condition in args.condition or analytics.CALL_CONDITIONS for call in calls]
        todo = [j for j in jobs if not (analytics.heard_path(engine, j[2], args.which) / f"{j[1]['id']}.json").exists()]
        done = run_jobs(analytics.hear_and_save, todo, min(args.jobs, ENGINES[engine].max_jobs), args.budget_s, args.yield_to) if todo else []
        print(f"{ENGINES[engine].label:26s} {len(jobs) - len(todo) + sum(d is not None for d in done)} of {len(jobs)} calls heard", flush=True)


def run_calls(args) -> None:
    """One QA table."""
    engine = TRUE_TRANSCRIPT if args.oracle_text else args.engine
    rows = judge_all(engine, args.condition, args.within_min, args.inject)
    if not rows:
        raise FileNotFoundError("these calls are not transcribed; run: ./vl -m p13_telephony hear")
    print_qa(rows, None if args.all else args.show)
    score = score_rows(rows)
    print(f"\n{engine}, {args.condition}, page within {args.within_min:g} min" + (f", fault: {args.inject}" if args.inject != "none" else ""))
    print(f"verdict agrees with the label      {with_interval(score['agrees'])} %  ({sum(r['agrees'] for r in rows)} of {len(rows)})")
    print(f"badly handled calls found          {score['bad_calls_found']} of {score['bad_calls']}, false alarms {score['false_alarms']}")
    print(f"callback number exact              {with_interval(score['callback_exact'])} %")


def print_qa(rows: list[dict], show: int | None = None) -> None:
    def minutes(r):
        return "-" if r["verdict_minutes"] is None else f"{r['verdict_minutes']:.0f}"

    def current(r):
        return "-" if r["verdict_number_current"] is None else ("yes" if r["verdict_number_current"] else "NO")

    print_table(["call", "account", "urgent", "min to page", "number current", "verdict", "why", "callback passed on", "right?"],
                [[r["id"][5:], r["account"], "URGENT" if r["urgent"] else "routine", minutes(r), current(r), r["verdict_result"],
                  r["verdict_reason"], r["callback_check"], "yes" if r["agrees"] else "NO"] for r in rows[:show]])


def run_score_calls(args) -> None:
    """Every engine and condition beside the two yardsticks. Saves the headline numbers."""
    result, sheet, right = {}, [], {}
    oracle = judge_all(TRUE_TRANSCRIPT, "clean", args.within_min)
    result[TRUE_TRANSCRIPT] = {"script": score_rows(oracle)}
    result["pass every call"] = {"any": baseline(oracle)}
    for engine in ENGINES:
        for condition in analytics.CALL_CONDITIONS:
            rows = judge_all(engine, condition, args.within_min)
            if rows:
                result.setdefault(engine, {})[condition] = score_rows(rows)
                right.setdefault(condition, {})[engine] = rows
                heard = analytics.heard_calls(engine, condition)
                result[engine][condition]["der"] = rate_with_interval([h["der"] * h["speech_s"] for h in heard.values()], [h["speech_s"] for h in heard.values()])
    paired = {condition: compare_engines(tables) for condition, tables in right.items()}
    save("calls", {"within_min": args.within_min, "scores": result, "paired": paired})
    base = result["pass every call"]["any"]
    sheet.append(["pass every call", "-", "-", with_interval(base["agrees"]), f"0 of {base['bad_calls']}", 0, "-"])
    for name, cells in result.items():
        for condition, s in cells.items():
            if "callback_exact" in s:
                label = ENGINES[name].label if name in ENGINES else name
                sheet.append([label, condition, with_interval(s["callback_exact"]), with_interval(s["agrees"]),
                              f"{s['bad_calls_found']} of {s['bad_calls']}", s["false_alarms"], f"{s['urgent_missed']} / {s['urgent_false']}"])
    print_table(["who listens", "noise", "callback exact %", "verdict agrees %", "bad calls found", "false alarms", "urgent missed / false"], sheet)
    der = {c: s["der"] for c, s in result.get(args.engine, {}).items()}
    print("\nDiarization error on the test calls, %:  " + ",  ".join(f"{c} {with_interval(d)}" for c, d in der.items()))
    write_sheet(judge_all(args.engine, analytics.HEADLINE_CONDITION, args.within_min))


def write_sheet(rows: list[dict]) -> None:
    """The QA table as a file a supervisor could open."""
    if not rows:
        return
    keep = ("id", "account", "urgent", "cues", "verdict_minutes", "verdict_number_current", "verdict_result", "verdict_reason", "callback", "callback_check")
    with (OUTPUT_DIR / "qa_table.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, keep)
        writer.writeheader()
        for r in rows:
            row = {k: r[k] for k in keep}
            row["cues"] = "; ".join(r["cues"])
            row["verdict_minutes"] = "" if r["verdict_minutes"] is None else round(r["verdict_minutes"], 1)
            writer.writerow(row)


def run_within(args) -> None:
    """How the count of bad calls moves with N. Uses the true labels only."""
    counts = {}
    for minutes in args.minutes:
        rows = judge_all(TRUE_TRANSCRIPT, "clean", minutes)
        counts[minutes] = Counter(r["true_reason"] for r in rows if r["true_result"] == FAIL)
        print(f"within {minutes:4.0f} min: {sum(counts[minutes].values()):2d} bad calls  " + ", ".join(f"{k} {v}" for k, v in counts[minutes].most_common()))
    save("within", {f"{k:g}": dict(v) for k, v in counts.items()})


def run_score_call(args) -> None:
    """A recording of your own: transcript by speaker, urgency, callback number."""
    from p01_phoneline.io import load_audio
    from p01_phoneline.resample import resample_to
    from p13_telephony import MODEL_RATE_HZ

    one_thread()
    x, rate_hz = load_audio(args.wav)
    result = analytics.transcript_json(resample_to(x, rate_hz, MODEL_RATE_HZ).astype("float32"), args.speakers)
    names = {voice: ("operator" if i == 0 else "caller") for i, voice in enumerate(dict.fromkeys(l["speaker"] for l in result["lines"]))}
    result["lines"] = [{**line, "speaker": names[line["speaker"]]} for line in result["lines"]]
    result.update(analytics.understand(result["lines"]))
    path = STORE_DIR / "made/transcript.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    for line in result["lines"]:
        print(f"{line['start_s']:6.2f} s  {line['speaker']:8s}  {line['text']}")
    print(f"\nurgent: {'yes' if result['urgent'] else 'no'} ({', '.join(result['cues']) or 'no danger phrase'})   callback: {result['callback'] or 'not heard'}")
    print(f"saved {path.relative_to(STORE_DIR.parent.parent)}")


def run_misses(args) -> None:
    """The calls where the verdict was wrong, with the words behind it."""
    out = []
    for engine in args.engine or ENGINES:
        for r in judge_all(engine, args.condition):
            if not r["agrees"] or r["urgent"] != r["true_urgent"]:
                lines = analytics.heard_calls(engine, args.condition)[r["id"]]["lines"]
                reason = max((l["text"] for l in lines if l["speaker"] == "caller"), key=len, default="")
                out.append({"engine": engine, "id": r["id"], "kind": r["kind"], "true_urgent": r["true_urgent"], "heard_urgent": r["urgent"],
                            "cues": r["cues"], "verdict_wrong": not r["agrees"], "heard": reason})
                print(f"{engine:13s} {r['id'][5:]:8s} {r['kind']:8s} label {'urgent' if r['true_urgent'] else 'routine':8s} "
                      f"heard as {'urgent' if r['urgent'] else 'routine':8s} {'verdict wrong' if not r['agrees'] else 'verdict still right':20s} {reason[:110]}")
    save("call_misses", {"condition": args.condition, "rows": out})
    print(f"\n{len(out)} urgent decisions wrong, {percent(len(out) / max(1, 48 * len(args.engine or ENGINES)))} of all")
