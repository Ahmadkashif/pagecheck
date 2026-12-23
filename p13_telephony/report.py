"""From raw transcripts to the numbers people quote, all kept in results.json.

What it is: scoring of every cell in the grid, the whole-entity table, the
enhancement verdicts and the failure categories.
Why it exists in a voice agent: every figure in the deck, the memo and the
README is read from the one file written here, so none can drift.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from functools import lru_cache

import numpy as np

from p13_telephony import OUTPUT_DIR, SETS, SNRS_DB, condition_name
from p13_telephony.bench import CLEANERS, CONDITIONS, grid_rows, load
from p13_telephony.engines import ENGINES
from p13_telephony.entities import EXACT, MISSED, READERS, WRONG, judge
from p13_telephony.metrics import paired_change, rate_with_interval, score_clip, share_with_interval, verdict_word
from p13_telephony.normalize import normalize

RESULTS_FILE = OUTPUT_DIR / "results.json"
ABLATION_ENGINES = ("whisper-base", "parakeet")
VOICE_KINDS = ("human-spliced", "synthetic")
SPOKEN_CONDITIONS = tuple(condition_name(s) for s in SNRS_DB)
EXAMPLES = 4
TEN_DIGITS = re.compile(r"(?<![\w.])\(?(\d{3})\)?[ -]?(\d{3})[ -]?(\d{4})(?![\w.])")
LOOP_SHOWN = 90                     # characters of a runaway transcript to keep


def save(section: str, value) -> None:
    results = read_results()
    results[section] = value
    RESULTS_FILE.write_text(json.dumps(dict(sorted(results.items())), indent=1, ensure_ascii=False) + "\n")


def read_results() -> dict:
    return json.loads(RESULTS_FILE.read_text()) if RESULTS_FILE.exists() else {}


@lru_cache(maxsize=512)
def clip_scores(engine: str, set_name: str, condition: str, front: str = "none", form=normalize) -> tuple[dict, ...]:
    """One row per clip: the reference row, what was heard, and its error counts."""
    table = load(engine, set_name, condition, front)
    if table is None:
        return ()
    heard = dict(zip(table["id"], table["heard"]))
    return tuple({**row, "heard": heard[row["id"]], **score_clip(row["text"], heard[row["id"]], form)}
                 for row in grid_rows(set_name) if row["id"] in heard)


def cell(engine: str, set_name: str, condition: str, front: str = "none", form=normalize) -> dict | None:
    rows = clip_scores(engine, set_name, condition, front, form)
    if not rows:
        return None
    totals = Counter()
    for row in rows:
        totals.update({k: row[k] for k in ("words", "word_errors", "deleted", "inserted", "replaced", "letters", "letter_errors")})
    return {"wer": rate_with_interval([r["word_errors"] for r in rows], [r["words"] for r in rows]),
            "cer": totals["letter_errors"] / totals["letters"],
            **{k: totals[k] / totals["words"] for k in ("deleted", "inserted", "replaced")}}


def grid(engines=tuple(ENGINES), sets=SETS, conditions=CONDITIONS) -> dict:
    return {e: {s: {c: cell(e, s, c) for c in conditions} for s in sets} for e in engines}


# [S18] entities: exact, wrong or missed, never mixing human and synthetic voices
def entity_scores(engine: str, condition: str, voice_kind: str, kind: str | None = None, front: str = "none") -> dict | None:
    rows = [r for r in clip_scores(engine, "alnum", condition, front)
            if r["voice_kind"] == voice_kind and kind in (None, r["type"])]
    if not rows:
        return None
    verdicts = [judge(r["type"], r["value"], r["heard"])[0] for r in rows]
    return {"exact": share_with_interval([v == EXACT for v in verdicts]),
            "wrong": verdicts.count(WRONG) / len(rows), "missed": verdicts.count(MISSED) / len(rows)}


def entity_grid(engines=tuple(ENGINES)) -> dict:
    out = {}
    for engine in engines:
        out[engine] = {c: {"human-spliced phone": entity_scores(engine, c, "human-spliced"),
                           "synthetic all": entity_scores(engine, c, "synthetic"),
                           **{f"synthetic {k}": entity_scores(engine, c, "synthetic", k) for k in READERS}}
                       for c in CONDITIONS}
    return out


# [S16] is engine A better than engine B? Same clips, so compare clip by clip
def against_best(hits: dict[str, dict[str, float]], totals: dict[str, float], more_is_better: bool) -> dict:
    """hits[engine][clip]. Each engine minus the best one, over the clips both heard.
    An engine that heard fewer clips than the rest is compared, but can't be the best."""
    rate = {e: sum(h.values()) / sum(totals[c] for c in h) for e, h in hits.items()}
    most = max(len(h) for h in hits.values())
    best = (max if more_is_better else min)((e for e in hits if len(hits[e]) == most), key=rate.get)
    out = {"best": best, "clips": most, "rates": rate, "difference": {}}
    for engine in hits:
        if engine != best:
            shared = sorted(set(hits[best]) & set(hits[engine]))
            change = paired_change([hits[best][c] for c in shared], [hits[engine][c] for c in shared], [totals[c] for c in shared])
            out["difference"][engine] = {**change, "clips": len(shared), "clear": change["low"] > 0 or change["high"] < 0}
    return out


def comparisons(condition: str, engines=tuple(ENGINES)) -> dict:
    out = {}
    for set_name in SETS:
        rows = {e: clip_scores(e, set_name, condition) for e in engines}
        if all(rows.values()):
            out[f"WER, {set_name}"] = against_best({e: {r["id"]: r["word_errors"] for r in rs} for e, rs in rows.items()},
                                                   {r["id"]: r["words"] for rs in rows.values() for r in rs}, more_is_better=False)
    alnum = {e: [r for r in clip_scores(e, "alnum", condition)] for e in engines}
    for kind in VOICE_KINDS:
        exact = {e: {r["id"]: float(judge(r["type"], r["value"], r["heard"])[0] == EXACT) for r in rs if r["voice_kind"] == kind} for e, rs in alnum.items()}
        if all(exact.values()):
            out[f"exact, {kind}"] = against_best(exact, {c: 1.0 for h in exact.values() for c in h}, more_is_better=True)
    return out


# [S21] did cleaning the audio help? Same clips, with and without
def ablation(engines=ABLATION_ENGINES) -> dict:
    out: dict = {}
    for engine in engines:
        for front in CLEANERS:
            for condition in SPOKEN_CONDITIONS:
                plain, cleaned = [], []
                for set_name in SETS:
                    with_front = {r["id"]: r for r in clip_scores(engine, set_name, condition, front)}
                    pairs = [(r, with_front[r["id"]]) for r in clip_scores(engine, set_name, condition) if r["id"] in with_front]
                    plain += [a for a, _ in pairs]
                    cleaned += [b for _, b in pairs]
                if not plain:
                    continue
                words = [r["words"] for r in plain]
                change = paired_change([r["word_errors"] for r in plain], [r["word_errors"] for r in cleaned], words)
                steady = [i for i, (a, b) in enumerate(zip(plain, cleaned)) if max(a["inserted"], b["inserted"]) <= a["words"]]
                calm = paired_change([plain[i]["word_errors"] for i in steady], [cleaned[i]["word_errors"] for i in steady], [words[i] for i in steady])
                out.setdefault(engine, {}).setdefault(front, {})[condition] = {
                    "without_loops": {**calm, "clips": len(steady)},
                    "plain": sum(r["word_errors"] for r in plain) / sum(words),
                    "cleaned": sum(r["word_errors"] for r in cleaned) / sum(words),
                    **change, "clips": len(words), "verdict": verdict_word(change)}
    return out


def loops(engines=tuple(ENGINES)) -> dict:
    """Clips where an engine added more words than were said: it got stuck and repeated itself."""
    out = {}
    for engine in engines:
        for condition in CONDITIONS:
            rows = [r for s in SETS for r in clip_scores(engine, s, condition)]
            stuck = [r for r in rows if r["inserted"] > r["words"]]
            rest = [r for r in rows if r["inserted"] <= r["words"]]
            if rows:
                worst = max(stuck, key=lambda r: r["inserted"], default=None)
                out.setdefault(engine, {})[condition] = {
                    "stuck": len(stuck), "of": len(rows), "wer": sum(r["word_errors"] for r in rows) / sum(r["words"] for r in rows),
                    "wer_without": sum(r["word_errors"] for r in rest) / sum(r["words"] for r in rest),
                    "example": {"said": worst["text"], "heard": worst["heard"][:LOOP_SHOWN] + "..."} if worst else None}
    return out


def digit_slip(truth: str, text: str) -> str | None:
    """Why a phone number failed, from the digits alone."""
    heard = "".join(c for c in normalize(text) if c.isdigit())
    if heard == truth:
        return None
    if len(heard) == len(truth):
        return "a digit changed"
    return "digits lost" if len(heard) < len(truth) else "digits added"


def letter_swaps(truth: str, heard: str) -> list[str]:
    return [f"{a}>{b}" for a, b in zip(truth, heard) if a != b and a.isalpha()] if len(truth) == len(heard) else []


def could_be_real(text: str) -> bool:
    """A misheard made-up number can turn into one somebody owns. Those are counted, never shown."""
    return any(m[1] != "555" or not m[2].startswith("01") for m in TEN_DIGITS.findall(text))


# [S18] failure categories, counted over every engine
def failures(condition: str = "clean", engines=tuple(ENGINES)) -> dict:
    """Counts and a few examples per category, on the alphanumeric set."""
    from p13_telephony.entities import spelled

    slips, by_style, swaps, emails = Counter(), Counter(), Counter(), Counter()
    totals, examples = Counter(), {}

    def note(category: str, engine: str, row: dict) -> None:
        shown = examples.setdefault(category, [])
        if len(shown) < EXAMPLES and not could_be_real(row["heard"]) and engine not in {e["engine"] for e in shown}:
            shown.append({"engine": engine, "said": row["text"], "heard": row["heard"], "truth": row["value"]})

    for engine in engines:
        for row in clip_scores(engine, "alnum", condition):
            verdict, _ = judge(row["type"], row["value"], row["heard"])
            group = f"{row['type']}/{row['style']}"
            totals[group] += 1
            if verdict == EXACT:
                continue
            by_style[group] += 1
            if row["type"] == "phone":
                slip = digit_slip(row["value"], row["heard"]) or "right digits, wrong layout"
                slips[slip] += 1
                note(slip, engine, row)
                if row["style"] in ("oh", "double", "pairs"):
                    note(f"said as {row['style']}", engine, row)
            elif row["type"] == "email":
                emails["symbols or spelling"] += 1
                note("email", engine, row)
            else:
                swapped = letter_swaps(row["value"], spelled(row["heard"]))
                swaps.update(swapped)
                note("code or postcode", engine, row)
    return {"condition": condition, "phone_slips": dict(slips.most_common()), "letter_swaps": dict(swaps.most_common(12)),
            "email_failures": sum(emails.values()),
            "by_style": {g: {"failed": by_style[g], "of": totals[g]} for g in sorted(totals)}, "examples": examples}


def percent(value: float | None, digits: int = 1) -> str:
    return "-" if value is None else f"{100 * value:.{digits}f}%"


def with_interval(score: dict | None) -> str:
    return "-" if score is None else f"{100 * score['rate']:.1f} [{100 * score['low']:.1f}, {100 * score['high']:.1f}]"


def print_table(head: list[str], rows: list[list[str]]) -> None:
    widths = [max(len(str(r[i])) for r in [head, *rows]) for i in range(len(head))]
    for n, row in enumerate([head, *rows]):
        print("  ".join(str(v).ljust(w) if i == 0 else str(v).rjust(w) for i, (v, w) in enumerate(zip(row, widths))).rstrip())
        if n == 0:
            print("  ".join("-" * w for w in widths))


def mean_or_none(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None
