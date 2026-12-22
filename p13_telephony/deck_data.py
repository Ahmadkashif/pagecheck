"""Numbers and credited clips for the study deck, written outside this repo.

What it is: reads outputs/ and writes deck_data.js, plus up to four calls and
two number clips, into the folder given with --to.
Why it exists: the deck's charts must show stored results, not typed ones.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from p01_phoneline.io import write_wav
from p13_telephony import MODEL_RATE_HZ, OUTPUT_DIR, STORE_DIR
from p13_telephony.calls import analytics
from p13_telephony.engines import ENGINES
from p13_telephony.report import read_results
from p13_telephony.run_calls import judge_all, world

PEAK = 0.8
CREDIT = "Synthetic voices (Kokoro). Noise: DEMAND, treated as CC BY-SA 3.0, so these clips carry that licence."
CLIP_CONDITIONS = {"clean": None, "10 dB": 10.0, "0 dB": 0.0}


def tidy(value, digits: int = 4):
    if isinstance(value, dict):
        return {k: tidy(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [tidy(v, digits) for v in value]
    return round(float(value), digits) if isinstance(value, (float, np.floating)) else value


def call_card(call: dict, entry, row: dict) -> dict:
    return {**{k: row[k] for k in ("id", "account", "urgent", "true_urgent", "verdict_minutes", "verdict_number_current", "verdict_result",
                                   "verdict_reason", "callback_check", "true_result")},
            "pages": [[(p.at - entry.started).total_seconds() / 60, None] for p in entry.pages]}


def run_deck_data(args) -> None:
    from p13_telephony.demo import pick_call

    results, out_dir = read_results(), Path(args.to)
    (out_dir / "audio").mkdir(parents=True, exist_ok=True)
    calls, log, roster = world()
    rows = judge_all("parakeet", analytics.HEADLINE_CONDITION)
    at = pick_call(rows, None)
    for name, snr_db in CLIP_CONDITIONS.items():
        x = analytics.phone_audio(calls[at], snr_db)
        write_wav(out_dir / "audio" / f"call-{name.replace(' ', '').lower()}.wav", x * PEAK / np.abs(x).max(), MODEL_RATE_HZ)
    table = [call_card(c, e, r) for c, e, r in zip(calls, log, rows)]
    for card, entry in zip(table, log):
        from p13_telephony.calls.paging import on_call
        for shown, page in zip(card["pages"], entry.pages):
            shown[1] = page.number == on_call(roster, entry.account, page.at).number
    latency = OUTPUT_DIR / "latency.json"
    data = {"credit": CREDIT, "labels": {e: ENGINES[e].label for e in ENGINES}, "demo_call": calls[at]["id"], "table": table,
            "heard": analytics.heard_calls("parakeet", analytics.HEADLINE_CONDITION)[calls[at]["id"]]["lines"],
            **{k: results.get(k) for k in ("grid", "entities", "ablation", "calls", "within", "diarization", "verification", "failures")},
            "latency": json.loads(latency.read_text()) if latency.exists() else None}
    (out_dir / "deck_data.js").write_text("window.P13 = " + json.dumps(tidy(data), separators=(",", ":"), ensure_ascii=False) + ";\n")
    print(f"wrote deck_data.js and {len(CLIP_CONDITIONS)} clips. {CREDIT}")
