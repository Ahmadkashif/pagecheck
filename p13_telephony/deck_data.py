"""Numbers and credited clips for the study deck, written outside this repo.

What it is: reads outputs/ and writes deck_data.js, plus up to four calls and
two number clips, into the folder given with --to.
Why it exists: the deck's charts must show stored results, not typed ones.
"""
from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import numpy as np

from p01_phoneline.io import write_wav
from p13_telephony import MODEL_RATE_HZ, OUTPUT_DIR, PHONE_RATE_HZ, STORE_DIR
from p13_telephony.calls import analytics
from p13_telephony.calls.paging import on_call
from p13_telephony.engines import ENGINES
from p13_telephony.report import read_results
from p13_telephony.run_calls import STALE_ROSTER_DAYS, judge_all, world

PEAK = 0.8
CREDIT = "Synthetic voices (Kokoro). Noise: <a href='https://zenodo.org/records/1227121'>DEMAND</a> by J. Thiemann, N. Ito and E. Vincent, treated as CC BY-SA 3.0, so these clips carry that licence."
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
            "pages": [[(p.at - entry.started).total_seconds() / 60] for p in entry.pages]}


def spectrum_db(x: np.ndarray, rate_hz: int, step_hz: int = 100, top_hz: int = 8000) -> list[float]:
    """Loudness per 100 Hz band, relative to the loudest band of the same sound."""
    power = np.abs(np.fft.rfft(x)) ** 2 / len(x)
    bands = np.fft.rfftfreq(len(x), 1 / rate_hz) // step_hz
    level = np.array([power[bands == b].sum() for b in range(top_hz // step_hz)])
    return (10 * np.log10(np.maximum(level / level.max(), 1e-9))).tolist()


def line_view(call: dict) -> dict:
    """What the line and the noise do to one call: spectra, and power per 20 ms."""
    from p01_phoneline.io import load_audio
    from p13_telephony.telephony import Line, active_power, for_engine, frame_powers, make_telephony, pick_noise, to_phone_band

    x, rate_hz = load_audio(analytics.CALL_DIR / f"{call['id']}.wav")
    speech = to_phone_band(x, rate_hz)
    noise = pick_noise(call["id"], len(speech), Line(snr_db=10.0))
    level = active_power(speech, PHONE_RATE_HZ)
    seconds = 8 * PHONE_RATE_HZ
    return {"before": spectrum_db(x, rate_hz), "after": spectrum_db(for_engine(make_telephony(x, rate_hz, name=call["id"])), MODEL_RATE_HZ),
            "noisy": spectrum_db(for_engine(make_telephony(x, rate_hz, Line(snr_db=10.0), call["id"])), MODEL_RATE_HZ),
            "speech_db": (10 * np.log10(frame_powers(speech[:seconds], PHONE_RATE_HZ) / level + 1e-9)).tolist(),
            "noise_db": (10 * np.log10(frame_powers(noise[:seconds], PHONE_RATE_HZ) / np.mean(noise ** 2) + 1e-9)).tolist(),
            "speech_peak_db": float(20 * np.log10(np.abs(speech).max() / np.sqrt(level))),
            "noise_peak_db": float(20 * np.log10(np.abs(noise).max() / np.sqrt(np.mean(noise ** 2))))}


FORM_EXAMPLES = (("my number is two one two five five five oh one four two", "My number is (212) 555-0142."),
                 ("six four six double five five oh one one seven", "646-555-0117"),
                 ("unit oh four oh two", "Unit 0402"),
                 ("jordan dot blake at example dot com", "Jordan.Blake@example.com"))


def written_forms() -> list[dict]:
    """The same two texts under three sets of rules, and the error rate each one reports."""
    from whisper.normalizers import EnglishTextNormalizer

    from p13_telephony.metrics import score_clip
    from p13_telephony.normalize import bare, normalize

    out = []
    for said, wrote in FORM_EXAMPLES:
        card = {"said": said, "heard": wrote}
        for name, form in (("bare", bare), ("whisper", EnglishTextNormalizer()), ("ours", normalize)):
            score = score_clip(said, wrote, form)
            card[name] = [form(said), form(wrote), score["word_errors"] / score["words"]]
        out.append(card)
    return out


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
        for shown, page in zip(card["pages"], entry.pages):     # minutes, current?, looks current on a two-day-old roster?
            shown += [page.number == on_call(roster, entry.account, page.at - timedelta(days=d)).number for d in (0, STALE_ROSTER_DAYS)]
    latency = OUTPUT_DIR / "latency.json"
    data = {"credit": CREDIT, "labels": {e: ENGINES[e].label for e in ENGINES}, "demo_call": calls[at]["id"], "table": table,
            "line": line_view(calls[at]), "forms": written_forms(), "spoken": [[t["speaker"], t["start_s"], t["end_s"]] for t in calls[at]["turns"]],
            "heard": analytics.heard_calls("parakeet", analytics.HEADLINE_CONDITION)[calls[at]["id"]]["lines"],
            **{k: results.get(k) for k in ("grid", "entities", "ablation", "calls", "within", "diarization", "verification", "failures", "comparisons")},
            "latency": json.loads(latency.read_text()) if latency.exists() else None}
    (out_dir / "deck_data.js").write_text("window.P13 = " + json.dumps(tidy(data), separators=(",", ":"), ensure_ascii=False) + ";\n")
    print(f"wrote deck_data.js and {len(CLIP_CONDITIONS)} clips. {CREDIT}")
