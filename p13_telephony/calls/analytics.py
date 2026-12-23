"""One phone call in, one row of the QA table out.

What it is: phone audio, then diarization, then recognition turn by turn, then
the urgent rules and the callback number, then the join with the paging log.
Why it exists in a voice agent: this is the product. Everything else in the
package is there to say how far it can be trusted.

The operator is the voice that speaks first, because the service answers the
phone. The callback number is taken from the caller; the operator's read-back
is only used when the caller's number was not heard in full.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from p01_phoneline.io import load_audio
from p13_telephony import MODEL_RATE_HZ, STORE_DIR
from p13_telephony.calls.scripts import CALL_DIR
from p13_telephony.calls.urgent import decide
from p13_telephony.der import Turn, diarization_error
from p13_telephony.entities import read_phone
from p13_telephony.pool import claim
from p13_telephony.telephony import Line, for_engine, make_telephony

HEARD_DIR = STORE_DIR / "heard"
CALL_CONDITIONS = ("clean", "10 dB", "0 dB")
HEADLINE_CONDITION = "10 dB"
FULL_TRANSCRIPT_ENGINE = "parakeet"     # the demo and the deck show its whole transcripts
PAD_S = 0.15                        # a little air around each turn
JOIN_GAP_S = 1.0                    # same voice, short gap: one turn


def phone_audio(call: dict, snr_db: float | None) -> np.ndarray:
    x, rate_hz = load_audio(CALL_DIR / f"{call['id']}.wav")
    return for_engine(make_telephony(x, rate_hz, Line(snr_db=snr_db), call["id"]))


def join_turns(turns: list[Turn]) -> list[Turn]:
    joined: list[Turn] = []
    for turn in turns:
        if joined and joined[-1].speaker == turn.speaker and turn.start_s - joined[-1].end_s < JOIN_GAP_S:
            joined[-1] = Turn(turn.speaker, joined[-1].start_s, max(turn.end_s, joined[-1].end_s))
        else:
            joined.append(turn)
    return joined


def call_turns(call: dict, snr_db: float | None, x: np.ndarray) -> list[Turn]:
    """Diarization once per call and noise level. Every engine gets the same turns."""
    from p13_telephony.diarize import diarize_call

    path = STORE_DIR / f"call_turns/{call['id']}-{'clean' if snr_db is None else f'{snr_db:g}'}.json"
    if not path.exists():
        turns = join_turns(diarize_call(x))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([[t.speaker, t.start_s, t.end_s] for t in turns]))
    return [Turn(*t) for t in json.loads(path.read_text())]


# [S4] who said what: cut the call at the turns, transcribe each piece
def hear_call(call: dict, snr_db: float | None, engine, whole: bool = False) -> dict:
    """The caller is always transcribed. The operator only when the caller's
    number was not heard in full, or when `whole` asks for the full transcript."""
    x = phone_audio(call, snr_db)
    turns = call_turns(call, snr_db, x)
    operator = turns[0].speaker if turns else ""
    lines = [{"speaker": "operator" if t.speaker == operator else "caller", "start_s": round(t.start_s, 2),
              "end_s": round(t.end_s, 2), "text": ""} for t in turns]

    def fill(speaker: str) -> None:
        for turn, line in zip(turns, lines):
            if line["speaker"] == speaker:
                line["text"] = engine.transcribe(x[max(0, int((turn.start_s - PAD_S) * MODEL_RATE_HZ)):int((turn.end_s + PAD_S) * MODEL_RATE_HZ)]).text

    fill("caller")
    if whole or callback_number(lines)[0] is None:
        fill("operator")
    truth = [Turn(t["speaker"], t["start_s"], t["end_s"]) for t in call["turns"]]
    score = diarization_error(truth, turns) if turns else {"der": 1.0, "speech_s": sum(t.end_s - t.start_s for t in truth)}
    return {"id": call["id"], "lines": lines, "der": score["der"], "speech_s": score["speech_s"]}


def side(lines: list[dict], speaker: str) -> str:
    return " ".join(line["text"] for line in lines if line["speaker"] == speaker)


def callback_number(lines: list[dict]) -> tuple[str | None, str]:
    """(number, where it came from)."""
    for speaker, source in (("caller", "caller"), ("operator", "read-back")):
        for line in reversed([l for l in lines if l["speaker"] == speaker]):
            number = read_phone(line["text"])
            if number:
                return number, source
    return None, "not heard"


def true_lines(call: dict) -> list[dict]:
    """The script itself, as if recognition and diarization were perfect."""
    return [{"speaker": t["speaker"], "text": t["text"], "start_s": t["start_s"], "end_s": t["end_s"]} for t in call["turns"]]


def understand(lines: list[dict]) -> dict:
    decision, (number, source) = decide(side(lines, "caller")), callback_number(lines)
    return {"urgent": decision.urgent, "cues": list(decision.cues), "cancelled": list(decision.cancelled),
            "callback": number, "callback_from": source}


def qa_row(call: dict, lines: list[dict], entry, roster, **options) -> dict:
    """[S5] One call, one row: what was heard, what was done, what we think of it."""
    from p13_telephony.calls.verdict import callback_check, judge_call

    heard = understand(lines)
    verdict = judge_call(heard["urgent"], entry, roster, **options)
    truth = judge_call(call["urgent"], entry, roster, **{k: v for k, v in options.items() if k == "within_min"})
    return {"id": call["id"], "account": call["account"], "kind": call["kind"], **heard, **{f"verdict_{k}": v for k, v in asdict(verdict).items()},
            "callback_check": callback_check(heard["callback"], entry), "true_callback_check": callback_check(call["callback"], entry),
            "true_urgent": call["urgent"], "true_result": truth.result, "true_reason": truth.reason,
            "true_callback": call["callback"], "agrees": verdict.result == truth.result}


def heard_path(engine: str, condition: str, which: str = "test") -> Path:
    return HEARD_DIR / which / engine / condition.replace(" ", "")


def hear_and_save(job: tuple[str, dict, str, str]) -> str:
    """Worker for a process pool: (engine, call, condition, dev or test)."""
    from p13_telephony import one_thread
    from p13_telephony.bench import _engine_cache, snr_of
    from p13_telephony.engines import load_engine

    engine_name, call, condition, which = job
    path = heard_path(engine_name, condition, which) / f"{call['id']}.json"
    one_thread()
    with claim(path) as mine:
        if mine:
            if engine_name not in _engine_cache:
                _engine_cache.clear()
                _engine_cache[engine_name] = load_engine(engine_name)
            result = hear_call(call, snr_of(condition), _engine_cache[engine_name], whole=engine_name == FULL_TRANSCRIPT_ENGINE)
            part = path.with_suffix(".part")
            part.write_text(json.dumps(result, indent=1))
            part.rename(path)
    return call["id"]


def heard_calls(engine: str, condition: str, which: str = "test") -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text()) for p in sorted(heard_path(engine, condition, which).glob("call-*.json"))}


def transcript_json(x16: np.ndarray, speakers: int = 2, engine=None) -> dict:
    """The other route: transcribe the whole recording once, then hand each word to a voice."""
    from p13_telephony.diarize import assign_words, diarize, diarize_call
    from p13_telephony.engines import load_engine

    turns = join_turns(diarize_call(x16) if speakers == 2 else diarize(x16, speakers=speakers))
    words = (engine or load_engine("parakeet")).transcribe(x16).words
    lines = assign_words(words, turns) if turns and words else []
    return {"seconds": round(len(x16) / MODEL_RATE_HZ, 2), "voices": sorted({t.speaker for t in turns}), "lines": lines}
