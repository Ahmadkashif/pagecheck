"""Commands for "who said it": diarization on real meetings, and speaker checks."""
from __future__ import annotations

import numpy as np

from p01_phoneline.io import load_audio
from p13_telephony import MODEL_RATE_HZ, STORE_DIR, one_thread
from p13_telephony.fetch import AMI_MEETINGS
from p13_telephony.report import percent, print_table, save

TUNING_MEETING = "IS1009a"              # picks the clustering threshold, then is left out of the score
THRESHOLDS = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
PUBLISHED_DER = 0.170                   # pyannote community-1, AMI-IHM, 16 test meetings: not reproduced here


def meeting_job(job: tuple[str, str, float, str]) -> dict:
    """(meeting, band, threshold, engine) to its turns, kept on disk."""
    import json

    from p13_telephony.diarize import diarize
    from p13_telephony.telephony import for_engine, make_telephony

    meeting, band, threshold, engine = job
    path = STORE_DIR / f"meetings/{meeting}-{band}-{threshold:g}-{engine}.json"
    if not path.exists():
        one_thread()
        x, rate_hz = load_audio(STORE_DIR / f"ami/{meeting}.wav")
        x = x if band == "wide" else for_engine(make_telephony(x, rate_hz, name=meeting))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([[t.speaker, t.start_s, t.end_s] for t in diarize(x, threshold=threshold, engine=engine)]))
    return {"meeting": meeting, "band": band, "threshold": threshold, "turns": json.loads(path.read_text())}


def pooled(rows: list[dict]) -> dict:
    """Errors added up over meetings, weighted by speaking time."""
    total = sum(r["speech_s"] for r in rows)
    return {k: sum(r[k] * r["speech_s"] for r in rows) / total for k in ("der", "missed", "false_alarm", "confusion")} | {"speech_s": total}


def score_meeting(result: dict, collar_s: float, skip_overlap: bool) -> dict:
    from p13_telephony.der import Turn, diarization_error, read_rttm

    truth = read_rttm(STORE_DIR / f"ami/{result['meeting']}.rttm")
    score = diarization_error(truth, [Turn(*t) for t in result["turns"]], collar_s, skip_overlap)
    return {k: v for k, v in score.items() if k != "names"} | {"meeting": result["meeting"], "band": result["band"]}


def run_diarize(args) -> None:
    from p13_telephony.pool import run_jobs

    meetings = args.meeting or list(AMI_MEETINGS)
    sweep = run_jobs(meeting_job, [(TUNING_MEETING, "wide", t, args.engine) for t in THRESHOLDS], args.jobs, args.budget_s, args.yield_to)
    if None in sweep:
        print("stopped by the clock; run the same command to go on")
        return
    tuned = {r["threshold"]: score_meeting(r, 0.0, False) for r in sweep}
    best = min(tuned, key=lambda t: tuned[t]["der"])
    print(f"Threshold chosen on {TUNING_MEETING}, which is then left out of the average")
    print_table(["threshold", "DER", "voices found"], [[t, percent(s["der"]), f"{s['speakers_found']} of {s['speakers_true']}"] for t, s in tuned.items()])
    threshold = args.threshold or best
    jobs = [(m, band, threshold, args.engine) for band in args.band for m in meetings]
    results = run_jobs(meeting_job, jobs, args.jobs, args.budget_s, args.yield_to)
    if None in results:
        print("stopped by the clock; run the same command to go on")
        return
    rows = [score_meeting(r, args.collar_s, args.skip_overlap) for r in results]
    print(f"\nthreshold {threshold}, collar {args.collar_s:g} s on each side, overlap {'skipped' if args.skip_overlap else 'counted'}")
    print_table(["meeting", "audio", "DER", "missed", "false alarm", "wrong person", "voices found"],
                [[r["meeting"], r["band"], *(percent(r[k]) for k in ("der", "missed", "false_alarm", "confusion")),
                  f"{r['speakers_found']} of {r['speakers_true']}"] for r in rows])
    held_out = {band: [r for r in results if r["band"] == band and r["meeting"] != TUNING_MEETING] for band in args.band}
    views = {"no collar": (0.0, False), "collar 0.25 s": (0.25, False), "collar 0.25 s, no overlap": (0.25, True)}
    summary = {band: {name: pooled([score_meeting(r, *view) for r in group]) for name, view in views.items()} for band, group in held_out.items() if group}
    print("\nThe same output scored three ways, three held-out meetings")
    print_table(["audio", *views], [[band, *(percent(s[v]["der"]) for v in views)] for band, s in summary.items()])
    if not args.meeting:
        save("diarization", {"threshold": threshold, "sweep": {f"{t:g}": s["der"] for t, s in tuned.items()}, "meetings": rows, "held_out": summary,
                             "published_community_1": PUBLISHED_DER})


def run_verify(args) -> None:
    from p13_telephony.pool import run_jobs
    from p13_telephony.verify import BANDS, embed_clip, equal_error_rate, error_rates, trial_clips, trials

    clips = trial_clips()
    speakers = [s for s, _ in clips]
    store = STORE_DIR / "embeddings.npz"
    if store.exists() and not args.fresh:
        vectors = dict(np.load(store))
    else:
        jobs = [(path, band) for band in BANDS for _, path in clips]
        found = np.stack(run_jobs(embed_clip, jobs, args.jobs))
        vectors = dict(zip(BANDS, np.split(found, len(BANDS))))
        np.savez(store, **vectors)
    pairs = {"both wide": ("wide", "wide"), "both phone": ("phone", "phone"), "enrolled wide, test phone": ("wide", "phone")}
    out, wide_threshold = {}, None
    for name, (left, right) in pairs.items():
        same, different = trials(speakers, vectors[left], vectors[right])
        rate, threshold = equal_error_rate(same, different)
        wide_threshold = wide_threshold if wide_threshold is not None else threshold
        used = args.threshold if args.threshold is not None else wide_threshold
        missed, accepted = error_rates(same, different, used)
        out[name] = {"eer": rate, "threshold": threshold, "at_wide_threshold": {"threshold": used, "turned_away": missed, "let_in": accepted},
                     "same_pairs": len(same), "different_pairs": len(different),
                     "same_mean": float(same.mean()), "different_mean": float(different.mean()), "histogram": histograms(same, different)}
    save("verification", out)
    print(f"WeSpeaker ECAPA-TDNN 512, {len(clips)} LibriSpeech clips, {len(set(speakers))} speakers")
    print_table(["trial", "EER", "its threshold", f"at {used:.2f}: turned away", "let in"],
                [[n, percent(r["eer"], 2), f"{r['threshold']:.3f}", percent(r["at_wide_threshold"]["turned_away"], 2), percent(r["at_wide_threshold"]["let_in"], 2)] for n, r in out.items()])


def histograms(same: np.ndarray, different: np.ndarray) -> dict:
    edges = np.linspace(-0.4, 1.0, 71)
    return {"edges": [round(float(e), 3) for e in edges],
            **{k: [round(float(v), 5) for v in np.histogram(s, edges)[0] / len(s)] for k, s in (("same", same), ("different", different))}}
