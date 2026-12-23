"""Commands for the bake-off: build the sets, run the grid, print the tables."""
from __future__ import annotations

import json
import time
from collections import Counter

import numpy as np

from p13_telephony import MODEL_RATE_HZ, OUTPUT_DIR, PHONE_RATE_HZ, SETS, STORE_DIR, one_thread
from p13_telephony import bench, report
from p13_telephony.engines import ENGINES
from p13_telephony.report import percent, print_table, with_interval


def run_fetch(args) -> None:
    from p13_telephony.fetch import fetch, list_files

    if not args.list:
        fetch(args.only)
    list_files()


def run_sets(args) -> None:
    from p13_telephony import sets
    from p13_telephony.calls import scripts

    for name in [args.only] if args.only else [*SETS, "calls"]:
        if name == "calls":
            built = [c for which in scripts.SETS for c in scripts.build_all(which)]
            print(f"calls   {len(built)} calls, {sum(c['seconds'] for c in built) / 60:.1f} minutes")
        else:
            rows = sets.build(name)
            print(f"{name:7s} {len(rows)} clips, {len({r.get('speaker', r.get('source', r.get('voice', '')).split('-')[0]) for r in rows})} speakers or voices")


def run_record(args) -> None:
    from p13_telephony.alnum import owner_items, record_owner

    if args.list:
        for i, item in enumerate(owner_items(), 1):
            print(f"{i:2d}. {item['text']}")
        return
    record_owner(args.prompt, args.seconds)


def run_telephony(args) -> None:
    """One file through the line, with a before-and-after spectrogram."""
    from p01_phoneline.io import load_audio, write_wav
    from p13_telephony.telephony import Line, make_telephony, to_phone_band

    x, rate_hz = load_audio(args.wav)
    line = Line(snr_db=args.snr, scene=args.noise, bandpass=not args.no_bandpass, loss=args.loss)
    heard = make_telephony(x, rate_hz, line, args.wav)
    path = write_wav(STORE_DIR / "made/telephony.wav", heard, PHONE_RATE_HZ)
    high = energy_share_above(x, rate_hz, 4000.0)
    print(f"in   {rate_hz} Hz, {len(x) / rate_hz:.2f} s, {percent(high, 2)} of its energy above 4 kHz")
    print(f"out  {PHONE_RATE_HZ} Hz mu-law, {len(heard)} bytes, nothing above {PHONE_RATE_HZ // 2} Hz")
    print(f"     noise {'none' if args.snr is None else f'{args.snr:g} dB'}, packets lost {percent(args.loss, 0)}")
    print(f"saved {path.relative_to(STORE_DIR.parent.parent)}")
    if args.plot:
        from p13_telephony.plots import plot_line, shown
        print(f"plot  {shown(plot_line(x, rate_hz, to_phone_band(x, rate_hz), heard))}")


def energy_share_above(x: np.ndarray, rate_hz: int, hz: float) -> float:
    power = np.abs(np.fft.rfft(x)) ** 2
    return float(power[np.fft.rfftfreq(len(x), 1 / rate_hz) >= hz].sum() / power.sum())


def run_bench_command(args) -> int:
    engines, sets = args.engine or list(ENGINES), args.set or list(SETS)
    if args.inject != "none":
        return faulty_bench(engines[0], sets[0], args)
    shards = bench.plan(engines, sets, args.condition or bench.CONDITIONS, args.front)
    if args.half:
        shards = [s for s in shards if s.part in bench.half_parts(s.set_name)]
    left = bench.run(shards, args.jobs, args.budget_s, args.yield_to)
    print(f"{left} shards left" + (", run the same command to go on" if left else ", the grid is complete"))
    return 0


def faulty_bench(engine: str, set_name: str, args) -> int:
    """A few clips with something wrong on purpose, beside the right way."""
    from p13_telephony.metrics import rate_with_interval, score_clip
    from p13_telephony.normalize import bare, normalize
    from p13_telephony.sets import manifest

    rows, condition = manifest(set_name)[:args.limit or 20], (args.condition or ["10 dB"])[0]
    for name in ("none", args.inject):
        heard = bench.transcribe_rows(engine, rows, condition, inject=name)
        form = bare if name == "no-normalizer" else normalize
        scores = [score_clip(r["text"], h["heard"], form) for r, h in zip(rows, heard)]
        wer = rate_with_interval([s["word_errors"] for s in scores], [s["words"] for s in scores])
        print(f"{ENGINES[engine].label}, {set_name}, {condition}, {name:14s} WER {with_interval(wer)}")
        print(f"   said   {form(rows[0]['text'])}\n   heard  {form(heard[0]['heard'])}")
    return 0


def run_table(args) -> None:
    """Score the grid and save it. WER in percent, with 95% intervals."""
    grid = report.grid()
    report.save("grid", grid)
    entities = report.entity_grid()
    report.save("entities", entities)
    for set_name in args.set or SETS:
        print(f"\nWord error rate %, {set_name}, 95% interval")
        print_table(["engine", *bench.CONDITIONS], [[ENGINES[e].label, *(with_interval((grid[e][set_name][c] or {}).get("wer"))
                                                    for c in bench.CONDITIONS)] for e in ENGINES])
    for kind in ("human-spliced phone", "synthetic phone", "synthetic email", "synthetic postcode", "synthetic code"):
        print(f"\nWhole-entity exact match %, {kind}, 95% interval")
        print_table(["engine", *bench.CONDITIONS], [[ENGINES[e].label, *(with_interval((entities[e][c][kind] or {}).get("exact"))
                                                    for c in bench.CONDITIONS)] for e in ENGINES])
    paired = {c: report.comparisons(c) for c in report.SPOKEN_CONDITIONS}
    report.save("comparisons", paired)
    print_comparisons(paired["10 dB"], "10 dB")
    accents = Counter(r["accent"] for r in bench.grid_rows("accent"))
    print("\nAccented clips:", ", ".join(f"{a} {n}" for a, n in accents.most_common()), "(too few of each for a claim per accent)")
    print("\nHuman phone numbers: complete but wrong / not found, %")
    print_table(["engine", *bench.CONDITIONS], [[ENGINES[e].label, *(f"{percent(s['wrong'], 0)} / {percent(s['missed'], 0)}" if (s := entities[e][c]["human-spliced phone"]) else "-"
                                                for c in bench.CONDITIONS)] for e in ENGINES])


def print_comparisons(paired: dict, condition: str) -> None:
    print(f"\nEach engine minus the best one, same clips, {condition}, points with 95% interval")
    names = list(paired)
    rows = []
    for e in ENGINES:
        cells = []
        for name in names:
            d = paired[name]["difference"].get(e)
            cells.append("best" if d is None else f"{100 * d['change']:+.1f} [{100 * d['low']:+.1f}, {100 * d['high']:+.1f}]{'' if d['clear'] else ' unclear'}")
        rows.append([ENGINES[e].label, *cells])
    print_table(["engine", *names], rows)


def points(v: dict) -> str:
    return f"{100 * v['change']:+.1f} [{100 * v['low']:+.1f}, {100 * v['high']:+.1f}]"


def run_ablation(args) -> None:
    shards = bench.plan(report.ABLATION_ENGINES, conditions=report.SPOKEN_CONDITIONS, fronts=bench.CLEANERS, sizes=bench.ABLATION_CLIPS)
    if args.run:
        print(f"{bench.run(shards, args.jobs, args.budget_s, args.yield_to)} shards left")
    result = report.ablation()
    report.save("ablation", result)
    rows = [[f"{ENGINES[e].label}, {front}", c, percent(v["plain"]), percent(v["cleaned"]),
             points(v), v["verdict"], points(v["without_loops"])]
            for e, fronts in result.items() for front, cells in fronts.items() for c, v in cells.items()]
    print_table(["engine and front end", "noise", "WER plain", "WER cleaned", "change, points", "verdict", "change, no stuck clips"], rows)


def run_findings(args) -> None:
    found = {c: report.failures(c) for c in ("clean", "10 dB")}
    report.save("failures", found)
    for condition, result in found.items():
        print(f"\nAlphanumeric set, {condition}, all six engines together")
        print_table(["how it was said", "failed", "of"], [[g, v["failed"], v["of"]] for g, v in result["by_style"].items()])
        print("phone numbers:", ", ".join(f"{k} {v}" for k, v in result["phone_slips"].items()))
        print("letters:", ", ".join(f"{k} {v}" for k, v in result["letter_swaps"].items()))
    stuck = report.loops()
    report.save("loops", stuck)
    print("\nStuck engines: clips with more added words than spoken ones, all three sets together")
    print_table(["engine", *bench.CONDITIONS], [[ENGINES[e].label, *(f"{v['stuck']} of {v['of']}" if v else "-" for v in map(cells.get, bench.CONDITIONS))] for e, cells in stuck.items()])
    print("Word error rate with and without those clips, %")
    print_table(["engine", *bench.CONDITIONS], [[ENGINES[e].label, *(f"{100 * v['wer']:.1f} / {100 * v['wer_without']:.1f}" if v else "-" for v in map(cells.get, bench.CONDITIONS))] for e, cells in stuck.items()])
    for category, shown in found["clean"]["examples"].items():
        print(f"\n[{category}]")
        for e in shown:
            print(f"  {e['engine']:13s} said:  {e['said']}\n  {'':13s} heard: {e['heard']}")


def run_probe(args) -> None:
    """How fast is each engine here? Ten clips each, one process."""
    from p13_telephony.sets import manifest

    rows = [manifest(s)[i] for i in range(args.clips) for s in args.set or SETS][:args.clips]
    for engine in args.engine or ENGINES:
        began = time.perf_counter()
        heard = bench.transcribe_rows(engine, rows, "10 dB")
        audio, compute = (sum(h[k] for h in heard) for k in ("audio_s", "compute_s"))
        print(f"{ENGINES[engine].label:26s} {compute / len(rows):5.2f} s per clip, {audio / compute:5.1f}x real time, "
              f"load {time.perf_counter() - began - compute:4.1f} s | {heard[0]['heard'][:70]}", flush=True)


def run_latency(args) -> None:
    """One process: speed of every engine, and when streaming text first appears."""
    from p13_telephony.engines import load_engine
    from p13_telephony.sets import manifest

    one_thread()
    rows = [r for s in SETS for r in manifest(s)[:args.clips]]
    out = {}
    for name in args.engine or ENGINES:
        engine, audio, waits = load_engine(name), 0.0, []
        engine.transcribe(np.zeros(MODEL_RATE_HZ, dtype=np.float32))          # warm up
        for row in rows:
            x = bench.engine_input(row, "10 dB")
            began = time.perf_counter()
            engine.transcribe(x)
            waits.append(time.perf_counter() - began)
            audio += len(x) / MODEL_RATE_HZ
        out[name] = {"rtfx": audio / sum(waits), "wait_p50_s": float(np.median(waits)), "wait_p95_s": float(np.percentile(waits, 95)), "clips": len(rows)}
        print(f"{ENGINES[name].label:26s} {out[name]['rtfx']:5.1f}x real time   text after the caller stops: "
              f"median {out[name]['wait_p50_s']:.2f} s, slowest 5% {out[name]['wait_p95_s']:.2f} s", flush=True)
    out["zipformer_stream"] = stream_timing(load_engine("zipformer"), rows, args.chunk_ms)
    s = out["zipformer_stream"]
    print(f"Zipformer, live: first words {s['first_partial_s']:.2f} s after speech starts, final text {s['final_s']:.2f} s after it ends (median)")
    path = OUTPUT_DIR / "latency.json"
    path.write_text(json.dumps(out, indent=1) + "\n")


def stream_timing(engine, rows: list[dict], chunk_ms: int) -> dict:
    """Clock of a live call: a chunk is processed when it has arrived and the last one is done."""
    from p13_telephony.engines.sherpa import TAIL_S
    from p13_telephony.telephony import FRAME_MS, frame_powers

    firsts, finals = [], []
    for row in rows:
        x = bench.engine_input(row, "10 dB")
        powers = frame_powers(bench.engine_input(row, "clean"), MODEL_RATE_HZ)
        onset = float(np.flatnonzero(powers > powers.max() * 1e-3)[0]) * FRAME_MS / 1000
        clock, first = 0.0, None
        _, chunks = engine.stream(x, chunk_ms)
        for chunk in chunks:
            clock = max(clock, chunk["heard_s"]) + chunk["compute_s"]
            if chunk["text"] and first is None:
                first = clock
        if first is not None:
            firsts.append(first - onset)
        finals.append(clock - len(x) / MODEL_RATE_HZ)
    return {"first_partial_s": float(np.median(firsts)), "final_s": float(np.median(finals)), "clips": len(rows), "tail_s": TAIL_S}
