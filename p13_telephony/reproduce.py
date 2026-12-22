"""One command for the whole benchmark, and a check that the text comes out the same.

What it is: every stage in order. Finished shards are skipped, so it can be
stopped at any time. At the end a fixed sample from every cell is transcribed
again and must match the stored text exactly.
Why it exists in a voice agent: a result nobody can run again is an opinion.
"""
from __future__ import annotations

import importlib.metadata as metadata
from types import SimpleNamespace

from p13_telephony import PROJECT_DIR, SETS
from p13_telephony import bench, report
from p13_telephony.engines import ENGINES

CHECK_CONDITIONS = ("clean", "0 dB")


def pins() -> dict[str, str]:
    lines = (line.split("#")[0].strip() for line in (PROJECT_DIR / "requirements-extra.txt").read_text().splitlines())
    return dict(line.split("==") for line in lines if line)


def version_problems() -> list[str]:
    return [f"{name} is {metadata.version(name)}, pinned {wanted}" for name, wanted in pins().items() if metadata.version(name) != wanted]


def recheck(job: tuple[str, str, str, int]) -> tuple[int, int, str]:
    """Transcribe the last few clips of one cell again. Returns (same, compared, where)."""
    engine, set_name, condition, count = job
    stored = bench.load(engine, set_name, condition)
    known = dict(zip(stored["id"], stored["heard"]))
    rows = [r for r in bench.grid_rows(set_name) if r["id"] in known][-count:]
    again = bench.transcribe_rows(engine, rows, condition)
    return sum(h["heard"] == known[h["id"]] for h in again), len(rows), f"{engine}/{set_name}/{condition}"


def run_reproduce(args) -> int:
    from p13_telephony import run_bench, run_calls, run_voice
    from p13_telephony.pool import run_jobs

    problems = version_problems()
    print("package versions match the pins" if not problems else "\n".join(problems))
    if not args.check:
        left = bench.run([s for s in bench.plan(list(ENGINES)) if s.engine != bench.HALF_ENGINE or s.part in bench.half_parts(s.set_name)], args.jobs, args.budget_s, args.yield_to)
        left += bench.run(bench.plan(report.ABLATION_ENGINES, conditions=report.SPOKEN_CONDITIONS, fronts=("rnnoise", "dfn3"), sizes=bench.ABLATION_CLIPS), args.jobs, args.budget_s, args.yield_to)
        if left:
            print(f"{left} shards left; run the same command to go on")
            return 0
        run_calls.run_hear(SimpleNamespace(engine=None, condition=None, which="test", jobs=args.jobs, budget_s=args.budget_s, yield_to=args.yield_to))
        run_bench.run_table(SimpleNamespace(set=None))
        run_bench.run_ablation(SimpleNamespace(run=False))
        run_bench.run_findings(args)
        run_calls.run_score_calls(SimpleNamespace(within_min=15.0, engine="parakeet"))
    jobs = [(e, s, c, args.sample) for e in ENGINES for s in SETS for c in CHECK_CONDITIONS]
    checks = [c for c in run_jobs(recheck, jobs, min(args.jobs, 4), args.budget_s) if c]
    same, compared = sum(c[0] for c in checks), sum(c[1] for c in checks)
    print(f"transcribed again: {same} of {compared} clips give exactly the stored text")
    for _, _, where in (c for c in checks if c[0] != c[1]):
        print(f"  differs: {where}")
    return 0 if same == compared and not problems else 1
