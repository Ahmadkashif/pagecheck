"""The bake-off runner: every engine, every set, every condition, resumable.

What it is: the grid is cut into small shards. Each shard is one parquet file,
so a stopped run picks up where it left off. Every process uses one thread,
which keeps the text identical from run to run.
Why it exists in a voice agent: "which engine should we buy" is asked again at
every release, and the answer has to come from one command.
"""
from __future__ import annotations

import os
import random
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

from p13_telephony import MODEL_RATE_HZ, SEED, SETS, SNRS_DB, STORE_DIR, condition_name, one_thread
from p13_telephony.engines import ENGINES, load_engine
from p13_telephony.pool import claim

RESULT_DIR = STORE_DIR / "results"
SHARD_CLIPS = 10
GRID_CLIPS = {"read": 50, "accent": 50, "alnum": 120}      # the same clips for every engine
ABLATION_CLIPS = {"read": 20, "accent": 20, "alnum": 50}
WIDEBAND = "wideband"               # the 16 kHz original, for reference
CONDITIONS = (WIDEBAND, *(condition_name(s) for s in SNRS_DB))
FRONT_ENDS = ("none", "rnnoise", "dfn3")
# Chosen before any result was seen: if time runs out, the slowest engine gets these
# shards only, 110 of the 220 clips. Shards of the alphanumeric set are half human.
HALF_SIZES = {"read": 3, "accent": 2, "alnum": 6}
_engine_cache: dict = {}


@dataclass(frozen=True)
class Shard:
    engine: str
    set_name: str
    condition: str
    front: str
    part: int

    @property
    def path(self) -> Path:
        folder = RESULT_DIR / self.front / self.engine / self.set_name / self.condition.replace(" ", "")
        return folder / f"part-{self.part:03d}.parquet"


def half_parts(set_name: str) -> list[int]:
    """The fixed half, drawn by seed."""
    parts = GRID_CLIPS[set_name] // SHARD_CLIPS
    return sorted(random.Random(f"half-{set_name}-{SEED}").sample(range(parts), HALF_SIZES[set_name]))


def snr_of(condition: str) -> float | None:
    return None if condition in (WIDEBAND, "clean") else float(condition.split()[0])


def engine_input(row: dict, condition: str, front: str = "none", inject: str = "none"):
    """The exact samples an engine receives for one clip."""
    from p13_telephony.enhance import enhance
    from p13_telephony.sets import audio_of
    from p13_telephony.telephony import Line, for_engine, make_telephony

    x = audio_of(row)
    if condition == WIDEBAND:
        return x.astype("float32")
    line = Line(snr_db=snr_of(condition), snr_by="peak" if inject == "snr-by-peak" else "power")
    heard = make_telephony(x, MODEL_RATE_HZ, line, row["id"])
    if inject == "wrong-rate":                   # 8 kHz samples handed over as if they were 16 kHz
        return heard.astype("float32")
    return for_engine(enhance(heard, front))


def transcribe_rows(engine_name: str, rows: list[dict], condition: str, front: str = "none",
                    inject: str = "none") -> list[dict]:
    if engine_name not in _engine_cache:
        _engine_cache.clear()                    # one model in memory at a time
        _engine_cache[engine_name] = load_engine(engine_name)
        one_thread()
    out = []
    for row in rows:
        x = engine_input(row, condition, front, inject)
        began = time.perf_counter()
        heard = _engine_cache[engine_name].transcribe(x)
        out.append({"id": row["id"], "heard": heard.text, "audio_s": len(x) / MODEL_RATE_HZ,
                    "compute_s": time.perf_counter() - began})
    return out


def run_shard(shard: Shard) -> int:
    import pandas as pd

    one_thread()
    rows = grid_rows(shard.set_name)[shard.part * SHARD_CLIPS:(shard.part + 1) * SHARD_CLIPS]
    with claim(shard.path) as mine:
        if not mine:
            return 0
        frame = pd.DataFrame(transcribe_rows(shard.engine, rows, shard.condition, shard.front))
        part = shard.path.with_suffix(f".{os.getpid()}")
        frame.to_parquet(part)
        part.rename(shard.path)
    return len(rows)


def grid_rows(set_name: str) -> list[dict]:
    from p13_telephony.sets import manifest

    return manifest(set_name)[:GRID_CLIPS[set_name]]


def plan(engines, sets=SETS, conditions=CONDITIONS, fronts=("none",), sizes: dict[str, int] = GRID_CLIPS) -> list[Shard]:
    return [Shard(e, s, c, f, p) for e in engines for f in fronts for c in conditions for s in sets
            for p in range(-(-sizes[s] // SHARD_CLIPS))]


# [S21] resumable: finished shards are skipped, and the clock can stop the queue
def run(shards: list[Shard], jobs: int = 1, budget_s: float | None = None) -> int:
    """Run what is missing. Returns how many shards are still left."""
    todo, began = [s for s in shards if not s.path.exists()], time.monotonic()
    print(f"{len(shards)} shards, {len(shards) - len(todo)} already done, {jobs} processes", flush=True)
    for engine in dict.fromkeys(s.engine for s in todo):
        queue = [s for s in todo if s.engine == engine]
        workers = min(jobs, ENGINES[engine].max_jobs)
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            running = set()
            while queue or running:
                late = budget_s is not None and time.monotonic() - began > budget_s
                while queue and len(running) < workers and not late:
                    running.add(pool.submit(run_shard, queue.pop(0)))
                if not running:
                    break
                finished, running = wait(running, return_when=FIRST_COMPLETED)
                for future in finished:
                    future.result()
        left = sum(not s.path.exists() for s in todo if s.engine == engine)
        print(f"  {engine:14s} {left} shards left, {time.monotonic() - began:.0f} s so far", flush=True)
    return sum(not s.path.exists() for s in shards)


def load(engine: str, set_name: str, condition: str, front: str = "none"):
    """All results of one cell as a table, or None if nothing has run."""
    import pandas as pd

    parts = sorted(Shard(engine, set_name, condition, front, 0).path.parent.glob("part-*.parquet"))
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True) if parts else None
