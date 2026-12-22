"""A process pool where every worker owns one thread and can be stopped by a clock."""
from __future__ import annotations

import os
import time
from contextlib import contextmanager
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import get_context
from pathlib import Path


POLL_S = 5.0


def allowed(workers: int, yield_to: str | None) -> int:
    """One process while the file `yield_to` exists: somebody else needs the cores."""
    return 1 if yield_to and Path(yield_to).exists() else workers


def run_jobs(function, jobs: list, workers: int, budget_s: float | None = None, yield_to: str | None = None) -> list:
    """Results in the order of `jobs`; None for those the clock left out."""
    results, queue, running, began = [None] * len(jobs), list(enumerate(jobs)), {}, time.monotonic()
    with ProcessPoolExecutor(max(1, workers), mp_context=get_context("spawn")) as pool:
        while queue or running:
            late = budget_s is not None and time.monotonic() - began > budget_s
            while queue and len(running) < allowed(workers, yield_to) and not late:
                position, job = queue.pop(0)
                running[pool.submit(function, job)] = position
            if not running:
                break
            for future in wait(running, timeout=POLL_S, return_when=FIRST_COMPLETED)[0]:
                results[running.pop(future)] = future.result()
    return results


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@contextmanager
def claim(path: Path):
    """True if this process may make `path`: it is missing, and no living process is on it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    note = path.with_name(f".{path.name}.claim")
    if note.exists() and not alive(int(note.read_text() or 0)):
        note.unlink(missing_ok=True)
    try:
        with note.open("x") as handle:
            handle.write(str(os.getpid()))
    except FileExistsError:
        yield False
        return
    try:
        yield not path.exists()
    finally:
        note.unlink(missing_ok=True)
