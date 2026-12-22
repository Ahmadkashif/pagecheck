"""A process pool where every worker owns one thread and can be stopped by a clock."""
from __future__ import annotations

import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import get_context


def run_jobs(function, jobs: list, workers: int, budget_s: float | None = None) -> list:
    """Results in the order of `jobs`; None for those the clock left out."""
    results, queue, running, began = [None] * len(jobs), list(enumerate(jobs)), {}, time.monotonic()
    with ProcessPoolExecutor(max(1, workers), mp_context=get_context("spawn")) as pool:
        while queue or running:
            late = budget_s is not None and time.monotonic() - began > budget_s
            while queue and len(running) < workers and not late:
                position, job = queue.pop(0)
                running[pool.submit(function, job)] = position
            if not running:
                break
            for future in wait(running, return_when=FIRST_COMPLETED)[0]:
                results[running.pop(future)] = future.result()
    return results
