"""A process pool where every worker owns one thread and can be stopped by a clock."""
from __future__ import annotations

import os
import signal
import time
from contextlib import contextmanager
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import get_context
from pathlib import Path


POLL_S = 2.0


class Yielding:
    """While the file `path` exists somebody else needs the cores: pause every
    worker but one, in the middle of a job if need be. A finished job wakes the
    next paused worker, so one of them is always at work."""

    def __init__(self, path: str | None) -> None:
        self.path, self.paused, self.active, self.ticks = path, [], False, -1

    def update(self, pids: list[int], finished: int) -> bool:
        """Call often. True while we have to stand back."""
        wanted = bool(self.path) and Path(self.path).exists()
        if wanted and not self.active:
            self.paused = pids[1:]
            self.send(signal.SIGSTOP, self.paused)
        elif not wanted and self.active:
            self.wake(len(self.paused))
        elif wanted:
            ticks = cpu_ticks([p for p in pids if p not in self.paused])
            self.wake(max(finished, int(ticks == self.ticks)))       # the one left awake may have no job
            self.ticks = ticks
        self.active = wanted
        return wanted

    def wake(self, count: int) -> None:
        self.send(signal.SIGCONT, self.paused[:count])
        self.paused = self.paused[count:]

    @staticmethod
    def send(what: signal.Signals, pids: list[int]) -> None:
        for pid in pids:
            try:
                os.kill(pid, what)
            except ProcessLookupError:
                pass


def run_jobs(function, jobs: list, workers: int, budget_s: float | None = None, yield_to: str | None = None) -> list:
    """Results in the order of `jobs`; None for those the clock left out."""
    results, queue, running, began = [None] * len(jobs), list(enumerate(jobs)), {}, time.monotonic()
    manners, finished = Yielding(yield_to), 0
    with ProcessPoolExecutor(max(1, workers), mp_context=get_context("spawn")) as pool:
        try:
            while queue or running:
                late = budget_s is not None and time.monotonic() - began > budget_s
                limit = 1 if manners.update(list(pool._processes or {}), finished) else workers
                while queue and len(running) < limit and not late:
                    position, job = queue.pop(0)
                    running[pool.submit(function, job)] = position
                if not running:
                    break
                done = wait(running, timeout=POLL_S, return_when=FIRST_COMPLETED)[0]
                finished = len(done)
                for future in done:
                    results[running.pop(future)] = future.result()
        finally:
            manners.wake(len(manners.paused))
    return results


def cpu_ticks(pids: list[int]) -> int:
    """CPU time these processes have used, in clock ticks."""
    total = 0
    for pid in pids:
        try:
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            total += int(fields[11]) + int(fields[12])
        except (FileNotFoundError, ProcessLookupError):
            pass
    return total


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
