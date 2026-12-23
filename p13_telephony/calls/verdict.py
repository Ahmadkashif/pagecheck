"""The verdict on one call: was the right person told in time?

What it is: a join of three facts. Was the call urgent (from the audio), when
and where were pages sent (from the log), and which number was on call at that
minute (from the roster).
Why it exists in a voice agent: a quality form scores the greeting on a sample
of calls. This runs on every call and scores the thing that hurts people.

Speech recognition reaches the verdict only through the urgent decision. The
callback number is checked on its own, in `callback_check`.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from p13_telephony.calls.paging import LogEntry, Shift, on_call

WITHIN_MIN = 15.0
PASS, FAIL, NOT_NEEDED = "pass", "FAIL", "not needed"


@dataclass(frozen=True)
class Verdict:
    result: str
    reason: str
    minutes: float | None = None        # to the first page at the current number, else to the first page
    number_current: bool | None = None

    @property
    def failed(self) -> bool:
        return self.result == FAIL


# [S5] paged within N minutes, at the number that was current when the page went out
def judge_call(urgent: bool, entry: LogEntry, roster: list[Shift], within_min: float = WITHIN_MIN,
               clock_skew_min: float = 0.0, roster_shift_days: int = 0) -> Verdict:
    """The two last arguments are faults: a wrong clock and an outdated roster."""
    skew = timedelta(minutes=clock_skew_min)
    delays = [(page.at + skew - entry.started).total_seconds() / 60 for page in entry.pages]
    current = [page.number == on_call(roster, entry.account, page.at - timedelta(days=roster_shift_days)).number
               for page in entry.pages]
    if not urgent:
        return Verdict(NOT_NEEDED, "routine call", delays[0] if delays else None, any(current) if current else None)
    if not entry.pages:
        return Verdict(FAIL, "never paged")
    good = [delay for delay, ok in zip(delays, current) if ok]
    if not good:
        return Verdict(FAIL, "paged an old number", delays[0], False)
    if good[0] > within_min:
        return Verdict(FAIL, "paged late", good[0], True)
    return Verdict(PASS, "paged in time", good[0], True)


def callback_check(heard: str | None, entry: LogEntry) -> str:
    """Does the number that was passed on match the number heard on the call?"""
    if heard is None:
        return "not heard"
    return "same" if heard == entry.callback_passed else "DIFFERS"
