"""The mock paging log and the on-call roster.

What it is: for every call, what the service did: who was paged, when, at
which number, and which callback number was passed on. Next to it, the roster
says who was on call at which hour. Both are invented and fixed by a seed.
Why it exists in a voice agent: the call only says that something was urgent.
Whether anybody was told in time is written here.
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta

from p13_telephony import SEED
from p13_telephony.calls.cases import ACCOUNTS

WEEK_START = datetime(2026, 11, 2)          # a Monday
SHIFT_HOUR = 18                              # the roster changes at 18:00
DAYS = 7
NIGHT_HOURS = 11                             # calls arrive between 19:00 and 06:00
FIRST_NAMES = ("Sam", "Alex", "Robin", "Jamie", "Drew", "Lee")
NIGHTS_ON_CALL = 2                           # then the next person takes over

# What the service did, for urgent calls. Counts add up to the 28 urgent test calls.
URGENT_OUTCOMES = {"in-time": 11, "late": 5, "never": 4, "old-number": 5, "second-page-in-time": 2, "second-page-late": 1}
FAST_MINUTES, SLOW_MINUTES = (2, 12), (18, 55)
WRONG_CALLBACK_SHARE = 0.15                  # the operator typed one digit wrong


@dataclass(frozen=True)
class Shift:
    account: str
    person: str
    number: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class Page:
    at: datetime
    person: str
    number: str


@dataclass
class LogEntry:
    call_id: str
    account: str
    started: datetime
    callback_passed: str
    pages: list[Page] = field(default_factory=list)
    outcome: str = ""                        # how the log was made; the checker never reads it

    def as_dict(self) -> dict:
        return asdict(self)


def service_numbers(count: int, rng: random.Random) -> list[str]:
    """Fictional pager numbers, all in 555-01xx."""
    return [f"{rng.randint(2, 9)}{rng.randint(0, 8)}{rng.randint(0, 9)}55501{n:02d}" for n in rng.sample(range(100), count)]


def build_roster(seed: int = SEED) -> list[Shift]:
    rng = random.Random(seed + 10)
    roster = []
    for account in ACCOUNTS:
        people = list(zip(rng.sample(FIRST_NAMES, 3), service_numbers(3, rng)))
        for night in range(-NIGHTS_ON_CALL, DAYS + 1):
            person, number = people[(night // NIGHTS_ON_CALL) % len(people)]
            start = WEEK_START + timedelta(days=night, hours=SHIFT_HOUR)
            roster.append(Shift(account, person, number, start, start + timedelta(days=1)))
    return roster


# [S6] who was on call at that minute
def on_call(roster: list[Shift], account: str, moment: datetime) -> Shift:
    for shift in roster:
        if shift.account == account and shift.start <= moment < shift.end:
            return shift
    raise ValueError(f"nobody is on the roster for {account} at {moment}")


def person_before(roster: list[Shift], shift: Shift) -> Shift:
    """The last different person on call: the number an old list would still show."""
    earlier = [s for s in roster if s.account == shift.account and s.end <= shift.start and s.number != shift.number]
    return earlier[-1]


def one_digit_off(number: str, rng: random.Random) -> str:
    """Change one of the last two digits, so the result stays a fictional number."""
    place = rng.choice((8, 9))
    wrong = rng.choice([d for d in "0123456789" if d != number[place]])
    return number[:place] + wrong + number[place + 1:]


def pages_for(outcome: str, started: datetime, account: str, roster: list[Shift], rng: random.Random) -> list[Page]:
    fast, slow = (timedelta(minutes=rng.randint(*r), seconds=rng.randint(0, 59)) for r in (FAST_MINUTES, SLOW_MINUTES))
    right = on_call(roster, account, started)
    old = person_before(roster, right)
    now, stale = (right.person, right.number), (old.person, old.number)
    plans = {"in-time": [(fast, now)], "late": [(slow, now)], "never": [], "not-needed": [],
             "old-number": [(fast, stale)], "second-page-in-time": [(fast / 3, stale), (fast, now)],
             "second-page-late": [(fast, stale), (slow, now)]}
    return [Page(started + delay, *who) for delay, who in plans[outcome]]


def build_log(calls: list[dict], roster: list[Shift], outcomes: dict[str, int] | None = None,
              seed: int = SEED) -> list[LogEntry]:
    """One entry per call. Urgent calls share out the outcomes, routine calls get no page."""
    rng = random.Random(seed + 11)
    urgent = sum(c["urgent"] for c in calls)
    kinds = outcomes or URGENT_OUTCOMES
    pool = [name for name, count in kinds.items() for _ in range(count)]
    pool = (pool * (urgent // len(pool) + 1))[:urgent]
    rng.shuffle(pool)
    log = []
    for call in calls:
        started = WEEK_START + timedelta(days=rng.randrange(DAYS), hours=SHIFT_HOUR + 1, minutes=rng.randrange(NIGHT_HOURS * 60))
        outcome = pool.pop() if call["urgent"] else "not-needed"
        passed = one_digit_off(call["callback"], rng) if rng.random() < WRONG_CALLBACK_SHARE else call["callback"]
        log.append(LogEntry(call["id"], call["account"], started, passed,
                            pages_for(outcome, started, call["account"], roster, rng), outcome))
    return log
