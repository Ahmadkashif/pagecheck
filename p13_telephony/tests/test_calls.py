"""Scripts, urgent rules, the join and the verdict, worked by hand."""
import re
from datetime import datetime, timedelta

import pytest

from p13_telephony.calls import analytics, paging
from p13_telephony.calls.cases import DEVELOPMENT, TEST
from p13_telephony.calls.paging import LogEntry, Page, Shift, build_log, build_roster, on_call
from p13_telephony.calls.scripts import scripts
from p13_telephony.calls.urgent import decide
from p13_telephony.calls.verdict import FAIL, NOT_NEEDED, PASS, callback_check, judge_call

NIGHT = datetime(2026, 11, 2, 20, 0)
ROSTER = [Shift("a", "Old", "2125550101", NIGHT - timedelta(hours=26), NIGHT - timedelta(hours=2)),
          Shift("a", "New", "2125550102", NIGHT - timedelta(hours=2), NIGHT + timedelta(hours=22))]


def entry(*pages):
    return LogEntry("c", "a", NIGHT, "2125550142", [Page(NIGHT + timedelta(minutes=m), "x", n) for m, n in pages])


@pytest.mark.parametrize("pages, result, reason", [
    ([(5, "2125550102")], PASS, "paged in time"),
    ([(15, "2125550102")], PASS, "paged in time"),
    ([(16, "2125550102")], FAIL, "paged late"),
    ([], FAIL, "never paged"),
    ([(5, "2125550101")], FAIL, "paged an old number"),
    ([(3, "2125550101"), (9, "2125550102")], PASS, "paged in time"),
    ([(3, "2125550101"), (30, "2125550102")], FAIL, "paged late")])
def test_verdicts_by_hand(pages, result, reason):
    verdict = judge_call(True, entry(*pages), ROSTER)
    assert (verdict.result, verdict.reason) == (result, reason)


def test_routine_calls_need_no_page():
    assert judge_call(False, entry(), ROSTER).result == NOT_NEEDED


def test_faults_change_the_verdict():
    good = entry((10, "2125550102"))
    assert judge_call(True, good, ROSTER, clock_skew_min=12).reason == "paged late"
    assert judge_call(True, good, ROSTER, roster_shift_days=1).reason == "paged an old number"


def test_the_shift_changes_on_the_minute():
    change = NIGHT - timedelta(hours=2)
    assert on_call(ROSTER, "a", change).person == "New"
    assert on_call(ROSTER, "a", change - timedelta(minutes=1)).person == "Old"


def test_callback_check():
    assert [callback_check(n, entry()) for n in ("2125550142", "2125550143", None)] == ["same", "DIFFERS", "not heard"]


def test_forty_eight_labelled_calls():
    calls = scripts("test")
    assert len(calls) == 48 and sum(c["urgent"] for c in calls) == 28
    assert not {c.reason for c in DEVELOPMENT} & {c.reason for c in TEST}


def test_log_holds_every_kind_of_fault():
    calls, roster = scripts("test"), build_roster()
    log = build_log(calls, roster)
    reasons = [judge_call(c["urgent"], e, roster).reason for c, e in zip(calls, log)]
    counts = {r: reasons.count(r) for r in set(reasons)}
    assert counts == {"routine call": 20, "paged in time": 13, "paged late": 6, "never paged": 4, "paged an old number": 5}


def test_rules_hold_on_the_development_calls():
    assert all(decide(f"{c.reason} {c.extra or ''}").urgent == c.urgent for c in DEVELOPMENT)


def test_the_number_comes_from_the_caller_first():
    lines = [{"speaker": "caller", "text": "It's 212 555 0142."}, {"speaker": "operator", "text": "212 555 0149"}]
    assert analytics.callback_number(lines) == ("2125550142", "caller")
    assert analytics.callback_number([{**lines[0], "text": "212 555 01"}, lines[1]]) == ("2125550149", "read-back")


def test_operator_never_hints_at_urgency():
    for call in scripts("test"):
        said = " ".join(text for speaker, text in call["lines"] if speaker == "operator")
        assert not decide(said).urgent


def test_only_fictional_numbers():
    from p13_telephony.alnum import owner_items, synthetic_items

    numbers = [c["callback"] for which in ("dev", "test") for c in scripts(which)]
    numbers += [s.number for s in build_roster()] + [i["value"] for i in synthetic_items() + owner_items() if i["type"] == "phone"]
    log = build_log(scripts("test"), build_roster())
    numbers += [e.callback_passed for e in log] + [p.number for e in log for p in e.pages]
    assert all(re.fullmatch(r"\d{3}55501\d\d", n) for n in numbers)
