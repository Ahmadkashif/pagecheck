"""Number rules, entity readers, error counts and intervals."""
import numpy as np
import pytest

from p13_telephony.entities import EXACT, MISSED, WRONG, judge, read_phone
from p13_telephony.metrics import paired_change, rate_with_interval, score_clip, verdict_word, word_errors
from p13_telephony.normalize import bare, normalize


@pytest.mark.parametrize("text", ["212 555 0142", "(212) 555-0142", "two one two, five five five, oh one four two",
                                  "2 1 2. 5 5 5. 0 1 4 2.", "+1 212 555 0142", "two twelve, triple five, zero one forty two"])
def test_one_number_many_ways(text):
    assert read_phone(text) == "2125550142"


@pytest.mark.parametrize("kind, truth, text, verdict", [
    ("phone", "2125550142", "it is 212 555 0143", WRONG),
    ("phone", "2125550142", "it is 212 555 014", MISSED),
    ("email", "sam.lee@example.com", "my address is sam dot lee at example dot com", EXACT),
    ("email", "sam.lee@example.com", "sam.lee@example.com", EXACT),
    ("code", "B7X4QK", "the code is bee seven ex four cue kay", EXACT),
    ("code", "B7X4QK", "the code is D7X-4QK", WRONG)])
def test_exact_wrong_missed(kind, truth, text, verdict):
    assert judge(kind, truth, text)[0] == verdict


def test_every_script_reads_back_to_its_own_truth():
    from p13_telephony.alnum import synthetic_items

    items = synthetic_items()
    assert len(items) == 100
    assert all(judge(i["type"], i["value"], i["text"])[0] == EXACT for i in items)


def test_word_errors_by_hand():
    e = word_errors("page the doctor now", "page a doctor")
    assert (e["words"], e["word_errors"], e["deleted"], e["replaced"], e["inserted"]) == (4, 2, 1, 1, 0)


def test_normalizer_removes_style_only():
    said, heard = "call four oh two, please", "Call 402 please."
    assert score_clip(said, heard)["word_errors"] == 0
    assert score_clip(said, heard, bare)["word_errors"] > 0
    assert normalize("I can't") == normalize("i cannot") or normalize("I can't") == normalize("I can not")


def test_interval_holds_the_rate_and_shrinks():
    rng = np.random.default_rng(0)
    small, large = (rate_with_interval(rng.random(n) < 0.2, np.ones(n)) for n in (50, 1000))
    for r in (small, large):
        assert r["low"] <= r["rate"] <= r["high"]
    assert large["high"] - large["low"] < small["high"] - small["low"]


def test_paired_change_sees_a_steady_gain():
    words = np.full(60, 10)
    before = np.random.default_rng(0).integers(2, 6, 60)
    assert verdict_word(paired_change(before, before - 1, words)) == "helped"
    assert verdict_word(paired_change(before - 1, before, words)) == "hurt"
    assert verdict_word(paired_change(before, before, words)) == "no clear change"
