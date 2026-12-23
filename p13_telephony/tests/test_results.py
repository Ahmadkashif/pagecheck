"""The stored results: complete, with intervals, and saying what the numbers say."""
import json

import pytest

from p13_telephony import OUTPUT_DIR, PACKAGE_DIR, SETS
from p13_telephony.bench import CLEANERS
from p13_telephony.calls.analytics import CALL_CONDITIONS
from p13_telephony.engines import ENGINES
from p13_telephony.metrics import verdict_word
from p13_telephony.report import ABLATION_ENGINES, RESULTS_FILE, SPOKEN_CONDITIONS, TEN_DIGITS, read_results

pytestmark = pytest.mark.skipif(not RESULTS_FILE.exists(), reason="no stored results yet")
HALF_ENGINE = "whisper-small"          # the slowest, on a fixed half of the clips
SPEC_DER, DER_ROOM = 0.170, 0.02
SPEC_EER, EER_ROOM = 0.0080, 0.004


@pytest.fixture(scope="module")
def results():
    return read_results()


def test_no_empty_cell_and_every_rate_has_an_interval(results):
    for engine in ENGINES:
        for set_name in SETS:
            for condition in SPOKEN_CONDITIONS:
                wer = results["grid"][engine][set_name][condition]["wer"]
                assert wer["low"] <= wer["rate"] <= wer["high"] and wer["clips"] >= (20 if engine == HALF_ENGINE else 50)


def test_entities_are_kept_apart_from_word_errors_and_voices_are_never_pooled(results):
    cell = results["entities"]["parakeet"]["clean"]
    assert {"human-spliced phone", "synthetic all"} <= set(cell)
    assert not any(k.startswith("all") for k in cell)
    for engine in ENGINES:
        for condition in SPOKEN_CONDITIONS:
            s = results["entities"][engine][condition]["human-spliced phone"]
            assert s["exact"]["rate"] + s["wrong"] + s["missed"] == pytest.approx(1)


def test_ablation_words_follow_the_intervals(results):
    for engine in ABLATION_ENGINES:
        for front in CLEANERS:
            for condition in SPOKEN_CONDITIONS:
                cell = results["ablation"][engine][front][condition]
                assert cell["verdict"] == verdict_word(cell)


def test_three_failure_types_with_counts_and_examples(results):
    found = results["failures"]["clean"]
    assert len(found["examples"]) >= 3
    assert sum(found["phone_slips"].values()) > 0 and found["letter_swaps"]


def test_headline_stands_beside_its_yardsticks(results):
    scores = results["calls"]["scores"]
    assert scores["pass every call"]["any"]["bad_calls_found"] == 0
    assert scores["true transcript"]["script"]["callback_exact"]["rate"] == 1.0
    for engine in ENGINES:
        assert set(scores[engine]) == set(CALL_CONDITIONS)


def test_cost_of_the_phone_band_is_measured(results):
    trials = results["verification"]
    assert trials["both phone"]["eer"] > trials["both wide"]["eer"]


@pytest.mark.xfail(reason="another model (segmentation 3.0 with WeSpeaker, not community-1) on 3 meetings, not 16", strict=False)
def test_der_near_the_community_1_card(results):
    assert abs(results["diarization"]["held_out"]["wide"]["no collar"]["der"] - SPEC_DER) <= DER_ROOM


@pytest.mark.xfail(reason="WeSpeaker's model on LibriSpeech trials, not SpeechBrain's on VoxCeleb1-O", strict=False)
def test_eer_near_the_speechbrain_card(results):
    assert abs(results["verification"]["both wide"]["eer"] - SPEC_EER) <= EER_ROOM


def test_no_phone_number_in_the_repo_is_real():
    """Every ten-digit number in code, docs and outputs is a 555-01xx number."""
    texts = [p for folder in (PACKAGE_DIR, PACKAGE_DIR.parent) for p in folder.glob("*.*")] + list(PACKAGE_DIR.glob("calls/*.py")) + list(OUTPUT_DIR.glob("*.*"))
    for path in texts:
        if path.suffix in {".py", ".md", ".csv", ".txt", ".json"}:
            for area, exchange, line in TEN_DIGITS.findall(path.read_text().replace("0123456789", "")):    # the digits themselves
                assert exchange == "555" and line.startswith("01"), f"{path.name}: {area}-{exchange}-{line}"


def test_versions_match_the_pins():
    from p13_telephony.reproduce import version_problems

    assert version_problems() == []


def test_a_stub_engine_runs_through_the_harness(monkeypatch):
    """No model needed: rows in, text and times out."""
    import numpy as np

    from p13_telephony import bench

    monkeypatch.setattr(bench, "engine_input", lambda *a, **k: np.zeros(16000, dtype=np.float32))
    out = bench.transcribe_rows("stub", [{"id": "x"}], "clean")
    assert out[0]["heard"] == "clip of 10 tenths" and out[0]["audio_s"] == 1.0
    json.dumps(out)


def test_no_saved_output_shows_a_home_folder():
    for path in [*OUTPUT_DIR.glob("*.*"), *PACKAGE_DIR.parent.glob("*.md")]:
        if path.suffix in {".md", ".csv", ".txt", ".json"}:
            assert "/home/" not in path.read_text(), path.name
