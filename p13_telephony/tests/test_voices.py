"""Diarization error and equal error rate against worked examples and a library."""
import numpy as np
import pytest

from p13_telephony import STORE_DIR
from p13_telephony.der import Turn, diarization_error
from p13_telephony.diarize import assign_words
from p13_telephony.engines.base import Word
from p13_telephony.verify import equal_error_rate, error_rates, trials

TRUTH = [Turn("ann", 0, 10), Turn("bob", 10, 20), Turn("ann", 18, 24)]
GUESS = [Turn("1", 0, 11), Turn("2", 11, 19), Turn("1", 19, 26)]


def test_der_by_hand():
    truth, guess = [Turn("a", 0, 6), Turn("b", 6, 10)], [Turn("x", 1, 7), Turn("y", 7, 11)]
    s = diarization_error(truth, guess, end_s=11)
    assert [round(s[k], 3) for k in ("missed", "false_alarm", "confusion", "der")] == [0.1, 0.1, 0.1, 0.3]


@pytest.mark.parametrize("collar_s, skip_overlap", [(0.0, False), (0.25, False), (0.25, True)])
def test_der_matches_pyannote_metrics(collar_s, skip_overlap):
    core = pytest.importorskip("pyannote.core")
    metrics = pytest.importorskip("pyannote.metrics.diarization")

    def annotation(turns):
        a = core.Annotation()
        for i, t in enumerate(turns):
            a[core.Segment(t.start_s, t.end_s), i] = t.speaker
        return a

    # pyannote counts the collar over both sides, so 0.25 s each side is 0.5 there
    library = metrics.DiarizationErrorRate(collar=2 * collar_s, skip_overlap=skip_overlap)
    theirs = library(annotation(TRUTH), annotation(GUESS), uem=core.Timeline([core.Segment(0, 26)]))
    assert diarization_error(TRUTH, GUESS, collar_s, skip_overlap, end_s=26)["der"] == pytest.approx(theirs, abs=0.002)


def test_words_go_to_the_voice_that_was_speaking():
    words = [Word("hello", 0.2, 0.6), Word("hi", 2.1, 2.4), Word("there", 2.5, 2.9)]
    lines = assign_words(words, [Turn("a", 0, 1), Turn("b", 2, 3)])
    assert [(l["speaker"], l["text"]) for l in lines] == [("a", "hello"), ("b", "hi there")]


def test_eer_by_hand():
    same, different = np.array([0.9, 0.8, 0.7, 0.3]), np.array([0.1, 0.2, 0.4, 0.0])
    rate, threshold = equal_error_rate(same, different)
    assert rate == pytest.approx(0.25)
    missed, let_in = error_rates(same, different, threshold)
    assert max(missed, let_in) <= 0.25


def test_trials_never_compare_a_clip_with_itself():
    vectors = np.eye(6)
    same, different = trials(["a", "a", "b", "b", "c", "c"], vectors, vectors)
    assert same.max() == 0 and different.max() == 0
    assert len(same) == 3 and len(different) == 12


@pytest.mark.skipif(not (STORE_DIR / "models/resnet34.onnx").exists(), reason="model not downloaded")
def test_features_match_sherpa_onnx():
    """Same settings, same embedding, so the arithmetic of log_mel is right."""
    sherpa = pytest.importorskip("sherpa_onnx")
    from p13_telephony.verify import embed

    x = (np.random.default_rng(0).normal(size=48000) * np.sin(np.arange(48000) / 900) * 0.1).astype(np.float32)
    extractor = sherpa.SpeakerEmbeddingExtractor(sherpa.SpeakerEmbeddingExtractorConfig(model=str(STORE_DIR / "models/resnet34.onnx"), num_threads=1))
    stream = extractor.create_stream()
    stream.accept_waveform(16000, x)
    stream.input_finished()
    theirs = np.array(extractor.compute(stream))
    assert embed(x, "resnet34", sherpa_settings=True) @ theirs / np.linalg.norm(theirs) > 0.999


def _count(n):
    import time
    end = time.monotonic() + 1.0
    while time.monotonic() < end:
        pass
    return n


def test_other_workers_stop_mid_job_while_the_file_exists(tmp_path):
    import threading
    import time

    from p13_telephony.pool import run_jobs

    lock, done = tmp_path / "busy", []
    thread = threading.Thread(target=lambda: done.append(run_jobs(_count, list(range(4)), 2, yield_to=str(lock))))
    lock.touch()
    thread.start()
    time.sleep(3)
    lock.unlink()
    thread.join(timeout=60)
    assert done == [[0, 1, 2, 3]]
