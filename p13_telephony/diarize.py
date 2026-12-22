"""Who speaks when: segmentation, embeddings, clustering.

What it is: sherpa-onnx runs three steps. pyannote's segmentation 3.0 marks up
to three voices in each 10 second window. WeSpeaker's ResNet34 turns each
piece into a vector. Clustering joins the pieces that sound alike.
Why it exists in a voice agent: the caller's phone number must come from the
caller's side of the call.

The stronger pipeline, pyannote community-1, sits behind a sign-up page, so it
is not used here and no figure of its own is claimed.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from p13_telephony import STORE_DIR
from p13_telephony.der import Turn
from p13_telephony.engines.base import Word

THRESHOLD = 0.5                     # clusters farther apart than this stay separate people
MIN_ON_S, MIN_OFF_S = 0.3, 0.5      # drop shorter turns, bridge shorter gaps


@lru_cache(maxsize=4)
def pipeline(speakers: int = -1, threshold: float = THRESHOLD):
    import sherpa_onnx as so

    paths = [STORE_DIR / f"models/{n}.onnx" for n in ("segmentation", "resnet34")]
    if not all(p.exists() for p in paths):
        raise FileNotFoundError("diarization models missing; run: ./vl -m p13_telephony fetch --only diarization")
    config = so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(
            pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(paths[0])), num_threads=1),
        embedding=so.SpeakerEmbeddingExtractorConfig(model=str(paths[1]), num_threads=1),
        clustering=so.FastClusteringConfig(num_clusters=speakers, threshold=threshold),
        min_duration_on=MIN_ON_S, min_duration_off=MIN_OFF_S)
    if not config.validate():
        raise ValueError("sherpa-onnx refused the diarization settings")
    return so.OfflineSpeakerDiarization(config)


# [S23] the three steps in one call
def diarize(x16: np.ndarray, speakers: int = -1, threshold: float = THRESHOLD) -> list[Turn]:
    """16 kHz samples to turns. speakers=-1 lets the clustering decide how many."""
    result = pipeline(speakers, threshold).process(x16.astype(np.float32))
    return [Turn(f"voice {s.speaker + 1}", s.start, s.end) for s in result.sort_by_start_time()]


def overlap_s(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def assign_words(words: list[Word], turns: list[Turn]) -> list[dict]:
    """Give each word to the turn it overlaps most, else to the nearest turn, then join neighbours."""
    lines: list[dict] = []
    for word in words:
        def fit(turn: Turn) -> tuple[float, float]:
            middle = (word.start_s + word.end_s) / 2
            return overlap_s(word.start_s, word.end_s, turn.start_s, turn.end_s), -abs(middle - (turn.start_s + turn.end_s) / 2)
        turn = max(turns, key=fit)
        if lines and lines[-1]["speaker"] == turn.speaker:
            lines[-1]["text"] += f" {word.text}"
            lines[-1]["end_s"] = round(word.end_s, 2)
        else:
            lines.append({"speaker": turn.speaker, "start_s": round(word.start_s, 2), "end_s": round(word.end_s, 2), "text": word.text})
    return lines
