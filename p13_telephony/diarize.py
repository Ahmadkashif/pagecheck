"""Who speaks when: segmentation, embeddings, clustering.

What it is: three steps. pyannote's segmentation 3.0 marks up to three voices
in each 10 second window. A speaker model turns each voice in each window into
a vector. Clustering joins the vectors that sound alike, and a vote over the
windows gives the turns. `engine="sherpa"` runs the ready-made version from
sherpa-onnx, for comparison.
Why it exists in a voice agent: the caller's phone number must come from the
caller's side of the call.

The stronger pipeline, pyannote community-1, sits behind a sign-up page, so it
is not used here and no figure of its own is claimed.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from p13_telephony import MODEL_RATE_HZ, STORE_DIR
from p13_telephony.der import Turn
from p13_telephony.engines.base import Word

WINDOW_S, STEP_S = 10.0, 2.5
FRAME_SHIFT, FRAME_SPAN = 270, 991          # samples: how the segmentation model steps through the audio
LOCAL_VOICES = 3
POWERSET = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]])   # class -> who talks
SURE_S, SHORTEST_S = 1.5, 0.3               # enough speech to help form a group; too little to embed at all
THRESHOLD = 0.7                             # groups farther apart than this stay separate people
MIN_ON_S, MIN_OFF_S = 0.3, 0.5              # drop shorter turns, bridge shorter gaps
EMBEDDER = "resnet34"


@lru_cache(maxsize=1)
def segmentation_model():
    import onnxruntime

    path = STORE_DIR / "models/segmentation.onnx"
    if not path.exists():
        raise FileNotFoundError("diarization models missing; run: ./vl -m p13_telephony fetch --only diarization")
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


# [S22] step 1: who talks in each window, under local names 0, 1, 2
def segment(x16: np.ndarray, step_s: float) -> tuple[np.ndarray, np.ndarray]:
    """(window starts in samples, activity: windows x frames x 3)."""
    size, step = int(WINDOW_S * MODEL_RATE_HZ), int(step_s * MODEL_RATE_HZ)
    starts = np.arange(0, max(1, len(x16) - size + step), step)
    padded = np.pad(x16, (0, starts[-1] + size - len(x16) if starts[-1] + size > len(x16) else 0)).astype(np.float32)
    model = segmentation_model()
    logits = [model.run(None, {"x": padded[None, None, s:s + size]})[0][0] for s in starts]
    return starts, POWERSET[np.argmax(np.stack(logits), axis=2)]


def frame_samples(frames: np.ndarray) -> np.ndarray:
    """Middle of each frame, in samples from the start of its window."""
    return frames * FRAME_SHIFT + FRAME_SPAN // 2


# step 2: one vector per voice per window, from the parts where that voice talks alone
def voice_vectors(x16: np.ndarray, starts: np.ndarray, active: np.ndarray) -> tuple[list[tuple[int, int]], np.ndarray, np.ndarray]:
    from p13_telephony.verify import embed

    keys, vectors, seconds = [], [], []
    alone = active.sum(axis=2, keepdims=True) == 1
    for w, start in enumerate(starts):
        for v in range(LOCAL_VOICES):
            talks, solo = active[w, :, v] == 1, (active[w] * alone[w])[:, v] == 1
            use = solo if solo.sum() * FRAME_SHIFT >= SHORTEST_S * MODEL_RATE_HZ else talks
            if use.sum() * FRAME_SHIFT < SHORTEST_S * MODEL_RATE_HZ:
                continue
            at = (start + np.flatnonzero(use)[:, None] * FRAME_SHIFT + FRAME_SPAN // 2 - FRAME_SHIFT // 2 + np.arange(FRAME_SHIFT)).ravel()
            piece = x16[at[at < len(x16)]]
            if len(piece) >= SHORTEST_S * MODEL_RATE_HZ:
                keys.append((w, v))
                vectors.append(embed(piece, EMBEDDER))
                seconds.append(len(piece) / MODEL_RATE_HZ)
    return keys, np.array(vectors), np.array(seconds)


# step 3: join vectors that sound alike; two voices in one window are never the same person
def group(keys: list[tuple[int, int]], vectors: np.ndarray, seconds: np.ndarray, speakers: int, threshold: float) -> np.ndarray:
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.optimize import linear_sum_assignment

    sure = np.flatnonzero(seconds >= SURE_S)
    sure = sure if len(sure) >= max(2, speakers) else np.arange(len(vectors))
    if len(sure) < 2:
        return np.zeros(len(vectors), dtype=int)
    tree = linkage(vectors[sure], "average", metric="cosine")
    found = fcluster(tree, speakers, "maxclust") if speakers > 0 else fcluster(tree, threshold, "distance")
    centres = np.stack([vectors[sure][found == g].mean(axis=0) for g in np.unique(found)])
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    likeness, windows = vectors @ centres.T, np.array([w for w, _ in keys])
    label = np.argmax(likeness, axis=1)
    for w in np.unique(windows):
        members = np.flatnonzero(windows == w)
        rows, columns = linear_sum_assignment(-likeness[members])
        label[members[rows]] = columns
    return label


def vote(starts, active, keys, label, samples: int) -> np.ndarray:
    """People x frames. Each window votes; the number of voices is the average the windows saw."""
    total = samples // FRAME_SHIFT + 1
    votes, seen, count = np.zeros((label.max() + 1, total)), np.zeros(total), np.zeros(total)
    inside = np.arange(active.shape[1])
    for w, start in enumerate(starts):
        at = (start + frame_samples(inside)) // FRAME_SHIFT
        ok = at < total
        seen[at[ok]] += 1
        count[at[ok]] += active[w, ok].sum(axis=1)
        for (kw, v), person in zip(keys, label):
            if kw == w:
                votes[person, at[ok]] += active[w, ok, v]
    wanted = np.rint(count / np.maximum(seen, 1)).astype(int)
    rank = np.argsort(np.argsort(-votes, axis=0, kind="stable"), axis=0, kind="stable")
    return (rank < wanted) & (votes > 0)


def to_turns(people: np.ndarray) -> list[Turn]:
    turns, frame_s = [], FRAME_SHIFT / MODEL_RATE_HZ
    for p, row in enumerate(people):
        edges = np.flatnonzero(np.diff(np.r_[0, row.astype(int), 0]))
        runs: list[list[float]] = []
        for start, end in zip(edges[::2] * frame_s, edges[1::2] * frame_s):
            if runs and start - runs[-1][1] < MIN_OFF_S:
                runs[-1][1] = end
            else:
                runs.append([start, end])
        turns += [Turn(f"voice {p + 1}", float(a), float(b)) for a, b in runs if b - a >= MIN_ON_S]
    return sorted(turns, key=lambda t: t.start_s)


# Two people on a phone line sound alike to the segmentation model, and it often gives both one
# name. They do take turns, so for calls every pause is a cut, and each piece gets its own vector.
def cut_at_pauses(starts: np.ndarray, active: np.ndarray, samples: int) -> list[tuple[int, int]]:
    """Pieces of speech in frames, cut at pauses and where most windows see the voice change."""
    total = samples // FRAME_SHIFT + 1
    speech, changed, seen = np.zeros(total), np.zeros(total), np.zeros(total)
    for start, window in zip(starts, active):
        at = (start + frame_samples(np.arange(len(window)))) // FRAME_SHIFT
        ok = at < total
        seen[at[ok]] += 1
        speech[at[ok]] += window[ok].any(axis=1)
        moved = np.r_[False, (window[1:] != window[:-1]).any(axis=1) & window[1:].any(axis=1) & window[:-1].any(axis=1)]
        changed[at[ok]] += moved[ok]
    on = speech > seen / 2
    on[changed > seen / 2] = False
    edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    return [(a, b) for a, b in zip(edges[::2], edges[1::2])]


def diarize_call(x16: np.ndarray, speakers: int = 2) -> list[Turn]:
    """Phone calls: a known number of people who take turns."""
    from p13_telephony.verify import embed

    starts, active = segment(x16, STEP_S)
    pieces = [(a * FRAME_SHIFT, min(b * FRAME_SHIFT, len(x16))) for a, b in cut_at_pauses(starts, active, len(x16))]
    pieces = [(a, b) for a, b in pieces if b - a >= SHORTEST_S * MODEL_RATE_HZ]
    if not pieces:
        return []
    vectors = np.array([embed(x16[a:b], EMBEDDER) for a, b in pieces])
    seconds = np.array([(b - a) / MODEL_RATE_HZ for a, b in pieces])
    label = group([(i, 0) for i in range(len(pieces))], vectors, seconds, speakers, THRESHOLD)
    return [Turn(f"voice {k + 1}", float(a / MODEL_RATE_HZ), float(b / MODEL_RATE_HZ)) for k, (a, b) in zip(label, pieces)]


def prepare(x16: np.ndarray) -> dict:
    """The slow half: steps 1 and 2. The threshold is not used yet, so a sweep can reuse this."""
    starts, active = segment(x16, STEP_S)
    keys, vectors, seconds = voice_vectors(x16, starts, active)
    return {"starts": starts, "active": active, "keys": np.array(keys), "vectors": vectors, "seconds": seconds, "samples": np.array(len(x16))}


def finish(ready: dict, speakers: int = -1, threshold: float = THRESHOLD) -> list[Turn]:
    keys = [(int(w), int(v)) for w, v in ready["keys"]]
    if not keys:
        return []
    label = group(keys, ready["vectors"], ready["seconds"], speakers, threshold)
    return to_turns(vote(ready["starts"], ready["active"], keys, label, int(ready["samples"])))


def diarize(x16: np.ndarray, speakers: int = -1, threshold: float = THRESHOLD, engine: str = "own") -> list[Turn]:
    """16 kHz samples to turns. speakers=-1 lets the clustering decide how many."""
    if engine == "sherpa":
        return sherpa_diarize(x16, speakers, threshold)
    return finish(prepare(x16), speakers, threshold)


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


def sherpa_diarize(x16: np.ndarray, speakers: int, threshold: float) -> list[Turn]:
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
