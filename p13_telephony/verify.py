"""Is this the same speaker? ECAPA embeddings, the equal error rate, a threshold.

What it is: WeSpeaker's ECAPA-TDNN (512 channels, large-margin fine-tuned,
trained on VoxCeleb2) as an ONNX file. The log-mel features it needs are
written here. Two clips are compared by the cosine of their embeddings.
Why it exists in a voice agent: diarization uses the same idea to decide who
is talking, and a bank uses it to decide whom to trust.

The well-known 0.80% belongs to another model, SpeechBrain's ECAPA, on another
test, VoxCeleb1-O. It is context here, not a target.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache

import numpy as np

from p01_phoneline.io import load_audio
from p13_telephony import DATA_DIR, MODEL_RATE_HZ, SEED, STORE_DIR

WINDOW, HOP, FFT_SIZE = 400, 160, 512       # 25 ms, 10 ms at 16 kHz
MEL_BANDS, LOW_HZ, HIGH_HZ = 80, 20.0, 8000.0
SHERPA_HIGH_HZ = 7600.0
PRE_EMPHASIS = 0.97
INT16_SCALE = 32768.0
CLIPS_PER_SPEAKER = 10
CLIP_SECONDS = (4.0, 12.0)
BANDS = ("wide", "phone")


@lru_cache(maxsize=2)
def mel_filters(high_hz: float = HIGH_HZ) -> np.ndarray:
    """80 triangles, evenly spaced on the mel scale (Kaldi's recipe)."""
    def mel(hz):
        return 1127.0 * np.log1p(np.asarray(hz) / 700.0)

    centres = np.linspace(mel(LOW_HZ), mel(high_hz), MEL_BANDS + 2)
    bins = mel(np.arange(FFT_SIZE // 2) * MODEL_RATE_HZ / FFT_SIZE)
    up = (bins - centres[:-2, None]) / (centres[1:-1] - centres[:-2])[:, None]
    down = (centres[2:, None] - bins) / (centres[2:] - centres[1:-1])[:, None]
    return np.maximum(0.0, np.minimum(up, down))


def cut_frames(x: np.ndarray, mirror_edges: bool) -> np.ndarray:
    """25 ms pieces every 10 ms. Mirrored edges give one frame per hop."""
    if not mirror_edges:
        count = 1 + (len(x) - WINDOW) // HOP
        return x[np.arange(WINDOW) + HOP * np.arange(count)[:, None]]
    starts = HOP * np.arange((len(x) + HOP // 2) // HOP) + (HOP - WINDOW) // 2
    at = np.arange(WINDOW) + starts[:, None]
    at = np.where(at < 0, -at - 1, at)
    return x[np.where(at >= len(x), 2 * len(x) - 1 - at, at)]


def log_mel(x: np.ndarray, sherpa_settings: bool = False) -> np.ndarray:
    """Frames x 80, with each band's mean removed, as WeSpeaker trains it.

    sherpa_settings switches to the choices inside sherpa-onnx: another window,
    mirrored edges and a top of 7,600 Hz. With them this function gives the
    same embedding as sherpa-onnx, which is how it was checked.
    """
    frames = cut_frames(x.astype(np.float64) * INT16_SCALE, sherpa_settings)
    frames = frames - frames.mean(axis=1, keepdims=True)
    frames = np.concatenate([frames[:, :1] * (1 - PRE_EMPHASIS), frames[:, 1:] - PRE_EMPHASIS * frames[:, :-1]], axis=1)
    window = np.hanning(WINDOW) ** 0.85 if sherpa_settings else np.hamming(WINDOW)
    power = np.abs(np.fft.rfft(frames * window, n=FFT_SIZE, axis=1)[:, :FFT_SIZE // 2]) ** 2
    logs = np.log(np.maximum(power @ mel_filters(SHERPA_HIGH_HZ if sherpa_settings else HIGH_HZ).T, np.finfo(np.float32).eps))
    return (logs - logs.mean(axis=0)).astype(np.float32)


@lru_cache(maxsize=2)
def _model(name: str):
    import onnxruntime

    path = STORE_DIR / f"models/{name}.onnx"
    if not path.exists():
        raise FileNotFoundError(f"{path.name} is missing; run: ./vl -m p13_telephony fetch")
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def embed(x: np.ndarray, model: str = "ecapa512", sherpa_settings: bool = False) -> np.ndarray:
    """One clip to one unit-length vector."""
    vector = _model(model).run(None, {"feats": log_mel(x, sherpa_settings)[None]})[0][0]
    return vector / np.linalg.norm(vector)


# [S24] the equal error rate: slide the threshold until both mistakes are equally common
def equal_error_rate(same: np.ndarray, different: np.ndarray) -> tuple[float, float]:
    """Returns (rate, threshold)."""
    same, different = np.sort(same), np.sort(different)
    thresholds = np.unique(np.concatenate([same, different]))
    missed = np.searchsorted(same, thresholds, side="left") / len(same)
    accepted = 1 - np.searchsorted(different, thresholds, side="left") / len(different)
    best = int(np.argmin(np.abs(missed - accepted)))
    return float((missed[best] + accepted[best]) / 2), float(thresholds[best])


# [S25] the same threshold on other audio gives other mistakes
def error_rates(same: np.ndarray, different: np.ndarray, threshold: float) -> tuple[float, float]:
    """(true speakers turned away, strangers let in) at one threshold."""
    return float(np.mean(same < threshold)), float(np.mean(different >= threshold))


def trial_clips(seed: int = SEED) -> list[tuple[str, str]]:
    """(speaker, path) for 80 LibriSpeech speakers, ten clips each, spread over chapters."""
    import soundfile

    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for part in ("dev-clean", "test-clean"):
        for path in sorted((DATA_DIR / "LibriSpeech" / part).glob("*/*/*.flac")):
            if CLIP_SECONDS[0] <= soundfile.info(str(path)).duration <= CLIP_SECONDS[1]:
                groups[path.parts[-3]].append(str(path))
    return [(s, paths[i]) for s, paths in sorted(groups.items())
            for i in sorted(rng.permutation(len(paths))[:CLIPS_PER_SPEAKER])]


def embed_clip(job: tuple[str, str]) -> np.ndarray:
    """(path, band) to an embedding. Runs in a worker process."""
    from p13_telephony.telephony import for_engine, make_telephony

    path, band = job
    x, rate_hz = load_audio(path)
    return embed(x if band == "wide" else for_engine(make_telephony(x, rate_hz, name=path)))


def trials(speakers: list[str], left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every pair of clips once: (scores of same-speaker pairs, scores of different-speaker pairs)."""
    names = np.array(speakers)
    i, j = np.triu_indices(len(names), k=1)
    scores, same = np.einsum("ij,ij->i", left[i], right[j]), names[i] == names[j]
    return scores[same], scores[~same]
