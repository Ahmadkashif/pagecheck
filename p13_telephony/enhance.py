"""Two noise removers to try in front of a recognizer: RNNoise and DeepFilterNet3.

What it is: RNNoise runs inside ffmpeg. DeepFilterNet3 runs from its authors'
ONNX files, with the framing, the features and the filtering written here.
Why it exists in a voice agent: cleaning the audio first sounds like an obvious
win. It can also smear the consonants a recognizer needs, so it is measured,
not assumed (see ablation.py).

DeepFilterNet3 in short: cut 48 kHz audio into 20 ms frames, describe each
frame by 32 loudness bands and 96 low frequency bins, let the network choose a
gain per band, and rebuild the bins below 4.8 kHz from five neighbouring
frames.
"""
from __future__ import annotations

import subprocess
from functools import lru_cache

import numpy as np

from p01_phoneline.resample import resample_to
from p13_telephony import PHONE_RATE_HZ, STORE_DIR

RNNOISE_DELAY = 80                          # samples at 8 kHz: ffmpeg returns the audio 10 ms late
FULL_RATE_HZ = 48_000                       # both tools were trained at this rate
FFT_SIZE, HOP = 960, 480
BANDS, MIN_BINS_PER_BAND = 32, 2
FILTER_BINS, FILTER_ORDER, LOOKAHEAD = 96, 5, 2
SMOOTHING = 0.99                            # running mean over about one second
BAND_MEAN_START_DB, BIN_MEAN_START = (-60.0, -90.0), (0.001, 0.0001)
DFN_DIR = STORE_DIR / "models/DeepFilterNet3_onnx/tmp/export"


def rnnoise(x8: np.ndarray, trained_on: str = "mp") -> np.ndarray:
    """ffmpeg: up to 48 kHz, RNNoise, back to 8 kHz.

    The model file matters. "mp" was trained on general noise. "sh" was trained on
    recording hiss, and turns a noisy phone call almost silent."""
    model = STORE_DIR / f"models/rnnoise_{trained_on}.rnnn"
    if not model.exists():
        raise FileNotFoundError("RNNoise model missing; run: ./vl -m p13_telephony fetch --only enhance")
    raw = ["-f", "f32le", "-ar", str(PHONE_RATE_HZ), "-ac", "1"]
    command = ["ffmpeg", "-v", "error", "-threads", "1", *raw, "-i", "pipe:0",
               "-af", f"aresample={FULL_RATE_HZ},arnndn=m={model},aresample={PHONE_RATE_HZ}", *raw, "pipe:1"]
    done = subprocess.run(command, input=np.pad(x8, (0, RNNOISE_DELAY * 4)).astype("<f4").tobytes(), capture_output=True, check=True)
    out = np.frombuffer(done.stdout, dtype="<f4").astype(np.float64)[RNNOISE_DELAY:]
    return np.pad(out, (0, max(0, len(x8) - len(out))))[:len(x8)]


@lru_cache(maxsize=1)
def band_widths() -> tuple[int, ...]:
    """How many FFT bins each loudness band holds: narrow at the bottom, wide at the top."""
    def to_erb(hz: float) -> float:
        return 9.265 * np.log1p(hz / (24.7 * 9.265))

    def to_hz(erb: float) -> float:
        return 24.7 * 9.265 * (np.exp(erb / 9.265) - 1)

    step, widths, previous, borrowed = to_erb(FULL_RATE_HZ / 2) / BANDS, [], 0, 0
    for i in range(1, BANDS + 1):
        edge = int(round(to_hz(i * step) / (FULL_RATE_HZ / FFT_SIZE)))
        width = edge - previous - borrowed
        borrowed = max(0, MIN_BINS_PER_BAND - width)
        widths.append(max(width, MIN_BINS_PER_BAND))
        previous = edge
    widths[-1] += FFT_SIZE // 2 + 1 - sum(widths)
    return tuple(widths)


def window() -> np.ndarray:
    n = np.arange(FFT_SIZE) + 0.5
    return np.sin(np.pi / 2 * np.sin(np.pi * n / FFT_SIZE) ** 2)


def to_frames(x48: np.ndarray) -> np.ndarray:
    padded = np.concatenate([np.zeros(HOP), x48, np.zeros(HOP + (-len(x48)) % HOP)])
    count = len(padded) // HOP - 1
    index = np.arange(FFT_SIZE) + HOP * np.arange(count)[:, None]
    return np.fft.rfft(padded[index] * window(), axis=1) / FFT_SIZE


def from_frames(spectrum: np.ndarray, samples: int) -> np.ndarray:
    frames = np.fft.irfft(spectrum * FFT_SIZE, n=FFT_SIZE, axis=1) * window()
    out = np.zeros(HOP * (len(frames) + 1))
    for i, frame in enumerate(frames):
        out[i * HOP:i * HOP + FFT_SIZE] += frame
    return out[HOP:HOP + samples]


def running_mean(values: np.ndarray, start: np.ndarray) -> np.ndarray:
    state, out = start.copy(), np.empty_like(values)
    for t, row in enumerate(values):
        state = row * (1 - SMOOTHING) + state * SMOOTHING
        out[t] = state
    return out


def features(spectrum: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Band loudness and low bins, each made relative to its own recent past."""
    edges = np.concatenate([[0], np.cumsum(band_widths())[:-1]])
    power = np.add.reduceat(np.abs(spectrum) ** 2, edges, axis=1) / np.array(band_widths())
    loudness = 10 * np.log10(power + 1e-10)
    bands = (loudness - running_mean(loudness, np.linspace(*BAND_MEAN_START_DB, BANDS))) / 40
    low = spectrum[:, :FILTER_BINS]
    bins = low / np.sqrt(running_mean(np.abs(low), np.linspace(*BIN_MEAN_START, FILTER_BINS)))
    return bands, bins


def ahead(x: np.ndarray) -> np.ndarray:
    """Let frame t see frame t + 2, as in training."""
    return np.concatenate([x[LOOKAHEAD:], np.zeros_like(x[:LOOKAHEAD])])


@lru_cache(maxsize=1)
def _networks():
    import onnxruntime

    if not DFN_DIR.exists():
        raise FileNotFoundError("DeepFilterNet3 missing; run: ./vl -m p13_telephony fetch --only enhance")
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return [onnxruntime.InferenceSession(str(DFN_DIR / f"{n}.onnx"), options, providers=["CPUExecutionProvider"])
            for n in ("enc", "erb_dec", "df_dec")]


# [S21] DeepFilterNet3: a gain per band, then a five-frame filter on the low bins
def dfn3_spectrum(spectrum: np.ndarray) -> np.ndarray:
    encoder, band_decoder, filter_decoder = _networks()
    bands, bins = (ahead(f) for f in features(spectrum))
    e0, e1, e2, e3, emb, c0, _ = encoder.run(None, {
        "feat_erb": bands[None, None].astype(np.float32),
        "feat_spec": np.stack([bins.real, bins.imag])[None].astype(np.float32)})
    gains = band_decoder.run(None, {"emb": emb, "e3": e3, "e2": e2, "e1": e1, "e0": e0})[0][0, 0]
    out = spectrum * np.repeat(gains, band_widths(), axis=1)
    taps = filter_decoder.run(None, {"emb": emb, "c0": c0})[0].reshape(len(spectrum), FILTER_BINS, FILTER_ORDER, 2)
    before = FILTER_ORDER - 1 - LOOKAHEAD
    padded = np.pad(spectrum[:, :FILTER_BINS], ((before, LOOKAHEAD), (0, 0)))
    out[:, :FILTER_BINS] = sum(padded[k:k + len(spectrum)] * (taps[:, :, k, 0] + 1j * taps[:, :, k, 1])
                               for k in range(FILTER_ORDER))
    return out


def dfn3(x: np.ndarray, rate_hz: int = PHONE_RATE_HZ) -> np.ndarray:
    x48 = resample_to(x, rate_hz, FULL_RATE_HZ)
    clean = from_frames(dfn3_spectrum(to_frames(x48)), len(x48))
    return resample_to(clean, FULL_RATE_HZ, rate_hz)[:len(x)]


def enhance(x8: np.ndarray, front: str) -> np.ndarray:
    return {"none": lambda x: x, "rnnoise": rnnoise, "rnnoise_sh": lambda x: rnnoise(x, "sh"), "dfn3": dfn3}[front](x8)


def si_sdr_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    """How much of the estimate is the reference, whatever its volume."""
    n = min(len(reference), len(estimate))
    r, e = reference[:n] - reference[:n].mean(), estimate[:n] - estimate[:n].mean()
    target = (e @ r) / (r @ r) * r
    return float(10 * np.log10((target @ target) / ((e - target) @ (e - target) + 1e-20)))
