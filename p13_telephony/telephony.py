"""The phone line: 16 kHz speech in, noisy 8 kHz mu-law speech out.

What it is: resample to 8 kHz, keep 300 to 3400 Hz, add real background noise
at a chosen level, squeeze every sample into one mu-law byte, and optionally
lose some 20 ms packets. The filters, resampler and codec come from P1.
Why it exists in a voice agent: recognizers are sold on clean 16 kHz speech.
Callers arrive through this.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from p01_phoneline.filters import bandpass_taps, filter_same
from p01_phoneline.g711 import g711_ulaw_decode, g711_ulaw_encode
from p01_phoneline.io import float_to_int16, int16_to_float, load_audio
from p01_phoneline.resample import resample_to
from p13_telephony import MODEL_RATE_HZ, PHONE_RATE_HZ, SEED, STORE_DIR
from p13_telephony.fetch import DEMAND_SCENES

BAND_LOW_HZ, BAND_HIGH_HZ = 300.0, 3400.0
BAND_TAPS = 257
FRAME_MS = 20
ACTIVE_RANGE_DB = 40.0          # frames this far below the loudest frame count as silence
SPEECH_LEVEL_DBFS = -26.0       # a normal speaking level on a phone line
PEAK_LIMIT = 0.98
NOISE_SCENES = tuple(DEMAND_SCENES)


@dataclass(frozen=True)
class Line:
    """One phone condition. snr_db None means no added noise."""
    snr_db: float | None = None
    scene: str | None = None            # None picks a scene from the clip's name
    bandpass: bool = True
    loss: float = 0.0                   # fraction of 20 ms packets that never arrive
    snr_by: str = "power"               # "peak" is the wrong way, kept as a fault
    seed: int = SEED


def frame_powers(x: np.ndarray, rate_hz: int) -> np.ndarray:
    size = rate_hz * FRAME_MS // 1000
    count = max(1, len(x) // size)
    padded = np.pad(x, (0, max(0, count * size - len(x))))
    return np.mean(padded[:count * size].reshape(count, size) ** 2, axis=1)


def active_power(x: np.ndarray, rate_hz: int) -> float:
    """Mean power of the frames that hold speech, so pauses don't lower the level."""
    powers = frame_powers(x, rate_hz)
    floor = powers.max() * 10 ** (-ACTIVE_RANGE_DB / 10)
    return float(powers[powers >= floor].mean())


@lru_cache(maxsize=len(NOISE_SCENES))
def noise_scene(scene: str) -> np.ndarray:
    """One DEMAND recording (5 minutes, 16 kHz), already in the phone band at 8 kHz."""
    folder = STORE_DIR / f"noise/{DEMAND_SCENES[scene]}_16k"
    found = sorted(folder.rglob("ch01.wav"))
    if not found:
        raise FileNotFoundError(f"no {scene} noise; run: ./vl -m p13_telephony fetch --only noise")
    x, rate_hz = load_audio(found[0])
    return to_phone_band(x, rate_hz)


# [S9] what the line keeps: 8,000 samples a second, 300 to 3400 Hz
def to_phone_band(x: np.ndarray, rate_hz: int, bandpass: bool = True) -> np.ndarray:
    x8 = resample_to(x, rate_hz, PHONE_RATE_HZ)
    if not bandpass:
        return x8
    return filter_same(x8, bandpass_taps(BAND_TAPS, BAND_LOW_HZ, BAND_HIGH_HZ, PHONE_RATE_HZ))


def pick_noise(name: str, samples: int, line: Line) -> np.ndarray:
    """The same clip always gets the same scene and the same stretch of noise."""
    rng = np.random.default_rng([line.seed, zlib.crc32(name.encode())])
    scene = line.scene or NOISE_SCENES[int(rng.integers(len(NOISE_SCENES)))]
    noise = noise_scene(scene)
    start = int(rng.integers(max(1, len(noise) - samples)))
    return np.resize(noise[start:start + samples], samples)


# [S11] set the noise level from power, then add
def mix(speech: np.ndarray, noise: np.ndarray, snr_db: float, by: str = "power") -> np.ndarray:
    if by == "peak":        # fault: peaks say little about how loud a sound is
        gain = np.abs(speech).max() / np.abs(noise).max() / 10 ** (snr_db / 20)
    else:
        wanted = active_power(speech, PHONE_RATE_HZ) / 10 ** (snr_db / 10)
        gain = np.sqrt(wanted / np.mean(noise ** 2))
    return speech + gain * noise


# [S10] one byte per sample: G.711 mu-law there and back
def through_codec(x8: np.ndarray) -> np.ndarray:
    return int16_to_float(g711_ulaw_decode(g711_ulaw_encode(float_to_int16(x8)))).astype(np.float64)


def lose_packets(x8: np.ndarray, fraction: float, rng: np.random.Generator) -> np.ndarray:
    size = PHONE_RATE_HZ * FRAME_MS // 1000
    out = x8.copy()
    for start in range(0, len(out), size):
        if rng.random() < fraction:
            out[start:start + size] = 0.0
    return out


def make_telephony(x: np.ndarray, rate_hz: int, line: Line = Line(), name: str = "clip") -> np.ndarray:
    """The full line. Returns 8 kHz samples as the far end would decode them."""
    speech = to_phone_band(x, rate_hz, line.bandpass)
    speech = speech * 10 ** (SPEECH_LEVEL_DBFS / 20) / np.sqrt(active_power(speech, PHONE_RATE_HZ) + 1e-12)
    if line.snr_db is not None:
        speech = mix(speech, pick_noise(name, len(speech), line), line.snr_db, line.snr_by)
    peak = np.abs(speech).max()
    if peak > PEAK_LIMIT:
        speech = speech * PEAK_LIMIT / peak
    heard = through_codec(speech)
    if line.loss:
        heard = lose_packets(heard, line.loss, np.random.default_rng([line.seed, zlib.crc32(name.encode()), 1]))
    return heard


# [S12] 16,000 samples a second again, but nothing above 4 kHz comes back
def for_engine(x8: np.ndarray) -> np.ndarray:
    return resample_to(x8, PHONE_RATE_HZ, MODEL_RATE_HZ).astype(np.float32)
