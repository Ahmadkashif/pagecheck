"""Synthetic English voices for the scripted calls and part of the test set.

What it is: espeak-ng turns English into phonemes, Kokoro-82M turns phonemes
into speech. The Kokoro model file is the one P5 downloaded, opened read-only.
Why it exists in a voice agent: the calls need two sides and a known script.
Synthetic speech is easier to recognize than a real caller, so every clip
made here is flagged and never pooled with human ones.
"""
from __future__ import annotations

import ctypes
import json
import re
from functools import lru_cache

import numpy as np

from p01_phoneline.resample import resample_to
from p13_telephony import MODEL_RATE_HZ, STORE_DIR
from p13_telephony.fetch import BORROWED, ENGLISH_VOICES

VOICE_RATE_HZ = 24_000
STYLE_SIZE = 256
MAX_PHONEMES = 480                      # Kokoro's limit is 510 symbols
ESPEAK_IPA_WITH_TIES = (ord("^") << 8) | 0x80 | 0x02
ESPEAK_UTF8, ESPEAK_RETRIEVAL = 1, 1

# espeak writes some sounds with several symbols where Kokoro was trained on one.
TO_KOKORO = (
    ("a^ɪ", "I"), ("a^ʊ", "W"), ("d^ʒ", "ʤ"), ("e^ɪ", "A"), ("t^ʃ", "ʧ"), ("ɔ^ɪ", "Y"), ("o^ʊ", "O"), ("ə^ʊ", "Q"),
    ("ə^l", "ᵊl"), ("ʔn̩", "tᵊn"), ("ʔ", "t"), ("ʲ", ""), ("ɚ", "əɹ"), ("ɜːɹ", "ɜɹ"), ("ɜː", "ɜɹ"), ("ɪə", "iə"),
    ("r", "ɹ"), ("x", "k"), ("ç", "k"), ("ɐ", "ə"), ("ɬ", "l"), ("̃", ""), ("ɾ", "T"), ("ː", ""), ("^", ""), ("ɹɹ", "ɹ"),
)
PUNCTUATION = re.compile(r"([,.?!;:]+)\s*")


@lru_cache(maxsize=1)
def _espeak():
    import espeakng_loader

    library = ctypes.CDLL(espeakng_loader.get_library_path())
    library.espeak_TextToPhonemes.restype = ctypes.c_char_p
    library.espeak_TextToPhonemes.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_int, ctypes.c_int]
    if library.espeak_Initialize(ESPEAK_RETRIEVAL, 0, espeakng_loader.get_data_path().encode(), 0) < 0:
        raise RuntimeError("espeak-ng did not start")
    return library


def _raw_phonemes(text: str, language: str) -> str:
    library = _espeak()
    library.espeak_SetVoiceByName(language.encode())
    pointer = ctypes.c_char_p(text.encode())
    parts = []
    while pointer.value:
        parts.append(library.espeak_TextToPhonemes(ctypes.byref(pointer), ESPEAK_UTF8, ESPEAK_IPA_WITH_TIES).decode())
    return " ".join(parts)


@lru_cache(maxsize=4096)
def phonemes(text: str, language: str = "en-us") -> str:
    """English to Kokoro's symbols. Punctuation is kept, because it carries the pauses."""
    pieces = PUNCTUATION.split(text.strip())
    out = []
    for i, piece in enumerate(pieces):
        if i % 2:
            out.append(piece[0] + " ")
        elif piece.strip():
            sounds = _raw_phonemes(piece, language)
            for old, new in TO_KOKORO:
                sounds = sounds.replace(old, new)
            out.append(re.sub(r"(\S)̩", r"ᵊ\1", sounds).strip())
    return "".join(out).strip()


@lru_cache(maxsize=1)
def _kokoro():
    import onnxruntime

    model = BORROWED["Kokoro model (P5)"]
    if not model.exists():
        raise FileNotFoundError("the Kokoro model from P5 is missing (data/kokoro_onnx)")
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    vocabulary = json.loads(BORROWED["Kokoro symbols (P5)"].read_text())["model"]["vocab"]
    return onnxruntime.InferenceSession(str(model), options, providers=["CPUExecutionProvider"]), vocabulary


@lru_cache(maxsize=len(ENGLISH_VOICES))
def _style(voice: str) -> np.ndarray:
    return np.fromfile(STORE_DIR / f"voices/{voice}.bin", dtype=np.float32).reshape(-1, 1, STYLE_SIZE)


def say(text: str, voice: str = "af_heart", speed: float = 1.0) -> np.ndarray:
    """Text to 16 kHz speech."""
    engine, vocabulary = _kokoro()
    symbols = phonemes(text, "en-gb" if voice.startswith("b") else "en-us")
    ids = [vocabulary[c] for c in symbols if c in vocabulary][:MAX_PHONEMES]
    audio = engine.run(None, {"input_ids": np.array([[0, *ids, 0]], dtype=np.int64),
                              "style": _style(voice)[len(ids)],
                              "speed": np.array([speed], dtype=np.float32)})[0]
    return resample_to(np.asarray(audio, dtype=np.float64).ravel(), VOICE_RATE_HZ, MODEL_RATE_HZ)
