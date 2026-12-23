"""Whisper twice: OpenAI's own code (base.en) and CTranslate2 in int8 (small.en).

Whisper is an encoder and an attention decoder. It always listens to a
30 second window, so a 2 second clip costs as much as a 20 second one.
Decoding is fixed: greedy, no memory of earlier text, no second tries at a
higher temperature. That keeps results repeatable.
"""
from __future__ import annotations

import numpy as np

from p13_telephony import STORE_DIR
from p13_telephony.engines.base import Engine, Heard, Word
from p13_telephony.fetch import BORROWED


class OpenAIWhisper(Engine):
    def __init__(self) -> None:
        import whisper

        self.model = whisper.load_model(str(BORROWED["Whisper base.en (P14)"]), device="cpu")

    def transcribe(self, x: np.ndarray) -> Heard:
        result = self.model.transcribe(x.astype(np.float32), language="en", temperature=0.0, fp16=False,
                                       condition_on_previous_text=False)
        return Heard(result["text"].strip())


class FasterWhisper(Engine):
    def __init__(self) -> None:
        from faster_whisper import WhisperModel

        self.model = WhisperModel(str(STORE_DIR / "models/small.en"), device="cpu", compute_type="int8",
                                  cpu_threads=1, num_workers=1)

    def transcribe(self, x: np.ndarray, words: bool = False) -> Heard:
        segments, _ = self.model.transcribe(x.astype(np.float32), language="en", beam_size=1, temperature=0.0,
                                            condition_on_previous_text=False, word_timestamps=words)
        segments = list(segments)
        found = [Word(w.word.strip(), w.start, w.end) for s in segments for w in (s.words or [])]
        return Heard(" ".join(s.text.strip() for s in segments), found)
