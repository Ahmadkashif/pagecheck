"""What every engine must offer: 16 kHz samples in, text out.

What it is: a small registry plus the shared result type. To add an engine,
write a class with `transcribe` and add one line to ENGINES.
Why it exists in a voice agent: vendors change every few months. The harness
stays, and the next model is one small file.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Word:
    text: str
    start_s: float
    end_s: float


@dataclass
class Heard:
    text: str
    words: list[Word] = field(default_factory=list)     # empty when the engine gives no times


class Engine:
    """One loaded model. All engines run on one CPU thread."""

    def transcribe(self, x: np.ndarray) -> Heard:
        raise NotImplementedError


@dataclass(frozen=True)
class Entry:
    label: str
    family: str              # attention, transducer or CTC
    module: str
    streaming: bool = False
    max_jobs: int = 8        # memory limit, not a speed limit


# [S14] the six contestants
ENGINES = {
    "whisper-base": Entry("Whisper base.en", "attention", "whispers:OpenAIWhisper"),
    "whisper-small": Entry("Whisper small.en int8", "attention", "whispers:FasterWhisper"),
    "canary": Entry("Canary 180M flash int8", "attention", "sherpa:Canary"),
    "parakeet": Entry("Parakeet TDT 0.6B v2 int8", "transducer", "sherpa:Parakeet", max_jobs=4),
    "zipformer": Entry("Streaming Zipformer int8", "transducer", "sherpa:Zipformer", streaming=True),
    "wav2vec2": Entry("wav2vec2 base 960h", "CTC", "ctc:Wav2Vec2"),
}


def load_engine(name: str) -> Engine:
    if name == "stub":
        return StubEngine()
    module, cls = ENGINES[name].module.split(":")
    return getattr(importlib.import_module(f"p13_telephony.engines.{module}"), cls)()


class StubEngine(Engine):
    """A fake engine for tests. It "hears" how long the clip is."""

    def transcribe(self, x: np.ndarray) -> Heard:
        return Heard(f"clip of {len(x) // 1600} tenths")
