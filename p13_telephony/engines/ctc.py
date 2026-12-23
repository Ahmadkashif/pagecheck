"""wav2vec2 with a CTC head: one letter guess every 20 ms, then collapse repeats.

There is no decoder and no language model behind it, so it writes what it
hears, letter by letter. P8 builds CTC from scratch.
"""
from __future__ import annotations

import numpy as np

from p13_telephony import MODEL_RATE_HZ, STORE_DIR
from p13_telephony.engines.base import Engine, Heard


class Wav2Vec2(Engine):
    def __init__(self) -> None:
        import torch
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        folder = str(STORE_DIR / "models/wav2vec2")
        self.torch = torch
        self.processor = Wav2Vec2Processor.from_pretrained(folder, local_files_only=True)
        self.model = Wav2Vec2ForCTC.from_pretrained(folder, local_files_only=True).eval()

    def transcribe(self, x: np.ndarray) -> Heard:
        inputs = self.processor(x.astype(np.float32), sampling_rate=MODEL_RATE_HZ, return_tensors="pt")
        with self.torch.inference_mode():
            best = self.model(inputs.input_values).logits.argmax(dim=-1)
        return Heard(self.processor.batch_decode(best)[0].lower())
