"""Three models as ONNX files, run by sherpa-onnx.

Canary: encoder plus attention decoder, trained for several tasks.
Parakeet TDT: a transducer. It walks along the audio and, for each piece,
emits a token or moves on, and it also predicts how far to jump.
Zipformer: a transducer built for streaming. It hears 320 ms at a time and
never waits for the end of the sentence.
"""
from __future__ import annotations

import time

import numpy as np

from p13_telephony import MODEL_RATE_HZ, STORE_DIR
from p13_telephony.engines.base import Engine, Heard, Word
from p13_telephony.fetch import ZIPFORMER_PART

WORD_START = "\u2581"               # the mark that sentence-piece puts before a new word
STREAM_CHUNK_MS = 100               # how audio arrives from a call
TAIL_S = 0.66                       # silence that lets the last chunk through
LAST_WORD_S = 0.3


def words_from_tokens(tokens: list[str], times: list[float]) -> list[Word]:
    """Join word pieces. Each word ends where the next one starts."""
    words: list[Word] = []
    for token, start in zip(tokens, times):
        if token.startswith((WORD_START, " ")) or not words:
            words.append(Word(token.strip(WORD_START + " "), start, start + LAST_WORD_S))
        else:
            words[-1].text += token
            words[-1].end_s = max(words[-1].end_s, start)
    for word, following in zip(words, words[1:]):
        word.end_s = min(word.end_s, following.start_s)
    return [w for w in words if w.text]


class _Offline(Engine):
    recognizer = None

    def transcribe(self, x: np.ndarray) -> Heard:
        stream = self.recognizer.create_stream()
        stream.accept_waveform(MODEL_RATE_HZ, x.astype(np.float32))
        self.recognizer.decode_stream(stream)
        result = stream.result
        return Heard(result.text.strip(), words_from_tokens(list(result.tokens), list(result.timestamps)))


class Canary(_Offline):
    def __init__(self) -> None:
        import sherpa_onnx

        folder = STORE_DIR / "models/canary"
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_canary(
            encoder=str(folder / "encoder.int8.onnx"), decoder=str(folder / "decoder.int8.onnx"),
            tokens=str(folder / "tokens.txt"), src_lang="en", tgt_lang="en", num_threads=1)


class Parakeet(_Offline):
    def __init__(self) -> None:
        import sherpa_onnx

        folder = STORE_DIR / "models/parakeet"
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(folder / "encoder.int8.onnx"), decoder=str(folder / "decoder.int8.onnx"),
            joiner=str(folder / "joiner.int8.onnx"), tokens=str(folder / "tokens.txt"),
            num_threads=1, model_type="nemo_transducer")


class Zipformer(Engine):
    def __init__(self) -> None:
        import sherpa_onnx

        folder = STORE_DIR / "models/zipformer"
        parts = {p: str(folder / f"{p}-{ZIPFORMER_PART}") for p in ("encoder", "decoder", "joiner")}
        self.recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(folder / "tokens.txt"), num_threads=1, provider="cpu", **parts)

    def transcribe(self, x: np.ndarray) -> Heard:
        return self.stream(x)[0]

    # [S20] streaming: feed 100 ms, decode what is ready, note when text first appears
    def stream(self, x: np.ndarray, chunk_ms: int = STREAM_CHUNK_MS) -> tuple[Heard, list[dict]]:
        """Returns the final text and one row per chunk: audio heard, compute time, text so far."""
        stream, size, rows = self.recognizer.create_stream(), MODEL_RATE_HZ * chunk_ms // 1000, []
        padded = np.concatenate([x, np.zeros(int(TAIL_S * MODEL_RATE_HZ))]).astype(np.float32)
        for start in range(0, len(padded), size):
            began = time.perf_counter()
            stream.accept_waveform(MODEL_RATE_HZ, padded[start:start + size])
            if start + size >= len(padded):
                stream.input_finished()
            while self.recognizer.is_ready(stream):
                self.recognizer.decode_stream(stream)
            rows.append({"heard_s": min(start + size, len(padded)) / MODEL_RATE_HZ,
                         "compute_s": time.perf_counter() - began, "text": self.recognizer.get_result(stream).strip()})
        return Heard(rows[-1]["text"].lower()), rows
