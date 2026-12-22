"""The three evaluation sets, chosen once by a fixed seed.

read    100 LibriSpeech test-clean clips: people reading books, 40 speakers.
accent  EdAcc clips: conversations in many English accents.
alnum   200 clips of numbers, emails and codes (see alnum.py).

Each set is a folder of 16 kHz WAV files and one manifest. The phone line and
the noise are added later, in memory, so every condition starts from the same
recording.
"""
from __future__ import annotations

import io
import json
import random
import re
from collections import defaultdict

import numpy as np

from p01_phoneline.io import load_audio, write_wav
from p01_phoneline.resample import resample_to
from p13_telephony import DATA_DIR, MODEL_RATE_HZ, SEED, STORE_DIR
from p13_telephony import alnum

SET_DIR = STORE_DIR / "sets"
READ_CLIPS, ACCENT_CLIPS = 100, 100
CLIP_SECONDS = (2.5, 12.0)
MIN_WORDS = 5


def spread(groups: dict[str, list], count: int, rng: random.Random) -> list:
    """Take one item from each speaker in turn until there are enough."""
    for items in groups.values():
        rng.shuffle(items)
    order, chosen = sorted(groups), []
    while len(chosen) < count and any(groups.values()):
        for speaker in order:
            if groups[speaker] and len(chosen) < count:
                chosen.append(groups[speaker].pop())
    return chosen


def build_read(folder) -> list[dict]:
    import soundfile

    groups = defaultdict(list)
    for listing in sorted((DATA_DIR / "LibriSpeech/test-clean").rglob("*.trans.txt")):
        for line in listing.read_text().splitlines():
            name, text = line.split(" ", 1)
            path = listing.parent / f"{name}.flac"
            if CLIP_SECONDS[0] <= soundfile.info(str(path)).duration <= CLIP_SECONDS[1]:
                groups[name.split("-")[0]].append((path, text.lower()))
    rows = []
    for i, (path, text) in enumerate(spread(groups, READ_CLIPS, random.Random(SEED))):
        x, rate_hz = load_audio(path)
        write_wav(folder / f"read-{i:03d}.wav", resample_to(x, rate_hz, MODEL_RATE_HZ), MODEL_RATE_HZ)
        rows.append({"id": f"read-{i:03d}", "text": text, "voice_kind": "human", "source": path.stem})
    return rows


def edacc_rows():
    """Every row of the downloaded slices, with a name that finds it again."""
    import pyarrow.parquet as parquet

    for path in sorted((STORE_DIR / "edacc").glob("part-*.parquet")):
        position = 0
        for batch in parquet.ParquetFile(path).iter_batches(batch_size=50, columns=["speaker", "text", "accent", "audio"]):
            for row in batch.to_pylist():
                yield f"{path.stem} row {position}", row
                position += 1


def build_accent(folder) -> list[dict]:
    """EdAcc: only plain sentences, without overlap marks or cut words."""
    import soundfile

    groups, kept = defaultdict(list), {}
    for name, row in edacc_rows():
        info = soundfile.info(io.BytesIO(row["audio"]["bytes"]))
        plain = not re.search(r"[<>\[\]()]", row["text"]) and len(row["text"].split()) >= MIN_WORDS
        if plain and CLIP_SECONDS[0] <= info.duration <= CLIP_SECONDS[1]:
            groups[row["speaker"]].append(name)
            kept[name] = row
    rows = []
    for i, name in enumerate(spread(groups, ACCENT_CLIPS, random.Random(SEED))):
        row = kept[name]
        x, rate_hz = soundfile.read(io.BytesIO(row["audio"]["bytes"]), dtype="float64")
        x = x if x.ndim == 1 else x.mean(axis=1)
        write_wav(folder / f"accent-{i:03d}.wav", resample_to(x, rate_hz, MODEL_RATE_HZ), MODEL_RATE_HZ)
        rows.append({"id": f"accent-{i:03d}", "text": row["text"], "voice_kind": "human", "source": f"edacc {name}",
                     "accent": row["accent"], "speaker": row["speaker"]})
    return rows


def build_alnum(folder) -> list[dict]:
    synthetic = alnum.synthetic_items()
    random.Random(SEED).shuffle(synthetic)
    items = [item for pair in zip(alnum.human_items(), synthetic) for item in pair]    # any first N clips are half human
    for item in items:
        alnum.build_audio(item, folder)
    return [{k: v for k, v in item.items() if k not in ("files", "seed")} for item in items]


BUILDERS = {"read": build_read, "accent": build_accent, "alnum": build_alnum}


def build(name: str) -> list[dict]:
    folder = SET_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    rows = BUILDERS[name](folder)
    (folder / "manifest.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    return rows


def manifest(name: str) -> list[dict]:
    path = SET_DIR / name / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"the {name} set is not built; run: ./vl -m p13_telephony sets --only {name}")
    return json.loads(path.read_text())


def owner_rows() -> list[dict]:
    """The owner's recordings, if there are any."""
    return [item for item in alnum.owner_items() if (alnum.OWNER_DIR / f"{item['id']}.wav").exists()]


def audio_of(row: dict) -> np.ndarray:
    """One clip at 16 kHz."""
    folder = alnum.OWNER_DIR if row["voice_kind"] == "owner" else SET_DIR / row["id"].split("-")[0]
    return load_audio(folder / f"{row['id']}.wav")[0]
