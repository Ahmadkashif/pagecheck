"""Downloads: every model and dataset this build needs, pinned to a revision.

What it is: a table of files, their web addresses and their SHA-256 sums.
Why it exists in a voice agent: a benchmark means nothing if "the same model"
quietly changed. A file whose sum differs from `checksums.json` is refused.

Nothing here needs an account. Gated models are left out on purpose.
"""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

from p13_telephony import DATA_DIR, PACKAGE_DIR, STORE_DIR

CHECKSUM_FILE = PACKAGE_DIR / "checksums.json"
BLOCK_BYTES = 1 << 20
CLIENT_NAME = "dataset-fetch/1.0"      # an honest script name, never a browser's
POLITE_WAIT_S = 10                      # Zenodo's robots.txt asks for 10 s between requests
HF = "https://huggingface.co"
GITHUB = "https://raw.githubusercontent.com"
AMI = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus"

AMI_MEETINGS = ("IS1009a", "ES2004a", "TS3003a", "EN2002b")
DEMAND_SCENES = {"office": "OOFFICE", "cafeteria": "PCAFETER", "traffic": "STRAFFIC", "car": "TCAR"}
ENGLISH_VOICES = ("af_heart", "af_bella", "af_nicole", "am_michael", "am_fenrir", "am_puck", "bf_emma", "bm_george")

# Two of the ten test files are left out: the largest ones. One file holds few speakers, so a slice of each is better.
EDACC_PARTS = ("00001-of-00010-856b016d9d438ff3", "00002-of-00010-2b021baedb4deb8a", "00004-of-00010-806407c9bc68112a", "00005-of-00010-9c97c4c4c8d01f82",
               "00006-of-00010-cc4648d0f66f65a4", "00007-of-00010-ea5ed4464ecff3c9", "00008-of-00010-d1aa19b51ad423da", "00009-of-00010-648ce5002d124496")
REVISIONS = {
    "kokoro": f"{HF}/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231",
    "small.en": f"{HF}/Systran/faster-whisper-small.en/resolve/d1d751a5f8271d482d14ca55d9e2deeebbae577f",
    "parakeet": f"{HF}/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/resolve/84b478d541cdbf0c296a7ab5f1e20a6f8f998114",
    "canary": f"{HF}/csukuangfj/sherpa-onnx-nemo-canary-180m-flash-en-es-de-fr-int8/resolve/9077164e0d3dd1d5353743e89ceaa1d3a770838c",
    "zipformer": f"{HF}/csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26/resolve/672fbf1b30579d6585301139bb363f42a0ad4a24",
    "wav2vec2": f"{HF}/facebook/wav2vec2-base-960h/resolve/22aad52d435eb6dbaf354bdad9b0da84ce7d6156",
    "segmentation": f"{HF}/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0/resolve/9403a6902bb58e3d5ae8c7e77c3422de279db2e0",
    "resnet34": f"{HF}/csukuangfj/speaker-embedding-models/resolve/7829dca2f727a909e19d85983779c16db91a8f98",
    "ecapa": f"{HF}/Wespeaker/wespeaker-ecapa-tdnn512-LM/resolve/a2f3dcb1c8702caccc7a55ceb57f5e8d1842112b",
    "edacc": f"{HF}/datasets/edinburghcstr/edacc/resolve/d9ae7bd344f0562b766ec93ee5ce8f2f9568ce66",
    "dfn3": f"{GITHUB}/Rikorose/DeepFilterNet/7b14b895fe7fc42cab72b4a4c1e49c982bd6404b/models",
    "rnnoise": f"{GITHUB}/GregorR/rnnoise-models/3eee541a283fd3b8f81b85b1748e3b9ccbefa04d",
    "ami_refs": f"{GITHUB}/BUTSpeechFIT/AMI-diarization-setup/2509d8933721023fab4def2618aabd5c28eb82e9/only_words/rttms/test",
}
ZIPFORMER_PART = "epoch-99-avg-1-chunk-16-left-128.int8.onnx"

GROUPS: dict[str, list[tuple[str, str]]] = {     # group -> [(path under STORE_DIR, address)]
    "voices": [(f"voices/{v}.bin", f"{REVISIONS['kokoro']}/voices/{v}.bin") for v in ENGLISH_VOICES],
    "small.en": [(f"models/small.en/{n}", f"{REVISIONS['small.en']}/{n}")
                 for n in ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt")],
    "parakeet": [(f"models/parakeet/{n}", f"{REVISIONS['parakeet']}/{n}")
                 for n in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt")],
    "canary": [(f"models/canary/{n}", f"{REVISIONS['canary']}/{n}")
               for n in ("encoder.int8.onnx", "decoder.int8.onnx", "tokens.txt")],
    "zipformer": [(f"models/zipformer/{n}", f"{REVISIONS['zipformer']}/{n}")
                  for n in (*(f"{part}-{ZIPFORMER_PART}" for part in ("encoder", "decoder", "joiner")), "tokens.txt")],
    "wav2vec2": [(f"models/wav2vec2/{n}", f"{REVISIONS['wav2vec2']}/{n}")
                 for n in ("config.json", "model.safetensors", "preprocessor_config.json",
                           "special_tokens_map.json", "tokenizer_config.json", "vocab.json")],
    "diarization": [("models/segmentation.onnx", f"{REVISIONS['segmentation']}/model.onnx"),
                    ("models/resnet34.onnx", f"{REVISIONS['resnet34']}/wespeaker_en_voxceleb_resnet34_LM.onnx")],
    "ecapa": [("models/ecapa512.onnx", f"{REVISIONS['ecapa']}/voxceleb_ECAPA512_LM.onnx")],
    "enhance": [("models/DeepFilterNet3_onnx.tar.gz", f"{REVISIONS['dfn3']}/DeepFilterNet3_onnx.tar.gz"),
                ("models/rnnoise_mp.rnnn", f"{REVISIONS['rnnoise']}/marathon-prescription-2018-08-29/mp.rnnn"),
                ("models/rnnoise_sh.rnnn", f"{REVISIONS['rnnoise']}/somnolent-hogwash-2018-09-01/sh.rnnn")],
    "noise": [(f"noise/{code}_16k.zip", f"https://zenodo.org/api/records/1227121/files/{code}_16k.zip/content")
              for code in DEMAND_SCENES.values()],
    "edacc": [(f"edacc/part-{n[:5]}.parquet", f"{REVISIONS['edacc']}/data/test-{n}.parquet#first-row-group") for n in EDACC_PARTS],
    "ami": [*((f"ami/{m}.wav", f"{AMI}/{m}/audio/{m}.Mix-Headset.wav") for m in AMI_MEETINGS),
            *((f"ami/{m}.rttm", f"{REVISIONS['ami_refs']}/{m}.rttm") for m in AMI_MEETINGS)],
}
BORROWED = {     # read-only files that other builds downloaded
    "Kokoro model (P5)": DATA_DIR / "kokoro_onnx/onnx/model.onnx",
    "Kokoro symbols (P5)": DATA_DIR / "kokoro_onnx/tokenizer.json",
    "Whisper base.en (P14)": DATA_DIR / "p14_models/whisper/base.en.pt",
    "LibriSpeech test-clean (P14)": DATA_DIR / "LibriSpeech/test-clean",
    "Speech Commands": DATA_DIR / "speech_commands_v0.02/testing_list.txt",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(BLOCK_BYTES):
            digest.update(block)
    return digest.hexdigest()


def known_sums() -> dict[str, str]:
    return json.loads(CHECKSUM_FILE.read_text()) if CHECKSUM_FILE.exists() else {}


class RemoteFile(io.RawIOBase):
    """Just enough of a file for pyarrow to read one slice of a large file over HTTP."""

    def __init__(self, address: str) -> None:
        self.address, self.at = address, 0
        with self._open("bytes=0-0") as answer:
            self.size = int(answer.headers["Content-Range"].split("/")[1])

    def _open(self, span: str):
        return urllib.request.urlopen(urllib.request.Request(self.address, headers={"User-Agent": CLIENT_NAME, "Range": span}))

    def seek(self, offset: int, whence: int = 0) -> int:
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def tell(self) -> int:
        return self.at

    def read(self, count: int = -1) -> bytes:
        end = self.size if count < 0 else min(self.size, self.at + count)
        if end <= self.at:
            return b""
        with self._open(f"bytes={self.at}-{end - 1}") as answer:
            data = answer.read()
        self.at += len(data)
        return data

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True


def save_first_row_group(address: str, path: Path) -> None:
    import pyarrow.parquet as parquet

    parquet.write_table(parquet.ParquetFile(RemoteFile(address)).read_row_group(0), path, compression="none")


def save_whole(address: str, path: Path) -> None:
    request = urllib.request.Request(address, headers={"User-Agent": CLIENT_NAME})
    with urllib.request.urlopen(request, timeout=60) as reply, path.open("wb") as out:
        while block := reply.read(BLOCK_BYTES):
            out.write(block)


def download(name: str, address: str) -> Path:
    path = STORE_DIR / name
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    if "zenodo.org" in address:
        time.sleep(POLITE_WAIT_S)
    if address.endswith("#first-row-group"):
        save_first_row_group(address.partition("#")[0], part)
    else:
        save_whole(address, part)
    expected = known_sums().get(name)
    if expected and sha256(part) != expected:
        part.unlink()
        raise RuntimeError(f"{name}: the checksum differs from checksums.json, so the file was refused")
    part.rename(path)
    return path


def unpack(path: Path) -> None:
    """Open archives into a folder named after them, refusing paths that leave it."""
    if path.name.endswith(".zip"):
        target = path.with_suffix("")
        if not target.exists():
            with zipfile.ZipFile(path) as archive:      # one microphone channel is enough
                members = [m for m in archive.namelist() if m.endswith("ch01.wav") and ".." not in m]
                archive.extractall(target, members)
    if path.name.endswith(".tar.gz"):
        target = path.with_name(path.name.removesuffix(".tar.gz"))
        if not target.exists():
            with tarfile.open(path) as archive:
                archive.extractall(target, filter="data")


def fetch(only: str | None = None) -> None:
    sums = known_sums()
    for group, files in GROUPS.items():
        if only and group != only:
            continue
        for name, address in files:
            path = download(name, address)
            unpack(path)
            sums.setdefault(name, sha256(path))
            print(f"  {group:12s} {path.stat().st_size / 1e6:8.1f} MB  {name}", flush=True)
    CHECKSUM_FILE.write_text(json.dumps(dict(sorted(sums.items())), indent=1) + "\n")


def list_files() -> None:
    total = 0
    for group, files in GROUPS.items():
        sizes = [(STORE_DIR / n).stat().st_size if (STORE_DIR / n).exists() else 0 for n, _ in files]
        total += sum(sizes)
        print(f"{group:12s} {sum(s > 0 for s in sizes)}/{len(files)} files  {sum(sizes) / 1e6:8.1f} MB")
    print(f"{'total':12s} {total / 1e6:19.1f} MB in {STORE_DIR.relative_to(DATA_DIR.parent)}")
    for label, path in BORROWED.items():
        print(f"borrowed     {'found  ' if path.exists() else 'MISSING'} {label}")
