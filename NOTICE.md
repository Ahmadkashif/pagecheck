# Third-party material

The code and docs in this repo are MIT-licensed (see `LICENSE`).

**Committed here:** no audio, no model and no dataset. The files in `p13_telephony/outputs/` hold measured numbers, plots, and short pieces of transcript. `line.png` is a picture of one of our own synthetic calls with DEMAND noise. It carries CC BY-SA 3.0, as explained below.

**Used at build time, downloaded by `fetch` and never committed**

| Item | Made by | Licence |
|---|---|---|
| LibriSpeech test-clean | V. Panayotov and others, from LibriVox | CC BY 4.0 |
| Speech Commands v0.02 | Google | CC BY 4.0 |
| EdAcc, slices of eight test files | R. Sanabria and others, University of Edinburgh | CC BY-SA |
| AMI meetings (headset mix) | AMI Consortium | CC BY 4.0 |
| Reference speaker turns for AMI | BUT Speech@FIT, `AMI-diarization-setup` | Apache-2.0 |
| DEMAND noise, four scenes | J. Thiemann, N. Ito, E. Vincent | see below |
| Kokoro voices | hexgrad | Apache-2.0 |
| Whisper base.en and small.en | OpenAI; small.en converted by Systran | MIT |
| Parakeet TDT 0.6B v2, Canary 180M flash | NVIDIA; ONNX copies by the sherpa-onnx project | CC BY 4.0 |
| Streaming Zipformer | k2-fsa | Apache-2.0 |
| wav2vec2 base 960h | Meta AI | Apache-2.0 |
| Segmentation 3.0 | Hervé Bredin and the pyannote authors | MIT |
| ResNet34 and ECAPA-TDNN speaker models | WeSpeaker | CC BY 4.0, as VoxCeleb |
| DeepFilterNet3 | H. Schröter and others | MIT or Apache-2.0 |
| RNNoise models `mp` and `sh` | G. Richards, `rnnoise-models` | see that repo |

**DEMAND.** Its Zenodo record names CC BY 4.0 in one field and CC BY-SA 3.0 Unported in its description. We follow the stricter one. Every clip or picture made with this noise is shared under CC BY-SA 3.0, with credit to the authors, J. Thiemann, N. Ito and E. Vincent: https://zenodo.org/records/1227121

**Segmentation 3.0.** The original page, `pyannote/segmentation-3.0`, asks visitors to accept terms first. The model itself is MIT, which allows copies. This build uses the ONNX copy that the sherpa-onnx project publishes. Credit goes to the pyannote authors.

**Names, numbers and calls.** Every person, account and call is invented. Every phone number is in the fictional range 555-0100 to 555-0199.

## Telemetry in onnxruntime

The shared environment has onnxruntime 1.31.1, which includes a client for Microsoft's telemetry collector and keeps a device ID and an event queue in `~/.cache/Microsoft/DeveloperTools/.onnxruntime/`. `./vl` sets `ORT_DISABLE_TELEMETRY=1`, so any run here that loads onnxruntime, directly or through another library, leaves it off. In a test with a fresh cache folder, that setting stopped it writing either file. Runs made before 24 December 2026 did not have it set.
