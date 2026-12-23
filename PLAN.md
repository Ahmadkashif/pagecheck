# PLAN: P13 Telephony Bake-off (Pagecheck)

Status: waiting for approval. No build code exists yet and nothing has been installed. "Checked" means looked up or dry-run on 23 Dec 2026. All other sizes and times are estimates.

## a. Scope

**From the customer brief (wins over the spec)**

- 48 scripted answering-service calls, each labelled urgent or routine. Phone audio: 8 kHz μ-law with noise.
- A mock paging log (who, when, which number) and an on-call roster with start and end times.
- Pipeline: speech recognition and diarization, urgent detector, join to the paging log, verdict per call: **paged within N minutes, at the number that was current**.
- Headline: callback-number exact match for each engine, and how often the verdict agrees with the labels.

**From the spec**

- `make_telephony`, an alphanumeric test set, a bake-off with one plugin per engine, an enhancement ablation, call analytics, speaker verification, and a one-page procurement memo.
- Every engine at 5 conditions on 3 sets, with 95% bootstrap intervals on WER.

**Definitions**

| Term | Meaning here |
|---|---|
| Clean | The phone line (300 to 3400 Hz, 8 kHz, μ-law) with no added noise |
| 20, 10, 5, 0 dB | The same line with DEMAND noise mixed in before the codec, as at a caller's end |
| Wideband | The 16 kHz original. An extra reference row, to show the cost of the phone line itself |
| Minutes to page | Page time minus call start. `--within-min` sets N, default 15 |

**What the ASR can and cannot break.** The page time and the paged number come from the log, not from audio. A recognition error can change the verdict only through the urgent decision. A second column therefore checks the callback number that was passed on against the number heard on the call. That is where a misheard digit does its damage. The two are reported separately.

**Out of scope, and why**

| Item | Reason |
|---|---|
| P12 fine-tuned Whisper | Not built |
| P11 scoring code | Not built. `jiwer` is used, and the deck says P11 builds it from scratch |
| Kyutai STT 1B | 2.4 GB of weights and its own runtime |
| Commercial APIs | Need keys |
| NeMo toolkit | 19 packages. The same Parakeet and Canary models run as ONNX files |
| MUSAN | One 11.1 GB archive (checked), over the 5 GB limit. DEMAND replaces it |
| VoxCeleb1-O | Audio needs credentials from the authors. Copies exist on Hugging Face, but using one would sidestep that |

## b. Files and modules

| File in `p13_telephony/` | Role |
|---|---|
| `__main__.py`, `console.py` | CLI, thread cap, tables |
| `telephony.py` | Phone line and noise, built on P1's `resample_to`, `bandpass_taps`, `filter_same` and G.711; optional packet loss |
| `voices.py` | English text to phonemes to Kokoro; read-only use of P5's model file |
| `alnum.py` | Prompts, ground truth, metadata, spliced human digits, `record` slot |
| `sets.py` | The three evaluation sets, fixed by seed |
| `normalize.py` | One written form for numbers, "oh", "at", "dot"; every rule listed |
| `entities.py` | Find and compare phone numbers, emails, postcodes, codes |
| `metrics.py` | WER, CER, exact match, missed entity rate, bootstrap |
| `engines/` | `base.py` (interface) and one file per engine |
| `bench.py` | Resumable runner, results as parquet |
| `enhance.py`, `ablation.py` | RNNoise, DeepFilterNet3, WER change per SNR |
| `diarize.py`, `der.py` | Segmentation, embeddings, clustering; DER with miss, false alarm, confusion |
| `verify.py` | ECAPA scores, EER, threshold |
| `calls/` | `scripts.py`, `paging.py`, `urgent.py`, `verdict.py`, `analytics.py` |
| `findings.py`, `memo.py`, `plots.py`, `faults.py`, `demo.py` | Failure categories, memo, plots, faults, demo |
| `tests/`, `outputs/` | Tests; stdout, tables, plots |

The ablation is a CLI command and a deck slide, not a notebook.

## c. CLI

| Command | Main flags |
|---|---|
| `demo` | `--no-play`, `--call`, `--engine` |
| `fetch` | `--only`, `--list` |
| `telephony` | `--in`, `--snr`, `--noise`, `--loss`, `--no-bandpass`, `--plot` |
| `alnum`, `record` | `--build`, `--list`; `--prompt`, `--seconds` |
| `bench` | `--engine`, `--set`, `--snr`, `--limit`, `--jobs`, `--budget-s`, `--all` |
| `table` | `--by engine/set/snr`, `--metric` |
| `ablation` | `--front none/rnnoise/dfn3`, `--engine` |
| `latency` | `--engine`, `--chunk-ms` |
| `diarize`, `verify` | `--meeting`, `--collar-s`, `--skip-overlap`; `--band wide/phone`, `--threshold` |
| `calls` | `--engine`, `--snr`, `--within-min`, `--oracle-text` |
| `score-call` | `--in`, `--log`, writes the transcript JSON |
| `findings`, `memo`, `reproduce` | `--check` compares with the saved results |

**Faults** (`--inject`): `no-normalizer`, `wrong-rate` (8 kHz read as 16 kHz), `snr-by-peak` (noise level set from peaks, not power), `stale-roster` (last week's on-call numbers), `clock-skew` (paging log minutes ahead), `swapped-speakers`.

## d. Data and downloads

| Item | Size | Licence | State |
|---|---|---|---|
| LibriSpeech test-clean | - | CC BY 4.0 | in `./data`, from P14 |
| Speech Commands digits, official test speakers | - | CC BY 4.0 | in `./data`; 56 test speakers recorded all ten digits (checked) |
| Whisper base.en | - | MIT | in `data/p14_models`, read-only |
| Kokoro ONNX model | - | Apache-2.0 | in `data/kokoro_onnx`, read-only |
| Kokoro English voices, 8 | 4 MB | Apache-2.0 | download |
| DEMAND 16 kHz: office, cafeteria, traffic, car | 445 MB | CC BY 4.0 | download |
| EdAcc, one test shard | 257 MB | CC BY-SA, per its dataset card | download |
| AMI headset mix, 4 test meetings, and reference turns | 177 MB | CC BY 4.0; the reference repo is Apache-2.0 | download |
| Whisper small.en for faster-whisper | 484 MB | MIT | download |
| Parakeet TDT 0.6B v2, int8 ONNX | 661 MB | CC BY 4.0 | download |
| Canary 180M flash, int8 ONNX | 207 MB | CC BY 4.0 (original card; the ONNX copy names none) | download |
| Streaming Zipformer 2023-06-26, int8 | 73 MB | Apache-2.0 | download |
| wav2vec2 base 960h | 378 MB | Apache-2.0 | download |
| ECAPA (SpeechBrain) | 89 MB | Apache-2.0 | download |
| pyannote segmentation 3.0 as ONNX, and WeSpeaker ResNet34 | 34 MB | MIT; WeSpeaker to be confirmed before use | download |
| DeepFilterNet3 command-line program | 36 MB | MIT or Apache-2.0, to be confirmed | download |

**Total: about 2.8 GB**, in `data/p13_telephony/`, each file pinned by revision or checksum.

- **AMI meetings:** IS1009a, ES2004a, TS3003a and EN2002b, about 90 minutes, one per recording group.
- **No audio is committed** apart from up to 4 of our own synthetic calls. DEMAND noise in them is credited in `NOTICE.md`.

**The three sets**

| Set | Clips | Contents |
|---|---|---|
| Read speech | 100 | LibriSpeech test-clean, 40 speakers |
| Accented conversation | 100 | EdAcc |
| Alphanumeric | 200 | 100 human, 100 synthetic, flagged per clip |

**The human half has a limit.** The spec wants 50% recorded by people. No such recordings exist here. The 100 human clips are ten-digit numbers spliced from one Speech Commands speaker each. The voices are real and the joins are not. They cover digits only. Emails, postcodes, codes, "oh" and "double five" are synthetic. Results are never pooled across the two halves.

**Owner's voice.** `record` prompts for 20 lines and saves them untracked under `data/p13_telephony/owner/`. Until then the row says "not recorded". Nothing waits for it.

**Calls**

- 48 test calls and 16 separate development calls. The urgent rules are written on the 16 and then frozen.
- Two voices per call, an operator and a caller. Callers rotate over several voices.
- Outcomes include: paged in time, paged late, never paged, paged at an old number, first page wrong and second right, routine and not paged.
- Hard cases: "it's not an emergency", calm wording for a serious fault, alarming wording for a routine request.
- Every name and call is invented, and every number is 555-01xx. The 2017 case is described without naming the service. A test looks for numbers outside that range.

## e. Packages to install

All dry-run on 23 Dec. The recommended ones change nothing already installed.

| Package | Adds | Decision |
|---|---|---|
| `sherpa-onnx==2.0.4` | 2 packages | **Yes.** Runs Parakeet, Canary, Zipformer and the diarization models |
| `faster-whisper==1.2.1` | 3 | **Yes** |
| `pyarrow==27.0.0` | 1 | **Yes**, for parquet |
| `espeakng-loader==0.2.4` | 1 | **Yes**, English phonemes. GPL library, used as a tool and never committed |
| `speechbrain==1.1.2` | 5, with torchaudio 2.11.1 | **After a trial** in a throwaway environment, because torchaudio 2.11.1 may not load beside torch 2.15. If it fails, a small ECAPA module of our own loads the same weights |
| `pyannote.metrics==4.3.0` | 4 | **Yes**, only to check our DER |
| `pyannote.audio==4.2.0` | 43 | **No.** Its best pipeline is gated |
| `deepfilternet==0.5.6` | 6, and **downgrades numpy to 1.26.4** and packaging | **No.** The authors' standalone program is used instead |
| `nemo_toolkit`, `vosk`, `pyrnnoise` | 19, 3, 6 | **No**, not needed |

RNNoise runs through the installed ffmpeg (`arnndn` filter, checked) with a model file from `rnnoise-models`, whose authors state that the models are not under copyright.

## f. Tests

| Acceptance criterion | Test | Could be xfail? |
|---|---|---|
| One command reruns the harness, pinned versions | `test_reproduce.py`: a small slice matches the saved results; versions match the pins | No |
| Each engine at 5 conditions x 3 sets with 95% intervals | `test_results.py`: no empty cell | No |
| Entity exact match reported apart from WER | `test_results.py` | No |
| At least 3 failure categories with counts and examples | `test_findings.py` | No |
| Ablation says helped, hurt or no clear change at each SNR | `test_ablation.py`: the word follows the paired interval | No |
| [S] community-1 DER within 2 points of 17.0 | `test_diarize.py` | **Yes.** The gated model is not run. Our ungated DER is reported and the difference explained |
| [S] ECAPA EER near 0.80% on clean trials | `test_verify.py` | **Yes.** Trials are LibriSpeech, not VoxCeleb1-O, so the figures don't compare |
| [S] EER loss at 8 kHz quantified | `test_verify.py` | No |
| 4 kHz cutoff visible | `test_telephony.py`: energy above 3.4 kHz, with P1's STFT | No |

| Customer add-on | Test |
|---|---|
| 40 to 60 labelled calls, 8 kHz μ-law | `test_calls.py` |
| Verdict rules, including late, never, old number, second page right | `test_verdict.py`, worked by hand |
| Callback exact match per engine, verdict agreement | `test_results.py`, beside a "pass every call" baseline and a true-transcript run |
| Fictional numbers only | `test_privacy.py` |

Also: SNR measured after mixing is within 0.1 dB; normalizer and entity cases; bootstrap and EER against hand examples; DER against `pyannote.metrics`; development and test calls don't overlap; every fault changes the output. Tests that need models have a stub engine that always runs.

## g. The demo, minute by minute

`./vl -m p13_telephony demo`, about 4 minutes with audio. Engine results are precomputed, except one live call.

| Time | Step | See | Hear |
|---|---|---|---|
| 0:00 | 1. What QA forms miss | a greeting score beside a late page | |
| 0:20 | 2. One urgent call, live | who said what, with times | the call |
| 1:20 | 3. The decision | the words that made it urgent | |
| 1:40 | 4. The join | page time, number paged, roster on that date | |
| 2:10 | 5. **The QA table** | one row per call: urgent, paged at, minutes, number current, verdict | |
| 2:50 | 6. One wrong digit | the same number from each engine | the number |
| 3:20 | 7. The bake-off | callback exact match per engine, with intervals | |
| 3:45 | 8. Where it was wrong | verdicts that disagree with the labels | |

## h. Deck outline

About 28 slides at `study-track/tours/p13.html`. (W) marks a live widget.

| Chapter | Slides |
|---|---|
| Start | 1 title and two numbers; 2 watch it run; 3 where P13 sits |
| The verdict | 4 the call and the log; 5 page in time, right number (W: move N and the roster); 6 QA table; 7 urgent detector and its misses; 8 what a recognition error can break |
| The phone line | 9 what the line removes (W: spectrum); 10 μ-law; 11 SNR (W: mix noise); 12 upsampling restores nothing |
| Bake-off | 13 CTC, transducer, attention (W); 14 the engines; 15 WER by condition (W); 16 numbers against WER; 17 normalization traps (W); 18 three failure types; 19 real and synthetic voices; 20 speed and first partial |
| Clean it up? | 21 enhancement, helped or hurt (W) |
| Who said it | 22 diarization steps; 23 DER by hand (W: collar); 24 EER and threshold (W); 25 8 kHz cost |
| Own it | 26 memo and break it; 27 defend it; 28 quiz and your day |

## i. Compute

**Engines**

| Engine | Decoder type |
|---|---|
| Whisper base.en (openai-whisper) | Attention |
| Whisper small.en int8 (faster-whisper) | Attention |
| Canary 180M flash int8 | Attention, multi-task |
| Parakeet TDT 0.6B v2 int8 | Transducer |
| Streaming Zipformer int8 | Transducer, streaming |
| wav2vec2 base 960h | CTC |

**One probe:** base.en on 5 LibriSpeech clips, 1 thread, cores 94% busy: 30 s for 29 s of audio. Whisper pads every clip to 30 s, so cost follows the number of clips, about 6 s each.

| Work | Clips | Estimate |
|---|---|---|
| Main grid, per engine | 400 x 5 conditions | base.en 3.3 CPU hours, about 30 min on 7 processes |
| Ablation, per engine | 90 x 5 x 2 front ends | base.en 1.5 CPU hours, about 13 min |
| small.en | same | about the same as base.en, unmeasured |
| The other four | same | about 1 hour of wall time together, unmeasured |
| 48 calls, all engines | about 40 min of audio | 15 to 20 min |
| AMI diarization, 90 min of audio | 4 meetings | 10 to 15 min |
| ECAPA, about 800 clips, two bands | 1,600 | 5 min |
| Building the synthetic audio | about 1 hour of audio | 10 to 15 min |

- **Quiet windows: 8 asked for**, each 25 minutes or less. Seven for the grid, ablation and calls, one for latency and RTFx.
- `bench` is resumable: `--budget-s 170` stops cleanly, so one command stays under 3 minutes outside a window. The lock is checked before every shard.
- One thread per process. Parakeet runs at most 4 processes, because of memory.
- **M3 measures every engine on 10 clips first.** If the grid would pass 8 windows, clips per set drop equally for every engine, and the report says so.
- The full grid runs once. A fixed 5% sample is rerun and must match exactly.

## j. Risks and open questions

**Risks**

1. **Synthetic calls are easier than real ones.** The voices are clear, take turns, and never overlap. Agreement with the labels is a check of the pipeline, not a field result.
2. **I write both the scripts and the rules.** Separate development calls reduce this but don't remove it.
3. **48 calls give wide intervals.** One call is 2.1 points. Counts are shown beside percentages.
4. **Training overlap.** wav2vec2 and Zipformer were trained on LibriSpeech, and other engines may have seen it too. The read-speech set flatters them, and the deck says so.
5. **One EdAcc shard may hold few speakers.** The count is reported.
6. **ONNX int8 models are not the original engines.** Rows name the exact file.
7. **Our DER can't be set against 17.0** as like for like: other model, 4 meetings instead of 16.
8. **Evidence is one 2017 New York case**, not a trend. The deck says so.

**Questions for the orchestrator**

1. **pyannote community-1 (owner's decision).** It is gated. I recommend building with the ungated route: segmentation 3.0 as published in ONNX by the sherpa-onnx project, plus WeSpeaker embeddings. The original segmentation 3.0 page is gated too, but the model is MIT, which allows that copy. Is this fine? If the owner later adds a token, community-1 becomes one more row.
2. **Human recordings.** Is the spliced human half acceptable, clearly labelled? The owner can improve it with 20 recorded lines at any time.
3. **LibriSpeech trials** in place of VoxCeleb1-O, so that nobody has to request credentials. Fine?
4. **Packages:** the four marked "Yes", plus `pyannote.metrics`, plus `speechbrain` if its trial passes. Approved?
5. **DeepFilterNet3 as a downloaded program** from its authors' GitHub release, checksum pinned, run only on local files. Approved?
6. **2.8 GB of downloads and 8 quiet windows.** Approved? I left out Whisper large-v3-turbo (1.6 GB). It is the spec's first engine but probably too slow here for the full grid.

## k. Build order

| Milestone | Done when |
|---|---|
| M1 Downloads, packages, import test | each engine transcribes one file |
| M2 Phone line, noise, spectrogram | cutoff and SNR tests pass |
| M3 Three sets, normalizer, entities, engine speed check | set tests pass, grid size fixed |
| M4 Calls, paging log, roster, verdict rules | hand-worked verdict tests pass |
| M5 Main grid | no empty cell, intervals saved |
| M6 Enhancement ablation | a verdict at each SNR |
| M7 Urgent detector frozen on development calls, then the 48 calls scored | headline numbers saved |
| M8 Diarization and DER, ECAPA and EER | tables saved |
| M9 Latency and RTFx in one window | busy reading saved with it |
| M10 Failure categories, memo, faults, demo | demo runs end to end |
| M11 `REPORT.md`, README, `NOTICE.md`, deck | every number traced to `outputs/` |
| M12 Full tests, push, PR | finish report sent |

## l. What changed after approval

The plan above is as it was approved. These points came out differently.

| Point | Planned | Done | Why |
|---|---|---|---|
| Grid size | 400 clips per engine | 220 clips: 50 read, 50 accented, 120 numbers and codes | The machine was shared and slower than the probe |
| Whisper small.en | the same clips as the others | a half fixed by seed, 110 clips, chosen before any scoring | It is the slowest engine |
| EdAcc | one test shard | the first part of eight test files, 100 clips from 17 speakers | One shard held 2 speakers with one accent |
| Diarization | sherpa-onnx's ready-made pipeline | our own three steps with the same segmentation model; `--engine sherpa` still runs the ready-made one | On one development call it merged both voices, and it was slower than real time on short calls (91 s for 33 s of audio) |
| Calls | general diarization | every pause is a cut, then two groups | The segmentation model often gave both callers one name. Tested on the 16 development calls only |
| AMI | wide and phone band | wide band; `--band phone` runs the other | Time |
| Operator's words | always transcribed | only when the caller's number was not heard in full. Parakeet always writes the whole call | Time |
| Urgent rules | frozen on development calls | two phrases and one rule that came from test calls were removed before the freeze | The author had read the test calls |
| DeepFilterNet3 | the authors' program | their ONNX files, with framing and filtering written here | It runs in the same process as the rest |
| Sharing the machine | the lock is checked before every shard | `--yield-to FILE` drops to one process while the file exists | Work goes on between the reserved windows |
| Counting errors | intervals overlap or not | also a paired interval, clip by clip | Two engines heard the same clips |

- **RNNoise model file changed after its first results were seen.** The first ablation used `sh`, trained on recording hiss. It turned noisy calls almost silent (speech at 2% of its level at 10 dB). That is a bad choice of file, not a fair test of RNNoise. On the 16 development calls, never the scored clips, `mp` (trained on general noise) kept the speech best: 8.5 dB at 10 dB noise, against -2.6 dB for `sh`. `mp` is now the RNNoise row. The `sh` rows stay in the table, labelled.
