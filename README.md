# Pagecheck

Scores every answering-service call on the question that matters: was the urgent message passed on in time, to the right number?

P13 of a 20-build voice AI portfolio: **Telephony ASR Bake-off**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** owners and supervisors of telephone answering services.

**The problem, in their words** (paraphrased from research notes): "QA forms score the greeting; the thing that gets us sued is whether the urgent call was escalated in time."

**Status:** Built. It works on scripted calls. It has not heard a real one.

## Results

48 scripted calls over a phone line with 10 dB of background noise. 95% intervals in brackets, percent.

| Who listens | Callback number exact | Verdict agrees with the label | Bad calls found |
|---|---|---|---|
| Pass every call, as a greeting score does | - | 33 of 48 [55, 80] | 0 of 15 |
| Whisper base.en | 83 [70, 91] | 41 of 48 [73, 93] | 11 of 15 |
| Whisper small.en int8 | 96 [86, 99] | 42 of 48 [75, 94] | 11 of 15 |
| Canary 180M flash int8 | 94 [83, 98] | 41 of 48 [73, 93] | 11 of 15 |
| Parakeet TDT 0.6B v2 int8 | 100 [93, 100] | 42 of 48 [75, 94] | 11 of 15 |
| Streaming Zipformer int8 | 21 [12, 34] | 38 of 48 [66, 88] | 9 of 15 |
| wav2vec2 base 960h | 6 [2, 17] | 31 of 48 [50, 77] | 7 of 15 |
| The true transcript | 100 | 44 of 48 [80, 97] | 11 of 15 |

A recognition error reaches the verdict only through the urgent decision. The callback number that was passed on is a separate check, so read both columns.

Six engines on the same clips, 10 dB. The 60 human phone numbers are the headline. Synthetic voices have their own column and are never pooled with them.

| Engine | Word error rate, read | Word error rate, accented | Human phone numbers exact | Synthetic numbers, emails, codes exact |
|---|---|---|---|---|
| Whisper base.en | 18.7 [14.0, 24.0] | 84.3 [65.1, 114.5] | 55 [42, 67] | 55 [42, 67] |
| Whisper small.en int8 | 11.7 [6.8, 17.4] | 59.5 [51.7, 67.5] | 53 [36, 70] | 73 [56, 86] |
| Canary 180M flash int8 | 10.0 [7.1, 13.6] | 54.9 [44.8, 65.7] | 22 [13, 34] | 77 [65, 86] |
| Parakeet TDT 0.6B v2 int8 | 4.1 [2.5, 5.9] | 37.4 [30.7, 44.0] | 80 [68, 88] | 70 [57, 80] |
| Streaming Zipformer int8 | 18.3 [13.8, 23.6] | 88.4 [84.7, 91.8] | 0 [0, 6] | 13 [7, 24] |
| wav2vec2 base 960h | 38.6 [31.8, 46.2] | 90.5 [87.5, 93.4] | 0 [0, 6] | 7 [3, 16] |

Speed is a separate matter. These figures come from one thread on 8 logical cores that share physical cores with other work, so they are a rough guide.

| Engine | Times real time | Median wait after the caller stops |
|---|---|---|
| Streaming Zipformer int8 | 8.6 | 0.64 s |
| Parakeet TDT 0.6B v2 int8 | 4.1 | 1.43 s |
| wav2vec2 base 960h | 3.1 | 1.86 s |
| Canary 180M flash int8 | 2.2 | 2.22 s |
| Whisper base.en | 1.7 | 3.43 s |
| Whisper small.en int8 | 0.7 | 8.49 s |

| Other marks | Measured | The spec's reference |
|---|---|---|
| Diarization error, 3 AMI meetings, no collar | 22.5% | 17.0% is community-1, another model, on 16 meetings |
| Same speaker or not, equal error rate, wide audio | 1.20% | 0.80% is SpeechBrain's model on VoxCeleb1-O |
| The same over the phone line | 3.88% | none |

Cleaning the audio first (RNNoise, DeepFilterNet3) never clearly lowered word errors at any noise level, with either of two engines. Often it raised them. With Parakeet at 10 dB it added 8.2 and 23.3 points.

**Who spoke when.** A ready-made diarizer merged both voices on a development call and ran slower than real time on short calls here: 91 seconds for a 33 second call, on a shared CPU. On a long meeting it was faster than real time. So the three steps are our own, with the same first model. Error on the 48 test calls: 20.6 [19.3, 22.1]% with no added noise, 20.9 [18.7, 23.3]% at 10 dB, 26.5 [22.8, 30.2]% at 0 dB. The settings were frozen on 16 development calls, where the mean error was 22.4%. That figure is development only. The AMI meetings were scored on wide audio only.

**How the calls are heard.** All engines get the same turns. The operator is transcribed only when the caller's number was not heard in full, because the operator reads it back.

## What this does not show

- The calls are invented and spoken by synthetic voices that never talk over each other. Real calls are harder.
- One author wrote the urgent rules and the calls. The rules were frozen before any test call was scored.
- The evidence for the problem is one 2017 New York case. It is not a trend.
- No answering service took part. No paid speech API was tested.

Whisper small.en was the slowest engine, so in the bake-off it heard a fixed half: 110 of the 220 clips. The half was drawn by seed before any result was seen. It heard all 48 calls.

## Run it

From this folder:

```
./vl -m p13_telephony fetch                   # 2.8 GB of models and test audio
./vl -m p13_telephony sets                    # build the test clips and the calls
./vl -m p13_telephony reproduce               # the grid and the call scores; stops and resumes
./vl -m p13_telephony demo                    # one call live, then the whole table
./vl -m p13_telephony score-call my-call.wav  # a recording of your own
./vl -m pytest p13_telephony -q
```

`reproduce --check` transcribes a fixed sample again and compares the text. `--budget-s N` stops a long command after N seconds, and the next run goes on from there. `./vl -m p13_telephony --help` lists all commands.

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use Python 3.12 with torch (CPU), transformers, openai-whisper, jiwer, scipy, soundfile, matplotlib, kokoro, ffmpeg and the packages in `requirements-extra.txt`. Put P1's package `p01_phoneline` (toneline repo) on the path.

## Where things are

| Files in `p13_telephony/` | What they hold |
|---|---|
| `calls/` | the scripts, the paging log, the roster, the urgent rules, the verdict |
| `telephony.py`, `sets.py`, `alnum.py` | the phone line and the three test sets |
| `engines/`, `bench.py` | six engines behind one interface, and the resumable grid |
| `normalize.py`, `entities.py`, `metrics.py`, `report.py` | scoring with intervals |
| `enhance.py` | RNNoise and DeepFilterNet3 in front of an engine |
| `diarize.py`, `der.py`, `verify.py` | who spoke, the error rate, same speaker or not |
| `outputs/` | the printed output of every run, and `results.json` |

## Read more

- `REPORT.md`: every result, what it means, and the failures.
- `p13_telephony/outputs/memo.md`: the one-page buying memo.
- `PLAN.md`: the plan, and what changed.
- `docs/BRIEF.md` and `docs/SPEC.md`: the customer brief and the project spec.
- Deck: `../../study-track/tours/p13.html` in the study-track workspace.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.

## Contributing

Commits and pull requests follow `~/Desktop/code/GITHUB-WORKFLOW.md`. Read it before any git or GitHub command.
