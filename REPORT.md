# Report: P13 Pagecheck

Every number here is filled in by script from `p13_telephony/outputs/results.json` and `latency.json`. Brackets hold 95% intervals. "Exact" means every digit or letter is right.

## 1. The answer in short

- **Callback number.** Parakeet got the callback number fully right on 48 of 48 calls at 10 dB, 100 [93, 100]%. Whisper small.en got 46 and Canary 45. With 48 calls, those two are not clearly worse.
- **Verdict.** It agrees with the label on 42 of 48 calls. Passing every call agrees on 33. The check finds 11 of 15 badly handled calls, with 0 false alarms.
- **Where it fails.** Of the 6 wrong verdicts, 4 are wrong with the true words too. In the other 2, diarization gave the caller's words to the operator. None is a misheard word.
- **Harder numbers.** On human digits joined from recordings, Parakeet gets 80 [68, 88]% at 10 dB. It is clearly ahead of all five others.
- **Cleaning the audio** never clearly helped, and often hurt.
- **The phone line** triples the equal error rate of speaker verification, from 1.20% to 3.88%.

## 2. The calls

48 scripted calls, 28 urgent and 20 routine. Each is spoken by two synthetic voices and sent through a phone line: 8,000 samples a second, 300 to 3,400 Hz, real background noise, G.711 μ-law. A made-up paging log and roster say who was paged, when, and at which number.

Two checks are kept apart:

- **The verdict:** was the call urgent, and was the person on call paged within 15 minutes at the number that was current at that minute? Recognition reaches it only through "urgent or routine".
- **The number check:** is the callback number that was passed on the one that was said?

| Who listens | Noise | Callback exact, % | Verdict agrees, % | Bad calls found | False alarms | Urgent calls missed |
|---|---|---|---|---|---|---|
| Pass every call | any | - | 33 of 48, 68.8 [54.7, 80.1] | 0 of 15 | 0 | - |
| True transcript | none | 100.0 [92.6, 100.0] | 44 of 48, 91.7 [80.4, 96.7] | 11 of 15 | 0 | 4 |
| Whisper base.en | clean | 91.7 [80.4, 96.7] | 44 of 48, 91.7 [80.4, 96.7] | 11 of 15 | 0 | 4 |
| Whisper small.en int8 | clean | 97.9 [89.1, 99.6] | 44 of 48, 91.7 [80.4, 96.7] | 11 of 15 | 0 | 4 |
| Canary 180M flash int8 | clean | 97.9 [89.1, 99.6] | 44 of 48, 91.7 [80.4, 96.7] | 11 of 15 | 0 | 4 |
| Parakeet TDT 0.6B v2 int8 | clean | 100.0 [92.6, 100.0] | 44 of 48, 91.7 [80.4, 96.7] | 11 of 15 | 0 | 4 |
| Streaming Zipformer int8 | clean | 54.2 [40.3, 67.4] | 43 of 48, 89.6 [77.8, 95.5] | 11 of 15 | 0 | 5 |
| wav2vec2 base 960h | clean | 77.1 [63.5, 86.7] | 42 of 48, 87.5 [75.3, 94.1] | 11 of 15 | 0 | 6 |
| Whisper base.en | 10 dB | 83.3 [70.4, 91.3] | 41 of 48, 85.4 [72.8, 92.8] | 11 of 15 | 0 | 7 |
| Whisper small.en int8 | 10 dB | 95.8 [86.0, 98.8] | 42 of 48, 87.5 [75.3, 94.1] | 11 of 15 | 0 | 6 |
| Canary 180M flash int8 | 10 dB | 93.8 [83.2, 97.9] | 41 of 48, 85.4 [72.8, 92.8] | 11 of 15 | 0 | 7 |
| Parakeet TDT 0.6B v2 int8 | 10 dB | 100.0 [92.6, 100.0] | 42 of 48, 87.5 [75.3, 94.1] | 11 of 15 | 0 | 6 |
| Streaming Zipformer int8 | 10 dB | 20.8 [11.7, 34.3] | 38 of 48, 79.2 [65.7, 88.3] | 9 of 15 | 0 | 10 |
| wav2vec2 base 960h | 10 dB | 6.2 [2.1, 16.8] | 31 of 48, 64.6 [50.4, 76.6] | 7 of 15 | 0 | 17 |
| Whisper base.en | 0 dB | 37.5 [25.2, 51.6] | 29 of 48, 60.4 [46.3, 73.0] | 5 of 15 | 0 | 19 |
| Whisper small.en int8 | 0 dB | 62.5 [48.4, 74.8] | 32 of 48, 66.7 [52.5, 78.3] | 6 of 15 | 0 | 16 |
| Canary 180M flash int8 | 0 dB | 45.8 [32.6, 59.7] | 28 of 48, 58.3 [44.3, 71.2] | 5 of 15 | 0 | 20 |
| Parakeet TDT 0.6B v2 int8 | 0 dB | 70.8 [56.8, 81.8] | 30 of 48, 62.5 [48.4, 74.8] | 6 of 15 | 0 | 18 |
| Streaming Zipformer int8 | 0 dB | 0.0 [0.0, 7.4] | 26 of 48, 54.2 [40.3, 67.4] | 3 of 15 | 0 | 22 |
| wav2vec2 base 960h | 0 dB | 0.0 [0.0, 7.4] | 20 of 48, 41.7 [28.8, 55.7] | 0 of 15 | 0 | 28 |

- "Pass every call" is what a greeting score amounts to. It agrees on 33 of 48 and finds none of the 15 badly handled calls.
- "True transcript" feeds the script itself to the rules. It is the ceiling: what it misses is the fault of the rules, not of recognition.
- **Method.** All engines get the same turns, from one diarization per call and noise level. The caller is always transcribed. The operator is transcribed only when the caller's number was not heard in full, because the operator reads it back. Parakeet always writes the whole call for the demo. The score is the same either way, since the read-back is looked at only when the caller's number is missing.
- **Limit.** One author wrote the rules and the calls. The rules were frozen on 16 other calls before any test call was scored, but the author had written the test calls too.

### Where the check is wrong

At 10 dB with Parakeet, 6 calls are wrong. All are urgent calls heard as routine.

- **4 are the rules.** Calm callers use words that no rule holds: a mother who fell and is confused, no insulin since yesterday, a dog that ate grapes, no water in a nursing home. The same calls fail with the true words. All of them should have been FAIL, so they are the 4 bad calls the check does not find.
- **2 are voices mixed up.** In calls test-26 and test-38 the engine wrote the danger down correctly ("can't catch my breath", "a woman trapped in the elevator"). Diarization gave those words to the operator, and the rules read only the caller.

No fix was made after seeing this, because the test calls would stop being a test.

### Who said it, on the calls

Diarization error on the 48 test calls: 20.6 [19.3, 22.1]% with no added noise, 20.9 [18.7, 23.3]% at 10 dB, 26.5 [22.8, 30.2]% at 0 dB. No collar, all speech counted. The settings were frozen on the 16 development calls, where the mean error was 22.4%. That figure is development only.

## 3. The bake-off

Six engines, the same clips, six conditions. Read speech: 50 LibriSpeech clips. Accented: 50 EdAcc clips. Numbers and codes: 120 clips. Whisper small.en was the slowest engine, so in the bake-off it heard a fixed half: 110 of the 220 clips. The half was drawn by seed before any result was seen. It heard all 48 calls.

Accented clips by accent: Vietnamese 8, Nigerian 6, Kenyan 6, Spanish 6, Jamaican 6, Romanian 3, Indian 3, Chinese 3, Southern British 3, Italian 3, Israeli 3. No accent has 10 clips, so there is no claim about any single accent.

### Word error rate, read speech, %

| Engine | wideband | clean | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|---|
| Whisper base.en | 3.9 [2.2, 6.0] | 6.9 [4.6, 9.7] | 7.5 [5.1, 10.3] | 18.7 [14.0, 24.0] | 39.6 [32.9, 46.8] | 86.2 [65.9, 119.8] |
| Whisper small.en int8 | 2.5 [0.7, 5.0] | 3.0 [1.0, 5.6] | 4.8 [2.4, 7.5] | 11.7 [6.8, 17.4] | 21.2 [14.9, 28.4] | 44.4 [35.6, 53.8] |
| Canary 180M flash int8 | 1.7 [0.9, 2.6] | 2.3 [1.2, 3.9] | 3.0 [1.8, 4.4] | 10.0 [7.1, 13.6] | 31.3 [23.5, 40.0] | 73.7 [55.7, 100.5] |
| Parakeet TDT 0.6B v2 int8 | 1.5 [0.8, 2.3] | 1.7 [0.9, 2.7] | 2.1 [1.1, 3.3] | 4.1 [2.5, 5.9] | 12.7 [8.8, 17.2] | 33.4 [27.1, 40.4] |
| Streaming Zipformer int8 | 3.0 [1.8, 4.4] | 4.7 [2.9, 6.8] | 6.8 [4.5, 9.6] | 18.3 [13.8, 23.6] | 36.0 [29.9, 43.5] | 68.4 [61.2, 75.1] |
| wav2vec2 base 960h | 3.5 [2.2, 5.1] | 4.7 [3.0, 6.6] | 10.0 [7.4, 13.4] | 38.6 [31.8, 46.2] | 74.8 [68.4, 81.3] | 96.8 [94.8, 98.5] |

### Word error rate, accented conversation, %

| Engine | wideband | clean | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|---|
| Whisper base.en | 26.5 [22.4, 30.9] | 39.2 [33.8, 44.9] | 50.6 [43.6, 56.8] | 84.3 [65.1, 114.5] | 137.0 [92.4, 196.7] | 130.8 [96.6, 178.5] |
| Whisper small.en int8 | 23.0 [15.9, 31.9] | 33.8 [26.0, 41.9] | 39.7 [31.4, 47.6] | 59.5 [51.7, 67.5] | 84.8 [61.0, 127.8] | 119.8 [78.7, 196.1] |
| Canary 180M flash int8 | 17.7 [14.5, 21.4] | 34.1 [25.6, 43.3] | 38.0 [29.3, 47.6] | 54.9 [44.8, 65.7] | 88.1 [71.6, 111.4] | 110.1 [91.2, 137.9] |
| Parakeet TDT 0.6B v2 int8 | 13.9 [10.8, 17.7] | 17.5 [13.6, 21.8] | 25.4 [21.6, 29.8] | 37.4 [30.7, 44.0] | 58.8 [51.5, 66.5] | 78.5 [73.4, 83.5] |
| Streaming Zipformer int8 | 52.3 [48.2, 56.5] | 66.6 [61.0, 72.6] | 75.8 [70.7, 81.1] | 88.4 [84.7, 91.8] | 94.3 [91.1, 97.1] | 97.7 [95.7, 99.3] |
| wav2vec2 base 960h | 57.8 [52.6, 63.4] | 75.2 [69.5, 80.8] | 83.1 [78.9, 87.7] | 90.5 [87.5, 93.4] | 96.0 [93.1, 98.3] | 98.2 [96.6, 99.4] |

### Word error rate, numbers, emails and codes, %

| Engine | wideband | clean | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|---|
| Whisper base.en | 19.5 [1.9, 44.7] | 19.8 [3.1, 44.9] | 19.8 [3.0, 44.9] | 47.5 [15.2, 86.8] | 92.6 [49.5, 142.8] | 203.0 [143.5, 265.8] |
| Whisper small.en int8 | 35.7 [1.2, 105.8] | 54.0 [3.5, 137.6] | 23.0 [5.0, 57.5] | 6.7 [4.8, 8.5] | 12.5 [9.7, 15.3] | 79.1 [32.6, 135.4] |
| Canary 180M flash int8 | 4.9 [3.7, 6.3] | 4.4 [3.4, 5.5] | 5.6 [4.4, 6.7] | 33.5 [8.6, 82.1] | 112.7 [47.0, 197.6] | 138.0 [82.5, 204.5] |
| Parakeet TDT 0.6B v2 int8 | 1.3 [0.7, 2.1] | 2.4 [1.3, 3.8] | 2.0 [1.0, 3.2] | 4.2 [2.4, 6.4] | 10.3 [7.4, 13.6] | 33.2 [27.2, 39.3] |
| Streaming Zipformer int8 | 17.8 [15.2, 20.5] | 27.5 [24.1, 31.0] | 35.3 [31.2, 39.5] | 58.1 [53.0, 63.2] | 71.5 [67.0, 76.0] | 87.8 [84.2, 90.9] |
| wav2vec2 base 960h | 14.9 [12.2, 17.7] | 26.3 [22.3, 30.7] | 45.1 [40.2, 50.3] | 75.2 [70.0, 80.0] | 93.0 [89.8, 96.0] | 99.4 [98.8, 99.9] |

"Clean" is the phone line with no added noise. "Wideband" is the 16 kHz original.

### Is the difference real?

Each engine minus the best one, at 10 dB, on the same clips, in points. "Unclear" means the interval touches zero.

| Engine | WER, read | WER, accent | WER, alnum | exact, human-spliced | exact, synthetic |
|---|---|---|---|---|---|
| Whisper base.en | +14.6 [+10.4, +19.2] | +46.9 [+29.9, +76.1] | +43.2 [+11.4, +80.5] | -25.0 [-40.0, -10.0] | -21.7 [-33.3, -10.0] |
| Whisper small.en int8 | +9.4 [+4.9, +14.7] | +21.9 [+13.5, +30.7] | +2.0 [-1.8, +4.9] unclear | -26.7 [-43.3, -10.0] | -3.3 [-16.7, +6.7] unclear |
| Canary 180M flash int8 | +5.9 [+3.4, +8.9] | +17.5 [+10.3, +25.4] | +29.2 [+3.9, +78.0] | -58.3 [-71.7, -43.3] | best |
| Parakeet TDT 0.6B v2 int8 | best | best | best | best | -6.7 [-16.7, +3.3] unclear |
| Streaming Zipformer int8 | +14.2 [+10.3, +18.4] | +51.0 [+45.4, +56.8] | +53.9 [+48.7, +59.4] | -80.0 [-90.0, -70.0] | -63.3 [-76.7, -50.0] |
| wav2vec2 base 960h | +34.5 [+28.4, +41.4] | +53.1 [+46.7, +59.6] | +71.0 [+65.6, +76.2] | -80.0 [-90.0, -70.0] | -70.0 [-81.7, -58.3] |

## 4. Whole numbers

**Headline: 60 human phone numbers**, each joined from ten real recordings of one speaker. Exact, %:

| Engine | wideband | clean | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|---|
| Whisper base.en | 82 [70, 89] | 68 [56, 79] | 72 [59, 81] | 55 [42, 67] | 30 [20, 43] | 10 [5, 20] |
| Whisper small.en int8 | 83 [66, 93] | 67 [49, 81] | 53 [36, 70] | 53 [36, 70] | 40 [25, 58] | 17 [7, 34] |
| Canary 180M flash int8 | 63 [51, 74] | 43 [32, 56] | 38 [27, 51] | 22 [13, 34] | 10 [5, 20] | 5 [2, 14] |
| Parakeet TDT 0.6B v2 int8 | 90 [80, 95] | 83 [72, 91] | 90 [80, 95] | 80 [68, 88] | 52 [39, 64] | 20 [12, 32] |
| Streaming Zipformer int8 | 32 [21, 44] | 8 [4, 18] | 5 [2, 14] | 0 [0, 6] | 0 [0, 6] | 0 [0, 6] |
| wav2vec2 base 960h | 43 [32, 56] | 18 [11, 30] | 0 [0, 6] | 0 [0, 6] | 0 [0, 6] | 0 [0, 6] |

**Synthetic voices, 60 items**, in their own table and never pooled with the human ones. Exact, %:

| Engine | wideband | clean | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|---|
| Whisper base.en | 80 [68, 88] | 68 [56, 79] | 70 [57, 80] | 55 [42, 67] | 27 [17, 39] | 12 [6, 22] |
| Whisper small.en int8 | 80 [63, 90] | 83 [66, 93] | 77 [59, 88] | 73 [56, 86] | 57 [39, 73] | 30 [17, 48] |
| Canary 180M flash int8 | 78 [66, 87] | 85 [74, 92] | 82 [70, 89] | 77 [65, 86] | 43 [32, 56] | 17 [9, 28] |
| Parakeet TDT 0.6B v2 int8 | 87 [76, 93] | 82 [70, 89] | 80 [68, 88] | 70 [57, 80] | 58 [46, 70] | 30 [20, 43] |
| Streaming Zipformer int8 | 38 [27, 51] | 35 [24, 48] | 32 [21, 44] | 13 [7, 24] | 3 [1, 11] | 0 [0, 6] |
| wav2vec2 base 960h | 35 [24, 48] | 37 [26, 49] | 18 [11, 30] | 7 [3, 16] | 3 [1, 11] | 0 [0, 6] |

Wrong is worse than missed. A nine-digit number can be caught by counting, a false digit cannot. Human phone numbers at 10 dB:

| Engine | Exact | Complete but wrong | Missed |
|---|---|---|---|
| Whisper base.en | 55% | 3% | 42% |
| Whisper small.en int8 | 53% | 10% | 37% |
| Canary 180M flash int8 | 22% | 2% | 77% |
| Parakeet TDT 0.6B v2 int8 | 80% | 7% | 13% |
| Streaming Zipformer int8 | 0% | 0% | 100% |
| wav2vec2 base 960h | 0% | 0% | 100% |

## 5. How it fails

Counts over all six engines, no added noise. The examples are in `outputs/findings.txt`.

1. **Lost digits.** The most common way to lose a phone number: digits lost 177, digits added 16, a digit changed 7, right digits, wrong layout 2. Repeats such as "five five five" shrink.
2. **How it is said.** Failed numbers: "double five" 11 of 39, "oh" 5 of 22, pairs such as "forty two" 2 of 28, plain digits 7 of 38, digits joined from single recordings 177 of 330.
3. **Emails.** 54 of 74 failed. Names have many spellings, and one letter fails the address.
4. **Letters that sound alike.** Z became C (3), N became M (1). Few, but each one breaks a code.
5. **Getting stuck.** An engine repeats itself and adds more words than were said. Clips stuck at 10 dB and at 0 dB: Whisper base.en 7 and 24 of 220, Whisper small.en 0 and 4 of 110, Canary 2 and 16 of 220. The other three never did. A few such clips carry much of the word error rate: Whisper base.en at 10 dB, all sets, is 49.4% with them and 29.2% without.

The scoring is strict. Two of the lost phone numbers had the right digits in an odd layout, such as "724. 555.0124", and they count as failed. The same goes for a zip code written "2.1092". Both rules were fixed before the results and left alone.

## 6. Does cleaning the audio help?

Two engines, 90 clips, five noise levels. Change in word error rate, in points, same clips.

| Engine, cleaner | Noise | WER plain, % | WER cleaned, % | Change | Verdict | Change without stuck clips |
|---|---|---|---|---|---|---|
| Whisper base.en, RNNoise | clean | 23.6 | 33.2 | +9.6 [-2.1, +30.4] | no clear change | -0.2 [-2.6, +2.1] |
| Whisper base.en, RNNoise | 20 dB | 27.4 | 39.1 | +11.7 [+1.1, +31.3] | hurt | +3.5 [+0.4, +6.9] |
| Whisper base.en, RNNoise | 10 dB | 47.1 | 75.3 | +28.3 [-6.2, +73.7] | no clear change | +3.4 [-0.5, +6.9] |
| Whisper base.en, RNNoise | 5 dB | 90.3 | 81.5 | -8.8 [-47.7, +28.8] | no clear change | +5.7 [+1.1, +10.8] |
| Whisper base.en, RNNoise | 0 dB | 154.4 | 162.4 | +8.0 [-44.5, +60.5] | no clear change | +9.5 [+4.3, +14.8] |
| Whisper base.en, DeepFilterNet3 | clean | 23.6 | 36.1 | +12.4 [-9.5, +34.3] | no clear change | +12.8 [+7.9, +18.1] |
| Whisper base.en, DeepFilterNet3 | 20 dB | 27.4 | 48.7 | +21.2 [-4.7, +49.6] | no clear change | +13.6 [+8.6, +18.8] |
| Whisper base.en, DeepFilterNet3 | 10 dB | 47.1 | 98.7 | +51.6 [+10.5, +104.7] | hurt | +19.4 [+13.0, +25.9] |
| Whisper base.en, DeepFilterNet3 | 5 dB | 90.3 | 166.0 | +75.7 [+16.6, +141.1] | hurt | +24.4 [+18.2, +31.1] |
| Whisper base.en, DeepFilterNet3 | 0 dB | 154.4 | 146.0 | -8.4 [-67.2, +46.6] | no clear change | +13.1 [+7.4, +19.2] |
| Whisper base.en, RNNoise, wrong file | clean | 23.6 | 28.1 | +4.4 [+0.9, +8.2] | hurt | +4.5 [+1.0, +8.5] |
| Whisper base.en, RNNoise, wrong file | 20 dB | 27.4 | 54.7 | +27.3 [+5.8, +61.5] | hurt | +7.1 [+4.6, +10.1] |
| Whisper base.en, RNNoise, wrong file | 10 dB | 47.1 | 146.7 | +99.6 [+50.3, +157.6] | hurt | +21.1 [+14.6, +28.0] |
| Whisper base.en, RNNoise, wrong file | 5 dB | 90.3 | 177.1 | +86.8 [+37.3, +140.7] | hurt | +31.6 [+23.4, +39.9] |
| Whisper base.en, RNNoise, wrong file | 0 dB | 154.4 | 197.2 | +42.8 [-20.1, +105.5] | no clear change | +27.0 [+18.7, +35.5] |
| Parakeet TDT 0.6B v2 int8, RNNoise | clean | 6.5 | 7.9 | +1.4 [-0.1, +3.0] | no clear change | +1.4 [-0.1, +3.0] |
| Parakeet TDT 0.6B v2 int8, RNNoise | 20 dB | 10.8 | 14.5 | +3.8 [+0.6, +7.4] | hurt | +3.8 [+0.6, +7.4] |
| Parakeet TDT 0.6B v2 int8, RNNoise | 10 dB | 15.9 | 24.1 | +8.2 [+5.3, +11.4] | hurt | +8.2 [+5.3, +11.4] |
| Parakeet TDT 0.6B v2 int8, RNNoise | 5 dB | 28.3 | 39.1 | +10.8 [+6.4, +15.3] | hurt | +10.8 [+6.4, +15.3] |
| Parakeet TDT 0.6B v2 int8, RNNoise | 0 dB | 47.3 | 62.8 | +15.6 [+10.6, +20.7] | hurt | +15.6 [+10.6, +20.7] |
| Parakeet TDT 0.6B v2 int8, DeepFilterNet3 | clean | 6.5 | 17.7 | +11.2 [+6.8, +16.5] | hurt | +11.2 [+6.8, +16.5] |
| Parakeet TDT 0.6B v2 int8, DeepFilterNet3 | 20 dB | 10.8 | 21.8 | +11.1 [+6.8, +15.9] | hurt | +11.1 [+6.8, +15.9] |
| Parakeet TDT 0.6B v2 int8, DeepFilterNet3 | 10 dB | 15.9 | 39.1 | +23.3 [+17.9, +29.4] | hurt | +23.3 [+17.9, +29.4] |
| Parakeet TDT 0.6B v2 int8, DeepFilterNet3 | 5 dB | 28.3 | 58.0 | +29.7 [+22.8, +36.9] | hurt | +29.7 [+22.8, +36.9] |
| Parakeet TDT 0.6B v2 int8, DeepFilterNet3 | 0 dB | 47.3 | 80.2 | +32.9 [+26.9, +39.3] | hurt | +32.9 [+26.9, +39.3] |
| Parakeet TDT 0.6B v2 int8, RNNoise, wrong file | clean | 6.5 | 10.8 | +4.3 [+1.7, +7.5] | hurt | +4.3 [+1.7, +7.5] |
| Parakeet TDT 0.6B v2 int8, RNNoise, wrong file | 20 dB | 10.8 | 15.3 | +4.6 [+1.7, +7.6] | hurt | +4.6 [+1.7, +7.6] |
| Parakeet TDT 0.6B v2 int8, RNNoise, wrong file | 10 dB | 15.9 | 30.0 | +14.2 [+10.2, +18.2] | hurt | +14.2 [+10.2, +18.2] |
| Parakeet TDT 0.6B v2 int8, RNNoise, wrong file | 5 dB | 28.3 | 44.2 | +15.9 [+10.9, +21.4] | hurt | +15.9 [+10.9, +21.4] |
| Parakeet TDT 0.6B v2 int8, RNNoise, wrong file | 0 dB | 47.3 | 69.7 | +22.4 [+16.7, +28.3] | hurt | +22.4 [+16.7, +28.3] |

**The model file was changed after its first results were seen.** The first run used the RNNoise file `sh`, trained on recording hiss. On noisy phone audio it turned the speech down to about 2% of its level. The file `mp`, trained on general noise, was then chosen on the 16 development calls, never on the scored clips. There it scored 8.5 dB of signal quality (SI-SDR) at 10 dB noise, against -2.6 dB for `sh`. The untouched audio scored 7.7 dB. The `sh` rows stay in the table. The DeepFilterNet3 port was checked on wide audio with white noise, where it raised signal quality from 5.0 to 13.8 dB.

For Parakeet, RNNoise hurt at 4 of 5 levels and DeepFilterNet3 at 5 of 5. At 10 dB they added 8.2 and 23.3 points of word errors. For Whisper base.en they hurt at 1 and 2 of 5, and the rest is unclear, because a few stuck clips swing its score. The tool also needs the right model file. An RNNoise file trained on recording hiss turned noisy calls almost silent, and added 14.2 points.

## 7. Speed

Measured on 8 logical cores that share physical cores with other work, one thread per engine. Accuracy does not depend on load, so it is reported apart.

| Engine | Times real time | Median wait after the caller stops | Slowest 5% |
|---|---|---|---|
| Streaming Zipformer int8 | 8.6 | 0.64 s | 1.27 s |
| Parakeet TDT 0.6B v2 int8 | 4.1 | 1.43 s | 2.47 s |
| wav2vec2 base 960h | 3.1 | 1.86 s | 3.47 s |
| Canary 180M flash int8 | 2.2 | 2.22 s | 5.12 s |
| Whisper base.en | 1.7 | 3.43 s | 4.85 s |
| Whisper small.en int8 | 0.7 | 8.49 s | 9.95 s |

Streaming Zipformer, fed 100 ms at a time: first words 1.09 s after speech starts, final text 0.66 s after it ends (medians over 30 clips).

## 8. Who spoke when, on real meetings

Our own three steps: pyannote's segmentation 3.0 marks voices in 10 second windows, WeSpeaker's ResNet34 describes each piece, and clustering joins them. The threshold (0.7) was chosen on one AMI meeting, IS1009a, which is left out of the score. Three other meetings are scored: ES2004a, TS3003a, EN2002b. Headset microphones mixed to one track, wide band only. Time did not allow the phone band; `--band phone` runs it.

| Meeting | DER | Missed | Not speech | Wrong person | Voices found |
|---|---|---|---|---|---|
| ES2004a | 20.8% | 12.3% | 4.1% | 4.3% | 8 of 4 |
| TS3003a | 17.7% | 11.6% | 3.0% | 3.1% | 6 of 4 |
| EN2002b | 25.9% | 11.2% | 3.7% | 10.9% | 14 of 4 |

| Rule, three meetings together | DER |
|---|---|
| no collar | 22.5% |
| collar 0.25 s | 15.8% |
| collar 0.25 s, no overlap | 9.1% |

The same output gives very different numbers under different rules, so a diarization error rate means little without its collar.

**A useful finding.** The ready-made pipeline in sherpa-onnx, with the same segmentation model, merged both voices on a development call (error 57%, no callback number) and ran slower than real time on short calls: 91 seconds for a 33 second call and 74 seconds for a 31 second call. On a long meeting it was faster than real time: 566 seconds for 839 seconds of audio, but with an error of 62.8%. Other work was running on the same CPU, so the times are a rough guide. That is why there is an own version. `diarize --engine sherpa` still runs it.

**Not reproduced.** pyannote publishes 17.0% for community-1 on AMI headset audio with no collar, on 16 meetings. That model sits behind a sign-up page and was not run. Ours is a simpler model on 3 meetings.

## 9. Same speaker or not

WeSpeaker ECAPA-TDNN 512 on 318003 LibriSpeech pairs from 80 speakers.

| Enrolled and tested | EER | Its threshold | Turned away at the wide threshold | Let in |
|---|---|---|---|---|
| both wide | 1.20% | 0.401 | 1.2% | 1.20% |
| both phone | 3.88% | 0.520 | 1.0% | 15.64% |
| enrolled wide, test phone | 3.71% | 0.279 | 24.0% | 0.27% |

The threshold set on wide audio (0.40) fails on the phone, in two different ways. If both sides are phone audio, all scores rise and 15.6% of strangers get in. If people enroll on wide audio and call by phone, scores fall and 24.0% of the right people are turned away.

The 0.80% in the spec belongs to SpeechBrain's ECAPA on VoxCeleb1-O: another model and another test. It is context, not a target.

## 10. Against the spec

| Asked for | Result |
|---|---|
| One command, pinned versions | Met. `reproduce` runs what is missing. `reproduce --check` gave the stored text on 72 of 72 clips. |
| 5 conditions, 3 sets, 95% intervals | Met for five engines. Whisper small.en heard a fixed half. |
| Whole numbers apart from WER, at least 3 failure types | Met, five types in section 5. |
| Helped or hurt at each noise level | Met, section 6. |
| DER within about 2 points of 17.0% | Not met: 22.5%. Another model, on 3 meetings. Most of the error is missed speech, 11.6%, and speech given to the wrong person, 7.3%. The test is marked as an expected failure. |
| EER near 0.80% | 1.20%, with another model on another test. |
| Cost of 8 kHz | 1.20% to 3.88%, section 9. |
| Half of the number set from real people | Met in part: 60 of 120 are real voices, but joined from single digits, not read as whole numbers. |
| MUSAN noise | Replaced by four DEMAND scenes. MUSAN is one 11 GB archive. |
| VoxCeleb1-O | Replaced by LibriSpeech pairs. |
| Kyutai STT, own P12 Whisper | Not run: Kyutai needs 2.4 GB and its own runtime. P12 is not built yet. |

## 11. What was left out, and why

- Whisper large-v3-turbo: too large to be useful on this CPU.
- pyannote community-1: gated, needs the owner's own account.
- Paid speech APIs: no key, and call audio should not leave the computer.
- The owner's own recordings: the `record` command is ready, nothing has been recorded.
- Whisper's second tries at a higher temperature are off, so that runs repeat exactly. They exist to catch the loops in section 5. A live system should switch them on.

## 12. Run it again

```
./vl -m p13_telephony fetch
./vl -m p13_telephony sets
./vl -m p13_telephony reproduce
./vl -m p13_telephony reproduce --check
```

The full grid took ten sessions of about 23 minutes with 6 processes on a shared CPU, plus background time. It stops and resumes. The printed output of every run is in `p13_telephony/outputs/`.
