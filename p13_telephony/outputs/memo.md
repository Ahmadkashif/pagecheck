# Memo: which speech engine should an answering service use?

All figures: 8 kHz phone audio at 10 dB of noise, percent with 95% intervals. Scripted and public clips, not your calls.

| What you need | Highest score | Its score | Not clearly worse |
|---|---|---|---|
| Callback number in a call | Parakeet TDT 0.6B v2 int8 | 100.0 [92.6, 100.0] | Whisper small.en int8, Canary 180M flash int8 |
| Digits read by many people | Parakeet TDT 0.6B v2 int8 | 80.0 [68.2, 88.2] | nobody |
| Emails, codes, postcodes (synthetic voices) | Canary 180M flash int8 | 76.7 [64.6, 85.6] | Whisper small.en int8, Parakeet TDT 0.6B v2 int8 |
| Words, accented speech (100 minus WER) | Parakeet TDT 0.6B v2 int8 | 62.6 [56.0, 69.3] | nobody |

"Not clearly worse": the difference from the top engine, taken clip by clip, has an interval that touches zero.
Whisper small.en heard a fixed half of the clips outside the calls, and is compared on that half.

## Speed on one CPU thread

| Engine | Times real time | Wait after the caller stops, median |
|---|---|---|
| Whisper base.en | 1.7 | 3.43 s |
| Whisper small.en int8 | 0.7 | 8.49 s |
| Canary 180M flash int8 | 2.2 | 2.22 s |
| Parakeet TDT 0.6B v2 int8 | 4.1 | 1.43 s |
| Streaming Zipformer int8 | 8.6 | 0.64 s |
| wav2vec2 base 960h | 3.1 | 1.86 s |

Only the streaming Zipformer writes while the caller talks: first words after 1.09 s.
All engines are free to run. The cost is the computer, and nothing leaves the building. No paid API was tested.

## How it fails

- **code or postcode.** Said "The zip code is two one zero nine two.". Whisper base.en wrote "The zip code is 2.1092.".
- **digits lost.** Said "two six six five five five zero one zero two". Whisper base.en wrote "66550102".
- **digits added.** Said "nine four one five five five zero one four nine". Whisper base.en wrote "941 5 5 5 5 0 1 4 9".
- **email.** Said "My email address is riley dot larsen six six at example dot net.". Whisper base.en wrote "My email address is riley.larson66 at example.net".

## What to do whichever you pick

1. Read every number back on the call. The operator's copy is a second chance.
2. Check the length. A phone number with nine digits is a miss you can catch by counting.
3. Test on 50 of your own calls before you sign anything.
