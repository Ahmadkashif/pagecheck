# Customer brief: P13 Telephony Bake-off (Pagecheck)

From `learning/research_notes/project-customer-briefs.md`, written 22 Dec 2026 around the user's pick. Page: https://claude.ai/artifact/QxpTtjo35z6ZncwyL9KsLu

**Scope:** Fits the spec

**Customer:** Owners and supervisors of telephone answering services

**Their pain:** "QA forms score the greeting; the thing that gets us sued is whether the urgent call was escalated in time."

**Evidence:** Line backed by a URL. Vault entry `niches/answering-services/call-quality-scoring/fix.md` in `~/Desktop/code/problem-discovery-index/problem-index/`.

## What changes in the build

- Add 40-60 scripted answering-service calls (two TTS voices plus yours, μ-law 8 kHz, with noise), each labelled urgent or routine.
- Add a mock paging log of who was paged, when and at which number.
- Pipeline: ASR and diarization, then an urgent detector, then a join to the paging log, then a pass or fail on "paged within N minutes, at the current on-call number" for every call.
- The ASR bake-off keeps its alphanumeric focus, which matters here: a wrong number is exactly the failure in the court case.

## The demo you show

A QA table with one row per call: urgent or not, when it was paged, minutes to page, whether the number was current, and the verdict.

## The number that answers the pain

Callback-number exact match for each ASR engine, and how often the escalation verdict agrees with your labels.

## Interview line

> QA forms score a sample of calls on the greeting; I score escalation on every call, because that is what lands a service in court.

## Before saying it in public

- The evidence is one 2017 New York case, not a trend.
- Don't name the service from that case in anything you publish.
