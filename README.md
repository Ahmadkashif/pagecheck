# Pagecheck

Scores escalation on every answering-service call, not just the greeting on a sample.

P13 of a 20-build voice AI portfolio: **Telephony Bake-off**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** Owners and supervisors of telephone answering services.

**The problem, in their words** (paraphrased from research notes): "QA forms score the greeting; the thing that gets us sued is whether the urgent call was escalated in time."

**Status:** Not started.

## Run it

From this folder, once it is built:

```
./vl -m p13_telephony demo
./vl -m pytest p13_telephony -q
```

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use any Python 3.12 environment with numpy, scipy, torch (CPU) and the packages in `requirements-extra.txt`.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p13.html`
- `CLAUDE.md`: the rules the building agent follows.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.
