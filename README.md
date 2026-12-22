# Pagecheck

Scores escalation on every answering-service call, not just the greeting on a sample.

P13 of the voice AI study track: **Telephony Bake-off**. Private repo.

**Customer:** Owners and supervisors of telephone answering services.

**Their pain:** "QA forms score the greeting; the thing that gets us sued is whether the urgent call was escalated in time."

**Status:** Not started.

## Run it

From this folder, once it is built:

```
./vl -m p13_telephony demo
./vl -m pytest p13_telephony -q
```

`./vl` runs the shared voicelab environment on 8 of the 16 cores at low priority.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p13.html`
- `CLAUDE.md`: the rules the building agent follows.
