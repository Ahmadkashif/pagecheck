"""Scores: word and character error rate, whole-entity accuracy, intervals.

What it is: `jiwer` counts the word errors; this file adds them up per set and
puts a 95% bootstrap interval on every rate.
Why it exists in a voice agent: two engines two points apart on 100 clips may
simply be tied. The interval says so.
"""
from __future__ import annotations

import numpy as np

from p13_telephony import SEED
from p13_telephony.normalize import normalize

RESAMPLES = 2000
INTERVAL = (2.5, 97.5)


def word_errors(reference: str, heard: str) -> dict[str, int]:
    """Counts for one clip, on text that is already normalized."""
    import jiwer

    if not heard:
        words = len(reference.split())
        return {"words": words, "word_errors": words, "deleted": words, "inserted": 0, "replaced": 0,
                "letters": len(reference), "letter_errors": len(reference)}
    w, c = jiwer.process_words(reference, heard), jiwer.process_characters(reference, heard)
    return {"words": w.hits + w.substitutions + w.deletions,
            "word_errors": w.substitutions + w.deletions + w.insertions,
            "deleted": w.deletions, "inserted": w.insertions, "replaced": w.substitutions,
            "letters": c.hits + c.substitutions + c.deletions,
            "letter_errors": c.substitutions + c.deletions + c.insertions}


def score_clip(reference: str, heard: str, form=normalize) -> dict[str, int]:
    return word_errors(form(reference), form(heard))


def draws(count: int, seed: int = SEED) -> np.ndarray:
    """Which clips each bootstrap resample holds. Fixed, so every engine meets the same draws."""
    return np.random.default_rng(seed).integers(count, size=(RESAMPLES, count))


# [S14] the bootstrap: score 2,000 re-drawn sets of the same size, keep the middle 95%
def rate_with_interval(errors, totals) -> dict[str, float]:
    """Sum of errors over sum of totals, with a percentile interval over clips."""
    errors, totals = np.asarray(errors, float), np.asarray(totals, float)
    picks = draws(len(errors))
    rates = errors[picks].sum(axis=1) / totals[picks].sum(axis=1)
    low, high = np.percentile(rates, INTERVAL)
    return {"rate": float(errors.sum() / totals.sum()), "low": float(low), "high": float(high), "clips": len(errors)}


def share_with_interval(hits) -> dict[str, float]:
    return rate_with_interval(hits, np.ones(len(hits)))


def paired_change(errors_a, errors_b, totals) -> dict[str, float]:
    """Rate B minus rate A on the same clips, with a paired interval."""
    a, b, t = (np.asarray(v, float) for v in (errors_a, errors_b, totals))
    picks = draws(len(t))
    change = (b[picks].sum(axis=1) - a[picks].sum(axis=1)) / t[picks].sum(axis=1)
    low, high = np.percentile(change, INTERVAL)
    return {"change": float((b.sum() - a.sum()) / t.sum()), "low": float(low), "high": float(high)}


def verdict_word(change: dict[str, float]) -> str:
    """Lower WER is better, so a change that is surely negative helped."""
    if change["high"] < 0:
        return "helped"
    return "hurt" if change["low"] > 0 else "no clear change"
