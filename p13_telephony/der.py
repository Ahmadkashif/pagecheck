"""Diarization error rate, counted by hand.

What it is: the share of speaking time that got the wrong label. Three parts:
missed speech, speech that was not there, and speech given to the wrong
person. Checked against pyannote.metrics in the tests.
Why it exists in a voice agent: "who said it" decides whose phone number it
is. Two papers can report different rates for the same output, because one
ignores 250 ms around each turn (the collar) or skips overlapped speech.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

FRAME_S = 0.01


@dataclass(frozen=True)
class Turn:
    speaker: str
    start_s: float
    end_s: float


def read_rttm(path: Path) -> list[Turn]:
    """The standard text format: SPEAKER file channel start duration ... name."""
    turns = []
    for line in Path(path).read_text().splitlines():
        part = line.split()
        if part and part[0] == "SPEAKER":
            turns.append(Turn(part[7], float(part[3]), float(part[3]) + float(part[4])))
    return turns


def activity(turns: list[Turn], frames: int) -> tuple[list[str], np.ndarray]:
    """Speakers x frames, True while that person talks."""
    names = sorted({t.speaker for t in turns})
    grid = np.zeros((len(names), frames), dtype=bool)
    for t in turns:
        grid[names.index(t.speaker), round(t.start_s / FRAME_S):round(t.end_s / FRAME_S)] = True
    return names, grid


def scored_frames(truth: list[Turn], grid: np.ndarray, collar_s: float, skip_overlap: bool) -> np.ndarray:
    keep = np.ones(grid.shape[1], dtype=bool)
    reach = round(collar_s / FRAME_S)
    if reach:
        for edge in (e for t in truth for e in (t.start_s, t.end_s)):
            centre = round(edge / FRAME_S)
            keep[max(0, centre - reach):centre + reach] = False
    if skip_overlap:
        keep &= grid.sum(axis=0) < 2
    return keep


# [S23] DER = (missed + false alarm + confusion) / time people really spoke
def diarization_error(truth: list[Turn], guess: list[Turn], collar_s: float = 0.0, skip_overlap: bool = False,
                      end_s: float | None = None) -> dict:
    """collar_s is the time ignored on EACH side of a true turn edge."""
    from scipy.optimize import linear_sum_assignment

    frames = round((end_s or max(t.end_s for t in [*truth, *guess])) / FRAME_S) + 1
    names, real = activity(truth, frames)
    labels, heard = activity(guess, frames)
    keep = scored_frames(truth, real, collar_s, skip_overlap)
    real, heard = real[:, keep], heard[:, keep]
    shared = real.astype(np.float64) @ heard.T.astype(np.float64)     # frames each pair has in common
    rows, columns = linear_sum_assignment(-shared)             # the best one-to-one naming
    in_truth, in_guess = real.sum(axis=0), heard.sum(axis=0)
    total = float(in_truth.sum())
    missed = float(np.maximum(in_truth - in_guess, 0).sum())
    false_alarm = float(np.maximum(in_guess - in_truth, 0).sum())
    confusion = float(np.minimum(in_truth, in_guess).sum()) - float(shared[rows, columns].sum())
    return {"der": (missed + false_alarm + confusion) / total, "missed": missed / total, "false_alarm": false_alarm / total,
            "confusion": confusion / total, "speech_s": total * FRAME_S, "speakers_true": len(names),
            "speakers_found": len(labels), "names": {labels[c]: names[r] for r, c in zip(rows, columns)}}
