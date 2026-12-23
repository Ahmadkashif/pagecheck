"""Pagecheck: which speech recognizer should an answering service trust, and was the urgent call paged in time?

P13 of the voice AI study track. The package has two halves that meet in the demo:

* a bake-off of six speech recognizers on phone audio, clean and noisy, scored on
  words and on whole phone numbers, emails and codes;
* a check on every answering-service call: was it urgent, was it paged within N
  minutes, and was the page sent to the number that was on call at that moment.
"""
from __future__ import annotations

import os

# One thread per process keeps results repeatable and lets several processes share the cores.
# This has to happen before numpy or torch is imported.
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

from pathlib import Path  # noqa: E402

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
STORE_DIR = DATA_DIR / "p13_telephony"      # everything this build downloads or makes
OUTPUT_DIR = PACKAGE_DIR / "outputs"

PHONE_RATE_HZ = 8_000
MODEL_RATE_HZ = 16_000                      # every engine here expects 16 kHz input
SEED = 13
SNRS_DB = (None, 20, 10, 5, 0)              # None is the clean phone line
SETS = ("read", "accent", "alnum")


def condition_name(snr_db: float | None) -> str:
    return "clean" if snr_db is None else f"{int(snr_db)} dB"


def one_thread() -> None:
    """Cap every thread pool that may already exist in this process at one thread."""
    import torch
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)
    torch.set_num_threads(1)
