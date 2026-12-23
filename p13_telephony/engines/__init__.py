"""The contestants. One file per runtime, one interface for all of them."""
from __future__ import annotations

from p13_telephony.engines.base import ENGINES, Engine, Heard, Word, load_engine

__all__ = ["ENGINES", "Engine", "Heard", "Word", "load_engine"]
