"""Small helpers shared by style modules."""
from __future__ import annotations

from ..rounds import counts


def body_rounds_count(rounds: list[str]) -> int:
    return len(counts(rounds))
