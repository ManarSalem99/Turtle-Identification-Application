from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MatchResult:
    identity: str
    score: float
    is_turtle_like: bool


@dataclass(frozen=True)
class RecognitionReport:
    """What the coordinator returns to the UI layer."""

    top_identity: str
    top_score: float
    alternatives: tuple[tuple[str, float], ...]
    is_turtle_like: bool
