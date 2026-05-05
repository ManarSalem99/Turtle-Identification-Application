"""Human-readable formatting for similarity scores (presentation-only, no ML)."""

from __future__ import annotations


def cosine_similarity_to_confidence_percent(raw_cosine: float) -> float:
    """
    Convert cosine similarity from the range [-1, 1] into a 0–100% confidence display.

    Values are clamped so labels never show impossible percentages.

    Args:
        raw_cosine: Dot product of two L2-normalized MegaDescriptor vectors.

    Returns:
        Monotone mapping suitable for progress bars and summary text.
    """
    normalized_unit_interval = (raw_cosine + 1.0) / 2.0
    return max(0.0, min(100.0, normalized_unit_interval * 100.0))
