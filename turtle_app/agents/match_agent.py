from __future__ import annotations

import numpy as np

from turtle_app.types import MatchResult


class MatchAgent:
    """Agent 4: nearest-neighbour in cosine space (pure numpy, independent of PyTorch)."""

    def __init__(self, min_score: float = 0.15) -> None:
        self._min_score = min_score

    def match(
        self,
        query_normalized: np.ndarray,
        gallery_features: np.ndarray,
        gallery_labels: np.ndarray,
        top_k: int = 5,
    ) -> tuple[MatchResult, tuple[tuple[str, float], ...]]:
        """
        Score the query against every gallery row and pick the best cosine matches.

        Args:
            query_normalized: Shape (1, dim) or (dim,) L2-normalized embedding.
            gallery_features: Rows of L2-normalized database embeddings.
            gallery_labels: Parallel string labels (turtle ids).
            top_k: How many ranked alternatives to return.

        Returns:
            Tuple of the best :class:`MatchResult` and ranked ``(label, score)`` pairs.
        """
        q = np.asarray(query_normalized, dtype=np.float32).reshape(1, -1)
        sims = (gallery_features @ q.T).reshape(-1)
        order = np.argsort(-sims)
        top_idx = int(order[0])
        best_score = float(sims[top_idx])
        identity = str(gallery_labels[top_idx])
        result = MatchResult(
            identity=identity,
            score=best_score,
            is_turtle_like=best_score >= self._min_score,
        )
        k = max(1, min(top_k, len(order)))
        alternatives = tuple(
            (str(gallery_labels[int(i)]), float(sims[int(i)])) for i in order[:k]
        )
        return result, alternatives
