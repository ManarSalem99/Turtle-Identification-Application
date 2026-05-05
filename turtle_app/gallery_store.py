from __future__ import annotations

from pathlib import Path

import numpy as np


class FileGalleryStore:
    """Loads a precomputed gallery from disk (.npz with `features`, `labels`)."""

    def __init__(self, cache_path: Path) -> None:
        self._path = cache_path
        self._features: np.ndarray | None = None
        self._labels: np.ndarray | None = None

    def ensure_loaded(self) -> None:
        if self._features is not None and self._labels is not None:
            return
        if not self._path.is_file():
            raise FileNotFoundError(
                f"Gallery cache missing: {self._path}. Run build_gallery.py first."
            )
        data = np.load(self._path, allow_pickle=True)
        self._features = np.asarray(data["features"], dtype=np.float32)
        self._labels = np.asarray(data["labels"])

    @property
    def features(self) -> np.ndarray:
        self.ensure_loaded()
        assert self._features is not None
        return self._features

    @property
    def labels(self) -> np.ndarray:
        self.ensure_loaded()
        assert self._labels is not None
        return self._labels
