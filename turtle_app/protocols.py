from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from PIL import Image

from turtle_app.types import RecognitionReport


@runtime_checkable
class TurtleRecognitionBackendProtocol(Protocol):
    """Stable surface the GUI talks to — keeps presentation decoupled from PyTorch/timm (DIP)."""

    def predict(self, image_path: Path) -> RecognitionReport: ...


@runtime_checkable
class ImageLoaderProtocol(Protocol):
    def load_rgb(self, path: Path) -> Image.Image: ...


@runtime_checkable
class PreprocessorProtocol(Protocol):
    def to_batch(self, image: Image.Image) -> np.ndarray: ...


@runtime_checkable
class EmbedderProtocol(Protocol):
    def embed_batch(self, batch: np.ndarray) -> np.ndarray: ...


@runtime_checkable
class GalleryStoreProtocol(Protocol):
    features: np.ndarray
    labels: np.ndarray

    def ensure_loaded(self) -> None: ...
