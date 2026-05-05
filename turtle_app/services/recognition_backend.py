"""
Inference backend exposed to the GUI.

The view layer depends only on :class:`TurtleRecognitionBackendProtocol` (Dependency
Inversion Principle). This module implements that contract by adapting the existing
multi-agent coordinator.
"""

from __future__ import annotations

from pathlib import Path

from turtle_app.coordinator import TurtleRecognitionCoordinator
from turtle_app.protocols import TurtleRecognitionBackendProtocol
from turtle_app.types import RecognitionReport


class CoordinatorRecognitionBackend:
    """
    Adapter from :class:`TurtleRecognitionCoordinator` to the UI protocol (Adapter pattern).

    Responsibility: forward ``predict`` calls; no widget or file-dialog knowledge.
    """

    def __init__(self, coordinator: TurtleRecognitionCoordinator) -> None:
        self._coordinator = coordinator

    def predict(self, image_path: Path) -> RecognitionReport:
        """
        Run MegaDescriptor + gallery k-NN on a single image path.

        Args:
            image_path: Absolute or project-relative path readable on this machine.

        Returns:
            Structured result with top identity and cosine-based scores.
        """
        return self._coordinator.recognize(image_path, top_k=5)


def create_default_recognition_backend() -> TurtleRecognitionBackendProtocol:
    """
    Composition helper for the desktop app: wires gallery, agents, and CUDA embedder.

    Returns:
        Backend ready for ``predict`` calls (loads gallery on first use).
    """
    from turtle_app.composition import default_coordinator

    return CoordinatorRecognitionBackend(default_coordinator())
