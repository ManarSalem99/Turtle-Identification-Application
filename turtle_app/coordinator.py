from __future__ import annotations

from pathlib import Path

from turtle_app.agents.embedder_agent import EmbedderAgent
from turtle_app.agents.image_loader_agent import ImageLoaderAgent
from turtle_app.agents.match_agent import MatchAgent
from turtle_app.agents.preprocess_agent import PreprocessAgent
from turtle_app.gallery_store import FileGalleryStore
from turtle_app.types import RecognitionReport


class TurtleRecognitionCoordinator:
    """
    Orchestrates the multi-agent pipeline (each step is a separate, replaceable unit).
    High-level policy lives here; agents stay small and focused.
    """

    def __init__(
        self,
        gallery: FileGalleryStore,
        loader: ImageLoaderAgent,
        preprocess: PreprocessAgent,
        embedder: EmbedderAgent,
        matcher: MatchAgent,
    ) -> None:
        self._gallery = gallery
        self._loader = loader
        self._preprocess = preprocess
        self._embedder = embedder
        self._matcher = matcher

    def recognize(self, image_path: Path, top_k: int = 5) -> RecognitionReport:
        """
        End-to-end prediction for one image: load, preprocess, embed, k-NN match.

        Args:
            image_path: Filesystem path to an RGB-compatible image.
            top_k: Number of alternative identities to attach for diagnostics.

        Returns:
            Immutable report suitable for any presentation layer (CLI, Gradio, Tk).
        """
        self._gallery.ensure_loaded()
        image = self._loader.load_rgb(image_path)
        batch = self._preprocess.to_batch(image)
        embedding = self._embedder.embed_batch(batch)
        match, alternatives = self._matcher.match(
            embedding,
            self._gallery.features,
            self._gallery.labels,
            top_k=top_k,
        )
        return RecognitionReport(
            top_identity=match.identity,
            top_score=match.score,
            alternatives=tuple(alternatives),
            is_turtle_like=match.is_turtle_like,
        )
