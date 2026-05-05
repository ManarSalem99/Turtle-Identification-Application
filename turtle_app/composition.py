from __future__ import annotations

from turtle_app.agents.embedder_agent import default_embedder_agent
from turtle_app.agents.image_loader_agent import ImageLoaderAgent
from turtle_app.agents.match_agent import MatchAgent
from turtle_app.agents.preprocess_agent import PreprocessAgent
from turtle_app.config import AppPaths
from turtle_app.coordinator import TurtleRecognitionCoordinator
from turtle_app.gallery_store import FileGalleryStore


def default_coordinator(paths: AppPaths | None = None) -> TurtleRecognitionCoordinator:
    """
    Composition root: wires gallery storage, preprocessing agents, and CUDA embedder.

    Weights are resolved by :func:`turtle_app.config.resolve_backbone_weights`
    (prefers ``sea_turtle_final_weights.pth``).
    """
    paths = paths or AppPaths.default()
    gallery = FileGalleryStore(paths.gallery_cache)
    weights = paths.backbone_weights if paths.backbone_weights and paths.backbone_weights.is_file() else None
    return TurtleRecognitionCoordinator(
        gallery=gallery,
        loader=ImageLoaderAgent(),
        preprocess=PreprocessAgent(),
        embedder=default_embedder_agent(weights_path=weights),
        matcher=MatchAgent(),
    )
