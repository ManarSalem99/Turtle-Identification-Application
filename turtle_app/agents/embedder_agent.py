from __future__ import annotations

from turtle_app.mega_descriptor_embedder import MegaDescriptorEmbedder
from turtle_app.protocols import EmbedderProtocol


class EmbedderAgent:
    """Agent 3: delegates embedding to the backbone (DIP: depends on protocol-style surface)."""

    def __init__(self, backbone: EmbedderProtocol) -> None:
        self._backbone = backbone

    def embed_batch(self, batch: np.ndarray) -> np.ndarray:
        return self._backbone.embed_batch(batch)


def default_embedder_agent(weights_path=None) -> EmbedderAgent:
    backbone = MegaDescriptorEmbedder(weights_path=weights_path)
    return EmbedderAgent(backbone)
