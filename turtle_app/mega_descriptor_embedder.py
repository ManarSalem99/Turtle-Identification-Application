from __future__ import annotations

from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F

from turtle_app.gpu_utils import configure_cuda_for_inference


class MegaDescriptorEmbedder:
    """Feature extractor (single responsibility: tensor -> L2-normalized embedding)."""

    MODEL_NAME = "hf-hub:BVRA/MegaDescriptor-T-224"

    def __init__(self, device: torch.device | None = None, weights_path: Path | None = None) -> None:
        configure_cuda_for_inference()
        self._device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = timm.create_model(self.MODEL_NAME, num_classes=0, pretrained=True)
        self._model.eval()
        self._model.to(self._device)
        if weights_path is not None and weights_path.is_file():
            try:
                state = torch.load(weights_path, map_location=self._device, weights_only=True)
            except TypeError:
                state = torch.load(weights_path, map_location=self._device)
            self._model.load_state_dict(state, strict=True)

    @property
    def device(self) -> torch.device:
        return self._device

    @torch.inference_mode()
    def embed_batch(self, batch_nchw: np.ndarray) -> np.ndarray:
        """batch_nchw: float32 array shaped (N, 3, H, W) in [0,1] after ImageNet norm in preprocess."""
        x = torch.from_numpy(batch_nchw).to(
            self._device,
            dtype=torch.float32,
            non_blocking=self._device.type == "cuda",
        )
        feats = self._model(x)
        feats = F.normalize(feats, dim=1)
        return feats.detach().cpu().numpy().astype(np.float32)
