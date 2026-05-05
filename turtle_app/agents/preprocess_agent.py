from __future__ import annotations

import numpy as np
import torchvision.transforms as T
from PIL import Image


class PreprocessAgent:
    """Agent 2: deterministic preprocessing aligned with standard ImageNet inference."""

    def __init__(self, size: int = 224) -> None:
        self._size = size
        self._transform = T.Compose(
            [
                T.Resize((size, size)),
                T.ToTensor(),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )

    def to_batch(self, image: Image.Image) -> np.ndarray:
        tensor = self._transform(image)
        return tensor.unsqueeze(0).numpy().astype(np.float32)
