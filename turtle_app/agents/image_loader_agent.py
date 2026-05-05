from __future__ import annotations

from pathlib import Path

from PIL import Image


class ImageLoaderAgent:
    """Agent 1: load and validate an image file (no ML)."""

    def load_rgb(self, path: Path) -> Image.Image:
        if not path.is_file():
            raise FileNotFoundError(path)
        image = Image.open(path).convert("RGB")
        return image
