from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


PRIMARY_WEIGHTS_FILENAME = "sea_turtle_final_weights.pth"
LEGACY_WEIGHTS_FILENAME = "turtle_backbone_v1.pth"


def resolve_backbone_weights(root: Path | None = None) -> Path | None:
    """
    Locate saved MegaDescriptor backbone weights.

    Prefer the course deliverable filename, then fall back to legacy names.

    Args:
        root: Project root folder. Defaults to sibling of the ``turtle_app`` package.

    Returns:
        Path to weights if found, otherwise None (pretrained timm weights only).
    """
    root = root or project_root()
    for name in (PRIMARY_WEIGHTS_FILENAME, LEGACY_WEIGHTS_FILENAME):
        candidate = root / name
        if candidate.is_file():
            return candidate
    return None


@dataclass(frozen=True)
class AppPaths:
    """Central place for configurable paths (easy to swap for tests or other machines)."""

    metadata_csv: Path
    image_root: Path
    gallery_cache: Path
    backbone_weights: Path | None

    @classmethod
    def default(cls) -> "AppPaths":
        root = project_root()
        return cls(
            metadata_csv=root / "metadata" / "datasets" / "SeaTurtleIDHeads" / "metadata.csv",
            image_root=root / "data" / "256x256_bbox",
            gallery_cache=root / "cache" / "turtle_gallery.npz",
            backbone_weights=resolve_backbone_weights(root),
        )
