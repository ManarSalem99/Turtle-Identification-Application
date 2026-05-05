"""
Precompute L2-normalized MegaDescriptor embeddings for the training split.

Usage (from HW 6 folder, with dataset under data/256x256_bbox):
    python build_gallery.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image

from turtle_app.config import AppPaths
from turtle_app.mega_descriptor_embedder import MegaDescriptorEmbedder


def _load_batch(paths: list[Path], size: int = 224) -> np.ndarray:
    transform = T.Compose(
        [
            T.Resize((size, size)),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    tensors = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        tensors.append(transform(img).unsqueeze(0))
    batch = torch.cat(tensors, dim=0).numpy().astype(np.float32)
    return batch


def main() -> int:
    paths_cfg = AppPaths.default()
    if not paths_cfg.metadata_csv.is_file():
        print(f"Missing metadata CSV: {paths_cfg.metadata_csv}", file=sys.stderr)
        return 1
    if not paths_cfg.image_root.is_dir():
        print(f"Missing image root: {paths_cfg.image_root}", file=sys.stderr)
        return 1

    meta = pd.read_csv(paths_cfg.metadata_csv)
    train = meta.query('split == "train"').copy()
    file_paths: list[Path] = []
    labels: list[str] = []
    for _, row in train.iterrows():
        rel = Path(str(row["path"]))
        full = paths_cfg.image_root / rel
        if not full.is_file():
            continue
        file_paths.append(full)
        labels.append(str(row["identity"]))

    if not file_paths:
        print("No training images found under image_root; check paths in metadata.", file=sys.stderr)
        return 1

    weights = paths_cfg.backbone_weights if paths_cfg.backbone_weights and paths_cfg.backbone_weights.is_file() else None
    embedder = MegaDescriptorEmbedder(weights_path=weights)
    batch_size = 32
    chunks: list[np.ndarray] = []
    for start in range(0, len(file_paths), batch_size):
        batch_paths = file_paths[start : start + batch_size]
        batch = _load_batch(batch_paths)
        chunks.append(embedder.embed_batch(batch))

    features = np.vstack(chunks)
    labels_arr = np.array(labels, dtype=object)
    paths_cfg.gallery_cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        paths_cfg.gallery_cache,
        features=features,
        labels=labels_arr,
    )
    print(f"Saved gallery: {paths_cfg.gallery_cache} ({features.shape[0]} vectors, dim {features.shape[1]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
