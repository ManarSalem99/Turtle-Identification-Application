"""Small helpers for efficient inference on NVIDIA GPUs (e.g. RTX 4050)."""

from __future__ import annotations

import torch


def configure_cuda_for_inference() -> None:
    """
    Tune PyTorch CUDA behavior for repeatable 224×224 MegaDescriptor forwards.

    `cudnn.benchmark` lets cuDNN pick fast algorithms for fixed input shapes.
    Mixed precision is intentionally not enabled here because embeddings are tiny
    and float32 avoids any numerical drift for cosine matching.
    """
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
