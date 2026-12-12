"""Atomic checkpoint writing and safe loading."""

import os
from pathlib import Path

import torch

FORMAT_VERSION = 1


def save_checkpoint(path: Path, config: dict, **state):
    """Write to a temporary file first so an interrupted save never corrupts ``path``."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"format_version": FORMAT_VERSION, "config": config, **state}, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str | Path, mmap: bool = False) -> dict:
    """``mmap=True`` reads tensors lazily from disk: for inference, which needs only part of a checkpoint."""
    return torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)
