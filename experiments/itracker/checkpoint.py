"""Rebuild a trained model from a checkpoint."""

from pathlib import Path

import torch
from components.utils.checkpoint_io import load_checkpoint

from .config import config_from_dict
from .model import build_model


def load_model(path: str | Path, device: torch.device):
    """Returns (model in eval mode, config)."""
    checkpoint = load_checkpoint(path)
    cfg = config_from_dict(checkpoint["config"])
    model = build_model(cfg)
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), cfg
