"""Rebuild a trained model from a checkpoint."""

from pathlib import Path

import torch
from components.utils.checkpoint_io import load_checkpoint

from .color_bins import adapt_model, inference_model
from .config import config_from_dict
from .model import build_model


def load_model(path: str | Path, device: torch.device, use_ema: bool = True):
    """Rebuild the model from a checkpoint. Returns (model in eval mode, config)."""
    checkpoint = load_checkpoint(path)
    cfg = config_from_dict(checkpoint["config"])
    model = adapt_model(build_model(cfg.model), cfg.loss)
    weights = checkpoint["ema"] if use_ema and checkpoint.get("ema") else checkpoint["model"]
    model.load_state_dict(weights)
    return inference_model(model.to(device).eval(), cfg.loss), cfg
