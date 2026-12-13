"""Rebuild trained models (v1 or v2 checkpoints) and warm-start v2 models from other checkpoints."""

from pathlib import Path

import torch
from components.utils.checkpoint_io import load_checkpoint

from experiments.grey2rgb.v1.checkpoint import load_model as load_v1_model
from experiments.grey2rgb.v1.color_bins import adapt_model, inference_model

from .config import VERSION, config_from_dict
from .model import build_model


def load_model(path: str | Path, device: torch.device, use_ema: bool = True):
    """Returns (model in eval mode, config). Dispatches on ``config["version"]``: checkpoints without the key
    are v1. Both configs expose ``.data`` (gray_mode, image_size, ...), which is all the CLIs need."""
    checkpoint = load_checkpoint(path)
    if checkpoint["config"].get("version") != VERSION:
        return load_v1_model(path, device, use_ema)
    cfg = config_from_dict(checkpoint["config"])
    model = adapt_model(build_model(cfg.model), cfg.loss)
    weights = checkpoint["ema"] if use_ema and checkpoint.get("ema") else checkpoint["model"]
    model.load_state_dict(weights)
    return inference_model(model.to(device).eval(), cfg.loss), cfg


def load_pretrained(model: torch.nn.Module, path: str | Path, use_ema: bool = True) -> dict[str, list[str]]:
    """Warm start from a v1 checkpoint (CNN weights) or a v2 pretraining checkpoint (body, one-channel head).

    Loads every tensor whose name and shape match; everything else is reported, never an error:
    ``loaded`` (copied), ``new`` (stays at its identity initialization), ``ignored`` (e.g. v1 bottleneck attention).
    """
    checkpoint = load_checkpoint(path)
    state = checkpoint["ema"] if use_ema and checkpoint.get("ema") else checkpoint["model"]
    own = model.state_dict()
    loaded = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    model.load_state_dict(loaded, strict=False)
    return {
        "loaded": sorted(loaded),
        "new": sorted(set(own) - set(loaded)),
        "ignored": sorted(set(state) - set(loaded)),
    }
