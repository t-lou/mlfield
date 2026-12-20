"""Rebuild trained models. v3 checkpoints become a ``FlowColorizer``; v1/v2 checkpoints go through v2."""

from dataclasses import replace
from pathlib import Path

import torch
from components.utils.checkpoint_io import load_checkpoint

from experiments.grey2rgb.v2.checkpoint import load_model as load_older_model
from experiments.grey2rgb.v2.checkpoint import load_pretrained
from experiments.grey2rgb.v2.teacher import SemanticTeacher

from .config import VERSION, config_from_dict
from .model import FlowColorizer, build_model


def load_model(path: str | Path, device: torch.device, use_ema: bool = True, teacher_checkpoint: str | None = None):
    """Returns (model in eval mode, config). Every returned model maps normalized L to ab / AB_SCALE.

    A model trained with ``model.semantic_input`` also needs its frozen teacher: it is built from the stored
    ``semantic`` section; ``teacher_checkpoint`` replaces the stored weights path (e.g. on another machine)."""
    checkpoint = load_checkpoint(path, mmap=True)
    if checkpoint["config"].get("version") != VERSION:
        return load_older_model(path, device, use_ema)
    cfg = config_from_dict(checkpoint["config"])
    net = build_model(cfg.model, cfg.loss, cfg.flow)
    net.load_state_dict(checkpoint["ema"] if use_ema and checkpoint.get("ema") else checkpoint["model"])
    teacher = None
    if cfg.model.cond_dim > 0:
        semantic = replace(cfg.semantic, checkpoint=teacher_checkpoint or cfg.semantic.checkpoint)
        teacher = SemanticTeacher(semantic, device)
        if teacher.dim != cfg.model.cond_dim:
            raise ValueError(f"teacher feature size {teacher.dim} does not match the model's {cfg.model.cond_dim}")
    return FlowColorizer.from_config(net, cfg, teacher=teacher).to(device).eval(), cfg


def warm_start(model: torch.nn.Module, path: str | Path, use_ema: bool = True) -> dict[str, list[str]]:
    """``v2.load_pretrained`` plus the adaptation needed for a v1/v2 source (input L, output ab).

    - The output convolution stays zero-initialized: an ``ab`` predictor is not a velocity predictor.
    - ``stem`` / ``refine_in`` gain two input channels (noisy ab, placed before L): the L filters are kept and
      the new channels start at zero. Both tensors stay in ``new``, so they are trainable from step 0.
    """
    checkpoint = load_checkpoint(path)
    report = load_pretrained(model, path, use_ema)
    if checkpoint["config"].get("version") == VERSION:
        return report
    state = checkpoint["ema"] if use_ema and checkpoint.get("ema") else checkpoint["model"]
    own = model.state_dict()  # references to the parameters: in-place writes change the model
    with torch.no_grad():
        for name, p in model.head[-1].named_parameters():
            p.zero_()
            key = f"head.{len(model.head) - 1}.{name}"
            if key in report["loaded"]:
                report["loaded"].remove(key)
                report["new"].append(key)
        for key in ("stem.weight", "refine_in.weight"):
            if key in state and key in own and own[key].shape[1] == state[key].shape[1] + 2:
                source, target = state[key], own[key]
                target.zero_()
                target[:, : source.shape[1] - 1] = source[:, :-1]
                target[:, -1:] = source[:, -1:]
    return report
