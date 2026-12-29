"""Seeding, device/AMP helpers, LR schedule, optimizer groups and EMA."""

import math
import random
from contextlib import nullcontext

import numpy as np
import torch
from torch import nn


def seed_everything(seed: int, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_amp(device: torch.device, amp: str) -> str:
    """Fall back to what the device supports."""
    if device.type != "cuda":
        return "off" if amp == "fp16" else amp
    if amp == "bf16" and not torch.cuda.is_bf16_supported():
        return "fp16"
    return amp


def autocast(device: torch.device, amp: str):
    dtype = torch.float16 if amp == "fp16" else torch.bfloat16
    return torch.autocast(device.type, dtype=dtype, enabled=amp != "off")


def to_float(batch: torch.Tensor, device: torch.device) -> torch.Tensor:
    return batch.to(device, non_blocking=True).float() / 255


def warmup_cosine(step: int, warmup_steps: int, max_steps: int, min_ratio: float) -> float:
    """LR multiplier: linear warmup, then cosine decay down to ``min_ratio``."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


def weight_decay_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """No weight decay on biases and normalization parameters."""
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


@torch.no_grad()
def update_ema(ema: nn.Module, model: nn.Module, step: int, max_decay: float):
    """The decay ramps up so early EMA weights are not dominated by the initialization."""
    decay = min(max_decay, (1 + step) / (10 + step))
    torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - decay)


def build_amp(device: torch.device, use_amp: bool, amp_dtype: str):
    """Return (autocast context, GradScaler or None). The scaler is only needed for float16."""
    if device.type != "cuda" or not use_amp:
        return nullcontext(), None
    if amp_dtype == "bfloat16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16), None
    return torch.autocast(device_type="cuda", dtype=torch.float16), torch.amp.GradScaler("cuda", enabled=True)


def backward_step(
    loss: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    scaler,
    params=None,
    grad_clip: float = 0.0,
) -> None:
    """Backward pass and optimizer step, with or without a GradScaler; ``grad_clip > 0`` clips ``params``' norm."""
    if scaler is None:
        loss.backward()
    else:
        scaler.scale(loss).backward()
    if grad_clip > 0:
        if scaler is not None:
            scaler.unscale_(optimizer)  # clip the true gradients
        torch.nn.utils.clip_grad_norm_(params, grad_clip)
    if scaler is None:
        optimizer.step()
    else:
        scaler.step(optimizer)
        scaler.update()


def build_adamw(
    model: nn.Module, lr: float, weight_decay: float, betas: tuple[float, float] = (0.9, 0.999)
) -> torch.optim.Optimizer:
    """AdamW over the trainable parameters; no weight decay for biases, norms and tokens."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:  # frozen parts, e.g. an EMA target encoder
            continue
        (no_decay if p.ndim < 2 or "token" in name else decay).append(p)
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=betas)
