"""EMA teacher helpers (Mean Teacher). Pass *unwrapped* modules (not DDP wrappers)."""

from __future__ import annotations

import copy

import torch
from torch import nn


def build_teacher(student: nn.Module) -> nn.Module:
    teacher = copy.deepcopy(student)
    teacher.eval()
    teacher.requires_grad_(False)
    return teacher


@torch.no_grad()
def copy_weights(teacher: nn.Module, student: nn.Module) -> None:
    for pt, ps in zip(teacher.parameters(), student.parameters()):
        pt.copy_(ps)
    for bt, bs in zip(teacher.buffers(), student.buffers()):
        bt.copy_(bs)


@torch.no_grad()
def ema_update(teacher: nn.Module, student: nn.Module, decay: float) -> None:
    tp = [p for p in teacher.parameters()]
    sp = [p.detach() for p in student.parameters()]
    torch._foreach_mul_(tp, decay)
    torch._foreach_add_(tp, sp, alpha=1.0 - decay)
    for bt, bs in zip(teacher.buffers(), student.buffers()):
        bt.copy_(bs)
