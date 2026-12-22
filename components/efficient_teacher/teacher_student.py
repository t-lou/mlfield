"""Student and its EMA teacher, shared by the YOLO and the Faster R-CNN variant of Efficient Teacher."""

from __future__ import annotations

import copy
import math

import torch
from torch import nn

from components.efficient_teacher.efficient_teacher_defs import EfficientTeacherConfig


class TeacherStudent(nn.Module):
    def __init__(self, student: nn.Module, cfg: EfficientTeacherConfig):
        super().__init__()
        self.cfg = cfg.resolved()
        self.student = student
        self.teacher = copy.deepcopy(student).eval().requires_grad_(False)
        self.ema_updates = 0  # the teacher is the EMA of the student from the first step on
        self._ema_pairs = None

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()
        return self

    def _apply(self, fn):
        self._ema_pairs = None  # .to() may replace the tensors
        return super()._apply(fn)

    @torch.no_grad()
    def update_teacher(self) -> None:
        """EMA over weights and BatchNorm statistics, with the decay ramp of ``ModelEMA`` in the YOLO script.
        The teacher is also what gets evaluated, in burn-in too, like the EMA weights of the YOLO script."""
        if self._ema_pairs is None:
            source = self.student.state_dict()
            pairs = [(value, source[name]) for name, value in self.teacher.state_dict().items()]
            floating = [(t, s) for t, s in pairs if t.is_floating_point()]
            self._ema_pairs = (
                [t for t, _ in floating],
                [s for _, s in floating],
                [(t, s) for t, s in pairs if not t.is_floating_point()],
            )
        target, source, other = self._ema_pairs
        self.ema_updates += 1
        decay = self.cfg.ema_decay * (1.0 - math.exp(-self.ema_updates / self.cfg.ema_tau))
        torch._foreach_lerp_(target, source, 1.0 - decay)
        for t, s in other:  # e.g. num_batches_tracked
            t.copy_(s)
