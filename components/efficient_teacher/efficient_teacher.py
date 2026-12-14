"""Student / EMA teacher pair and the losses of one training step."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable

import torch
from torch import Tensor, nn

from components.efficient_teacher.augmentation import (
    drop_erased_boxes,
    flip_pseudo_boxes,
    strong_view,
    weak_view,
)
from components.efficient_teacher.efficient_teacher_defs import EfficientTeacherConfig
from components.efficient_teacher.losses import AssignCells, unsupervised_loss
from components.efficient_teacher.pseudo_labels import generate_pseudo_labels

# (predictions, targets (N, 6), num_classes, device) -> scalar loss
SupervisedLoss = Callable[..., Tensor]


def _memory_format(images: Tensor) -> torch.memory_format:
    channels_last = images.is_contiguous(memory_format=torch.channels_last)
    return torch.channels_last if channels_last else torch.contiguous_format


class EfficientTeacher(nn.Module):
    def __init__(
        self,
        student: nn.Module,
        cfg: EfficientTeacherConfig,
        supervised_loss: SupervisedLoss,
        assign_cells: AssignCells,
    ):
        """``supervised_loss`` and ``assign_cells`` come from the YOLO training script, so that burn-in is
        exactly the supervised baseline."""
        super().__init__()
        self.cfg = cfg
        self.student = student
        self.teacher = copy.deepcopy(student).eval().requires_grad_(False)
        self.ema_updates = 0  # the teacher is the EMA of the student from the first step on
        self._ema_pairs = None
        self.supervised_loss = supervised_loss
        self.assign_cells = assign_cells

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

    def forward(
        self, labeled: Tensor, targets: Tensor, unlabeled: Tensor | None = None
    ) -> tuple[dict[str, Tensor], dict[str, Tensor | float]]:
        """``labeled``: normalized float images, ``targets``: flat (N, 6), ``unlabeled``: uint8 images or None."""
        cfg = self.cfg
        if unlabeled is None:
            predictions, _ = self.student(labeled, with_teacher=False)
            return {"sup": self.supervised_loss(predictions, targets, cfg.num_classes, labeled.device)}, {}

        with torch.no_grad():
            teacher_predictions, _ = self.teacher(weak_view(unlabeled), with_teacher=False)
            pseudo = generate_pseudo_labels(
                teacher_predictions,
                cfg.num_classes,
                cfg.tau_low,
                cfg.nms_iou_threshold,
                cfg.max_det,
                nms_on_cpu=cfg.nms_on_cpu,
            )
            strong, flip, erased = strong_view(unlabeled)
            pseudo = flip_pseudo_boxes(drop_erased_boxes(pseudo, erased), flip)

        strong = strong.contiguous(memory_format=_memory_format(labeled))
        # one forward for both, so that the BatchNorm statistics see labeled and unlabeled images together
        n = labeled.shape[0]
        predictions, _ = self.student(torch.cat((labeled, strong)), with_teacher=False)
        supervised = self.supervised_loss(tuple(p[:n] for p in predictions), targets, cfg.num_classes, labeled.device)
        losses = unsupervised_loss(
            tuple(p[n:] for p in predictions),
            pseudo,
            cfg.num_classes,
            self.assign_cells,
            cfg.tau_high,
            cfg.obj_box_threshold,
        )
        losses = {k: cfg.unsup_weight * v for k, v in losses.items()}
        losses["sup"] = supervised
        reliable = pseudo[:, 6] >= cfg.tau_high
        stats = {
            "reliable_per_img": reliable.sum() / unlabeled.shape[0],
            "uncertain_per_img": (~reliable).sum() / unlabeled.shape[0],
        }
        return losses, stats
