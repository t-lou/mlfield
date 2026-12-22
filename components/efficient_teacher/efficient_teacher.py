"""YOLO variant: student / EMA teacher pair and the losses of one training step."""

from __future__ import annotations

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
from components.efficient_teacher.teacher_student import TeacherStudent

# (predictions, targets (N, 6), num_classes, device) -> scalar loss
SupervisedLoss = Callable[..., Tensor]


def _memory_format(images: Tensor) -> torch.memory_format:
    channels_last = images.is_contiguous(memory_format=torch.channels_last)
    return torch.channels_last if channels_last else torch.contiguous_format


class EfficientTeacher(TeacherStudent):
    def __init__(
        self,
        student: nn.Module,
        cfg: EfficientTeacherConfig,
        supervised_loss: SupervisedLoss,
        assign_cells: AssignCells,
    ):
        """``supervised_loss`` and ``assign_cells`` come from the YOLO training script, so that burn-in is
        exactly the supervised baseline."""
        super().__init__(student, cfg)
        self.supervised_loss = supervised_loss
        self.assign_cells = assign_cells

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
