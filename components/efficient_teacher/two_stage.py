"""Efficient Teacher for a two-stage detector (torchvision Faster R-CNN).

The paper builds on one-stage YOLOv5; this is the two-stage counterpart in the style of Unbiased Teacher / Soft Teacher
with the Pseudo Label Assigner of Efficient Teacher: the EMA teacher sees the plain image, its detections are split by
score into

* reliable (score >= ``tau_high``): ground truth for the student,
* uncertain (``tau_low`` <= score < ``tau_high``): *ignore regions*. A proposal or anchor that would be trained as
  background but overlaps such a box is neither positive nor negative, since the box may be an unlabeled object,
* background (below ``tau_low``): nothing, the teacher does not output these.

The student gets a strongly augmented copy. Ignore regions are implemented with label -1, which torchvision's
``BalancedPositiveNegativeSampler`` skips (positives are labels >= 1, negatives labels == 0).
"""

from __future__ import annotations

import torch
from torch import Tensor
from torchvision.models.detection.faster_rcnn import FasterRCNN
from torchvision.models.detection.roi_heads import RoIHeads
from torchvision.models.detection.rpn import RegionProposalNetwork
from torchvision.ops import box_iou

from components.efficient_teacher.augmentation import drop_erased_boxes, flip_pseudo_boxes, strong_view, weak_view
from components.efficient_teacher.efficient_teacher_defs import EfficientTeacherConfig
from components.efficient_teacher.teacher_student import TeacherStudent

_BOX_LOSSES = ("loss_box_reg", "loss_rpn_box_reg")


def _mark_background_near(labels: Tensor, boxes: Tensor, ignore_boxes: Tensor, iou_threshold: float) -> Tensor:
    """Label -1 for the background entries of ``labels`` that overlap an ignore box by at least ``iou_threshold``."""
    if ignore_boxes.numel() == 0 or boxes.numel() == 0:
        return labels
    near = box_iou(boxes, ignore_boxes.to(boxes.dtype)).amax(dim=1) >= iou_threshold
    return torch.where(near & (labels == 0), labels.new_full((), -1), labels)


class _IgnoreRegionRPN(RegionProposalNetwork):
    """Anchors that overlap an uncertain pseudo box at least as much as a real box would exclude them from the
    negatives (``bg_iou_thresh``) are ignored, as torchvision does for anchors between the two thresholds."""

    def assign_targets_to_anchors(self, anchors, targets):
        labels, matched = super().assign_targets_to_anchors(anchors, targets)
        threshold = self.proposal_matcher.low_threshold
        labels = [
            _mark_background_near(label, anchor, target.get("ignore_boxes", anchor.new_zeros((0, 4))), threshold)
            for label, anchor, target in zip(labels, anchors, targets)
        ]
        return labels, matched


class _IgnoreRegionRoIHeads(RoIHeads):
    ignore_iou: float = 0.5
    _ignore_boxes: list | None = None

    def select_training_samples(self, proposals, targets):
        self._ignore_boxes = [t.get("ignore_boxes") for t in targets]
        try:
            return super().select_training_samples(proposals, targets)
        finally:
            self._ignore_boxes = None

    def assign_targets_to_proposals(self, proposals, gt_boxes, gt_labels):
        matched, labels = super().assign_targets_to_proposals(proposals, gt_boxes, gt_labels)
        ignore_boxes = self._ignore_boxes or [None] * len(labels)
        labels = [
            label if ignore is None else _mark_background_near(label, proposal, ignore, self.ignore_iou)
            for label, proposal, ignore in zip(labels, proposals, ignore_boxes)
        ]
        return matched, labels


def enable_ignore_regions(model: FasterRCNN, ignore_iou: float) -> FasterRCNN:
    """Let ``model`` honor an ``ignore_boxes`` (n, 4) entry in its training targets. Only the behavior of two
    methods changes: no parameters or buffers, so state dicts stay interchangeable with the plain model."""
    if type(model.rpn) is RegionProposalNetwork:
        model.rpn.__class__ = _IgnoreRegionRPN
    if type(model.roi_heads) is RoIHeads:
        model.roi_heads.__class__ = _IgnoreRegionRoIHeads
    model.roi_heads.ignore_iou = ignore_iou
    return model


def pseudo_to_targets(
    pseudo: Tensor, batch_size: int, height: int, width: int, tau_high: float, min_size: float = 1.0
) -> list[dict[str, Tensor]]:
    """Flat (N, 8) normalized pseudo boxes -> torchvision targets with ``ignore_boxes`` for the uncertain ones.

    Boxes thinner than ``min_size`` pixels (after cropping at the image border) are dropped: torchvision rejects them.
    Labels are shifted by one (0 is the background).
    """
    scale = pseudo.new_tensor([width, height, width, height])
    xyxy = torch.cat((pseudo[:, 1:3] - pseudo[:, 3:5] / 2, pseudo[:, 1:3] + pseudo[:, 3:5] / 2), dim=1)
    xyxy = xyxy.clamp(0, 1) * scale
    valid = ((xyxy[:, 2:] - xyxy[:, :2]) >= min_size).all(dim=1)
    reliable = pseudo[:, 6] >= tau_high
    batch = pseudo[:, 0].long()
    targets = []
    for index in range(batch_size):
        mine = (batch == index) & valid
        keep, ignore = mine & reliable, mine & ~reliable
        targets.append(
            {"boxes": xyxy[keep], "labels": pseudo[keep, 5].long() + 1, "ignore_boxes": xyxy[ignore]},
        )
    return targets


def detections_to_pseudo(detections: list[dict[str, Tensor]], height: int, width: int) -> Tensor:
    """torchvision detections (XYXY pixels, labels from 1) -> flat (N, 8) rows ``[b, cx, cy, w, h, class, score, 1]``."""
    rows = []
    for index, detection in enumerate(detections):
        boxes = detection["boxes"].float()
        scale = boxes.new_tensor([width, height, width, height])
        xyxy = boxes / scale
        count = len(boxes)
        rows.append(
            torch.cat(
                (
                    boxes.new_full((count, 1), float(index)),
                    (xyxy[:, :2] + xyxy[:, 2:]) / 2,
                    xyxy[:, 2:] - xyxy[:, :2],
                    (detection["labels"].float() - 1).unsqueeze(1),
                    detection["scores"].float().unsqueeze(1),
                    boxes.new_ones((count, 1)),
                ),
                dim=1,
            )
        )
    return torch.cat(rows)


class EfficientTeacherRCNN(TeacherStudent):
    """Same interface as ``EfficientTeacher``: ``forward(labeled, targets, unlabeled) -> (losses, stats)``.

    ``labeled`` is a list (or batch) of float images in [0, 1], ``targets`` torchvision targets, ``unlabeled`` a uint8
    batch or None (burn-in).
    """

    def __init__(self, student: FasterRCNN, cfg: EfficientTeacherConfig):
        if not isinstance(student, FasterRCNN):
            raise TypeError(f"EfficientTeacherRCNN needs a torchvision FasterRCNN, got {type(student).__name__}")
        super().__init__(student, cfg)
        for net in (self.student, self.teacher):
            enable_ignore_regions(net, self.cfg.ignore_iou)
        roi_heads = self.teacher.roi_heads  # the teacher outputs everything above tau_low
        roi_heads.score_thresh = self.cfg.tau_low
        roi_heads.nms_thresh = self.cfg.nms_iou_threshold
        roi_heads.detections_per_img = self.cfg.max_det

    def forward(
        self, labeled: list[Tensor] | Tensor, targets: list[dict], unlabeled: Tensor | None = None
    ) -> tuple[dict[str, Tensor], dict[str, Tensor | float]]:
        cfg = self.cfg
        losses = {f"sup_{k}": v for k, v in self.student(list(labeled), targets).items()}
        if unlabeled is None:
            return losses, {}

        height, width = unlabeled.shape[-2:]
        with torch.no_grad():
            detections = self.teacher(list(weak_view(unlabeled, normalized=False)))
            pseudo = detections_to_pseudo(detections, height, width)
            strong, flip, erased = strong_view(unlabeled, normalized=False)
            pseudo = flip_pseudo_boxes(drop_erased_boxes(pseudo, erased), flip)
            pseudo_targets = pseudo_to_targets(pseudo, unlabeled.shape[0], height, width, cfg.tau_high)

        unsupervised = self.student(list(strong), pseudo_targets)
        for key, value in unsupervised.items():
            if cfg.unsup_box_loss or key not in _BOX_LOSSES:
                losses[f"unsup_{key}"] = cfg.unsup_weight * value
        reliable = sum(len(t["boxes"]) for t in pseudo_targets)
        uncertain = sum(len(t["ignore_boxes"]) for t in pseudo_targets)
        return losses, {
            "reliable_per_img": reliable / unlabeled.shape[0],
            "uncertain_per_img": uncertain / unlabeled.shape[0],
        }
