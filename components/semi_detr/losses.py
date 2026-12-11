"""One-to-many set loss on top of (query_idx, target_idx) assignments; -1 marks unassigned queries.

Class term follows the detector's ``class_activation``:
  softmax: CE over C+1 classes, unassigned queries -> no-object (index C), mean over queries
  sigmoid: focal loss on C logits, normalized by number of assigned queries
L1 is averaged over the 4 coordinates (like nn.L1Loss), GIoU as 1 - giou.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from components.semi_detr.box_ops import cxcywh_to_xyxy, paired_giou
from components.semi_detr.semi_detr_defs import DETROutput, Target


def sigmoid_focal_loss(logits: Tensor, targets: Tensor, alpha: float = 0.25, gamma: float = 2.0) -> Tensor:
    p = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    loss = ce * (1 - p_t) ** gamma
    if alpha >= 0:
        loss = (alpha * targets + (1 - alpha) * (1 - targets)) * loss
    return loss.sum()


class OneToManyLoss(nn.Module):
    """Aux layers (if any) reuse the final-layer assignment."""

    def __init__(self, mode: str = "softmax", w_cls: float = 1.0, w_l1: float = 5.0, w_giou: float = 2.0):
        super().__init__()
        assert mode in ("softmax", "sigmoid")
        self.mode = mode
        self.w_cls, self.w_l1, self.w_giou = w_cls, w_l1, w_giou

    def _cls_loss(self, logits: Tensor, targets, assignments, num_pos: Tensor) -> Tensor:
        B, Q, K = logits.shape
        if self.mode == "softmax":
            tgt = torch.full((B, Q), K - 1, dtype=torch.long, device=logits.device)  # no-object
            for b, ((qi, ti), t) in enumerate(zip(assignments, targets)):
                if t["labels"].numel():
                    assigned = ti >= 0
                    labels = t["labels"][ti.clamp_min(0)]
                    tgt[b, qi] = torch.where(assigned, labels, K - 1)
            return F.cross_entropy(logits.reshape(B * Q, K), tgt.reshape(-1))
        onehot = torch.zeros_like(logits)
        for b, ((qi, ti), t) in enumerate(zip(assignments, targets)):
            if t["labels"].numel():
                assigned = ti >= 0
                labels = t["labels"][ti.clamp_min(0)]
                onehot[b, qi, labels] = assigned.to(logits.dtype)
        return sigmoid_focal_loss(logits, onehot) / num_pos

    def _single(self, logits, boxes, targets, assignments, num_pos, suffix) -> dict[str, Tensor]:
        logits, boxes = logits.float(), boxes.float()
        assignments = [(q.to(logits.device), t.to(logits.device)) for q, t in assignments]
        loss_cls = self._cls_loss(logits, targets, assignments, num_pos)
        loss_l1 = boxes.sum() * 0.0
        loss_giou = boxes.sum() * 0.0
        for b, ((qi, ti), t) in enumerate(zip(assignments, targets)):
            if t["boxes"].numel():
                assigned = (ti >= 0).to(boxes.dtype)
                predicted_boxes = boxes[b, qi]
                target_boxes = t["boxes"][ti.clamp_min(0)].float()
                l1 = F.l1_loss(predicted_boxes, target_boxes, reduction="none").sum(-1)
                giou = paired_giou(cxcywh_to_xyxy(predicted_boxes), cxcywh_to_xyxy(target_boxes))
                loss_l1 = loss_l1 + (l1 * assigned).sum() / (num_pos * 4)
                loss_giou = loss_giou + ((1 - giou) * assigned).sum() / num_pos
        return {
            f"loss_o2m_cls{suffix}": self.w_cls * loss_cls,
            f"loss_o2m_l1{suffix}": self.w_l1 * loss_l1,
            f"loss_o2m_giou{suffix}": self.w_giou * loss_giou,
        }

    def forward(self, output: DETROutput, targets: list[Target], assignments) -> dict[str, Tensor]:
        num_pos = torch.stack([(target_indices >= 0).sum() for _, target_indices in assignments]).sum().clamp_min(1)
        losses = self._single(output.pred_logits, output.pred_boxes, targets, assignments, num_pos, "")
        for i, aux in enumerate(output.aux_outputs):
            losses.update(
                self._single(aux["pred_logits"], aux["pred_boxes"], targets, assignments, num_pos, f"_aux{i}")
            )
        return losses
