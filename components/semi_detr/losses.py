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

    def _cls_loss(self, logits: Tensor, matched, num_pos: Tensor) -> Tensor:
        B, Q, K = logits.shape
        batch_idx, query_idx, assigned, labels, _ = matched
        if self.mode == "softmax":
            tgt = torch.full((B, Q), K - 1, dtype=torch.long, device=logits.device)  # no-object
            if labels is not None:
                tgt[batch_idx, query_idx] = torch.where(assigned, labels, K - 1)
            return F.cross_entropy(logits.reshape(B * Q, K), tgt.reshape(-1))
        onehot = torch.zeros_like(logits)
        if labels is not None:
            onehot[batch_idx, query_idx, labels] = assigned.to(logits.dtype)
        return sigmoid_focal_loss(logits, onehot) / num_pos

    @staticmethod
    def _gather_matches(targets, assignments, device):
        """Flatten all assignments of the batch: (batch, query, assigned, target label, target box)."""
        sizes = torch.tensor([q.numel() for q, _ in assignments])
        num_targets = torch.tensor([t["labels"].numel() for t in targets])
        total = int(num_targets.sum())
        batch_idx = torch.arange(len(targets)).repeat_interleave(sizes).to(device, non_blocking=True)
        query_idx = torch.cat([q for q, _ in assignments]).to(device)
        target_idx = torch.cat([t for _, t in assignments]).to(device)
        if total == 0 or not query_idx.numel():
            return batch_idx, query_idx, None, None, None
        offsets = (num_targets.cumsum(0) - num_targets).repeat_interleave(sizes).to(device, non_blocking=True)
        has_targets = (num_targets > 0).repeat_interleave(sizes).to(device, non_blocking=True)
        assigned = (target_idx >= 0) & has_targets
        index = (target_idx.clamp_min(0) + offsets).clamp_max(total - 1)  # unassigned: any valid row
        labels = torch.cat([t["labels"] for t in targets])[index]
        boxes = torch.cat([t["boxes"] for t in targets]).float()[index]
        return batch_idx, query_idx, assigned, labels, boxes

    def _single(self, logits, boxes, matched, num_pos, suffix) -> dict[str, Tensor]:
        logits, boxes = logits.float(), boxes.float()
        loss_cls = self._cls_loss(logits, matched, num_pos)
        batch_idx, query_idx, assigned, _, target_boxes = matched
        loss_l1 = boxes.sum() * 0.0
        loss_giou = boxes.sum() * 0.0
        if target_boxes is not None:
            weight = assigned.to(boxes.dtype)
            predicted_boxes = boxes[batch_idx, query_idx]
            l1 = F.l1_loss(predicted_boxes, target_boxes, reduction="none").sum(-1)
            giou = paired_giou(cxcywh_to_xyxy(predicted_boxes), cxcywh_to_xyxy(target_boxes))
            loss_l1 = loss_l1 + (l1 * weight).sum() / (num_pos * 4)
            loss_giou = loss_giou + ((1 - giou) * weight).sum() / num_pos
        return {
            f"loss_o2m_cls{suffix}": self.w_cls * loss_cls,
            f"loss_o2m_l1{suffix}": self.w_l1 * loss_l1,
            f"loss_o2m_giou{suffix}": self.w_giou * loss_giou,
        }

    def forward(self, output: DETROutput, targets: list[Target], assignments) -> dict[str, Tensor]:
        matched = self._gather_matches(targets, assignments, output.pred_logits.device)
        assigned = matched[2]
        num_pos = output.pred_logits.new_ones(()) if assigned is None else assigned.sum().clamp_min(1)
        losses = self._single(output.pred_logits, output.pred_boxes, matched, num_pos, "")
        for i, aux in enumerate(output.aux_outputs):
            losses.update(self._single(aux["pred_logits"], aux["pred_boxes"], matched, num_pos, f"_aux{i}"))
        return losses
