"""Adapter for ``components.vit.detr.DeTr`` (softmax logits with no-object class last).

DeTr's own forward returns only (out, distill_loss) and hides the decoder features, so the adapter
re-runs the submodules (backbone -> encoder -> decoder -> head) to expose ``query_embeds`` (needed for
cross-view query consistency). Notes:
  * DeTr has no padding-mask support: use fixed-size inputs (e.g. DetrTrainConfig.image_size); masks are ignored.
  * No aux outputs -> one-to-many / one-to-one losses act on the final layer only.
  * Teacher feature distillation is not used: build DeTr with ``teacher_model=None`` (an attached teacher
    would also be deep-copied into the EMA teacher).
"""

from __future__ import annotations

import warnings

import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint

from components.semi_detr.semi_detr_defs import DETRAdapter, DETROutput, Target
from components.vit.detr import (
    DeTr,
    DetrArchConfig,
    DetrVariant,
    HungarianMatcher,
    SetCriterion,
    box_cxcywh_to_xyxy,
    generalized_box_iou,
)


class _FixedMatcher(nn.Module):
    """Hands precomputed indices to SetCriterion so it does not run (and sync on) the matcher again."""

    def __init__(self, indices):
        super().__init__()
        self.indices = indices

    def forward(self, *_):
        return self.indices


class DeTrAdapter(DETRAdapter):
    class_activation = "softmax"

    def __init__(self, detr: DeTr, matcher: HungarianMatcher | None = None, criterion: SetCriterion | None = None):
        super().__init__()
        if detr.teacher_model is not None:
            raise ValueError("Build DeTr with teacher_model=None for Semi-DETR.")
        self.detr = detr
        self.num_classes = detr.num_classes
        self.matcher = matcher or HungarianMatcher()
        self.criterion_impl = criterion or SetCriterion(self.num_classes, self.matcher)
        self._mask_checked = False

    @classmethod
    def from_variant(cls, variant: str, num_classes: int, gradient_checkpointing: bool = False) -> DeTrAdapter:
        arch = DetrArchConfig(variant=DetrVariant[variant])
        return cls(DeTr(num_classes=num_classes, arch=arch, gradient_checkpointing=gradient_checkpointing))

    # ------------------------------------------------------------------ contract
    def class_probs(self, output: DETROutput) -> Tensor:
        return output.pred_logits.float().softmax(-1)[..., :-1]

    def forward(self, images: Tensor, masks: Tensor | None = None) -> DETROutput:
        d = self.detr
        if masks is not None and not self._mask_checked:
            # first call only: reading a device mask makes the host wait for the GPU
            self._mask_checked = True
            if masks.any():
                warnings.warn(
                    "DeTr ignores padding masks; padded regions are processed as image content.", stacklevel=2
                )
        if d.gradient_checkpointing and d.training and torch.is_grad_enabled():
            feats = checkpoint(d.backbone.forward_detr, images, use_reentrant=False)
        else:
            feats = d.backbone.forward_detr(images)  # (B, C, H, W)
        memory = d.encoder(feats.flatten(2).transpose(1, 2))
        hs = d.decoder(memory)  # (B, Q, D)
        out = d.head(hs)
        return DETROutput(out["pred_logits"], out["pred_boxes"], query_embeds=hs)

    def criterion(self, output: DETROutput, targets: list[Target], indices=None) -> dict[str, Tensor]:
        c = self.criterion_impl
        if indices is None:
            indices = self.hungarian_match(output, targets)
        real = c.matcher
        c.matcher = _FixedMatcher(indices)
        try:
            res = c({"pred_logits": output.pred_logits.float(), "pred_boxes": output.pred_boxes.float()}, targets)
        finally:
            c.matcher = real
        return {
            "loss_ce": c.ce_weight * res["loss_ce"],
            "loss_bbox": c.bbox_weight * res["loss_bbox"],
            "loss_giou": c.giou_weight * res["loss_giou"],
        }

    @torch.no_grad()
    def hungarian_match(self, output: DETROutput, targets: list[Target], costs=None):
        """Same cost as HungarianMatcher, with one device->host and one host->device transfer per batch."""
        costs = self.matching_cost(output, targets) if costs is None else costs
        dev = output.pred_logits.device
        Q = output.pred_logits.shape[1]
        flat = torch.cat([c.reshape(-1) for c in costs]).float().cpu()
        rows, cols, sizes, off = [], [], [], 0
        for c in costs:
            n = c.shape[1]
            if n:
                i, j = linear_sum_assignment(flat[off : off + Q * n].view(Q, n).numpy())
                off += Q * n
                rows.append(torch.from_numpy(i))
                cols.append(torch.from_numpy(j))
            sizes.append(min(Q, n))
        if not rows:
            rows = cols = [torch.empty(0, dtype=torch.long)]
        query_idx = torch.cat(rows).long().to(dev, non_blocking=True)
        target_idx = torch.cat(cols).long().to(dev, non_blocking=True)
        return list(zip(query_idx.split(sizes), target_idx.split(sizes)))

    @torch.no_grad()
    def matching_cost(self, output: DETROutput, targets: list[Target]) -> list[Tensor]:
        """HungarianMatcher's cost for the whole batch at once (targets padded to the largest count)."""
        m = self.matcher
        prob = output.pred_logits.float().softmax(-1)
        boxes = output.pred_boxes.float()
        counts = [t["labels"].numel() for t in targets]
        if max(counts) == 0:
            return [boxes.new_zeros(boxes.shape[1], 0) for _ in targets]
        labels = pad_sequence([t["labels"] for t in targets], batch_first=True)  # [B,N]
        tb = pad_sequence([t["boxes"].float() for t in targets], batch_first=True)  # [B,N,4]
        cost = (
            -m.class_cost * prob.gather(2, labels[:, None, :].expand(-1, prob.shape[1], -1))
            + m.bbox_cost * torch.cdist(boxes, tb, p=1)
            - m.giou_cost * generalized_box_iou(box_cxcywh_to_xyxy(boxes), box_cxcywh_to_xyxy(tb))
        )
        return [cost[b, :, :n] for b, n in enumerate(counts)]
