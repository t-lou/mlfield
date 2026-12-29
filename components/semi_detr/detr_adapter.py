"""Adapter for ``components.detection.detr.DeTr`` (softmax logits with no-object class last).

DeTr's own forward returns only (out, distill_loss) and hides the decoder features, so the adapter
re-runs the backbone and ``DeTr.decode`` to expose ``query_embeds`` (needed for cross-view query
consistency). Notes:
  * DeTr has no padding-mask support: use fixed-size inputs (e.g. DetrTrainConfig.image_size); masks are ignored.
  * Standard attention has no aux outputs. Deformable attention (``attention="deformable"``) returns per-layer
    ``aux_outputs`` while training when ``aux_loss`` is set; the one-to-one set loss supervises them, while the
    one-to-many loss, consistency loss and pseudo labels use the final layer only.
  * Teacher feature distillation is not used: build DeTr with ``teacher_model=None`` (an attached teacher
    would also be deep-copied into the EMA teacher).
"""

from __future__ import annotations

import warnings

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from components.detection.detr import (
    DeTr,
    DetrArchConfig,
    DetrVariant,
    HungarianMatcher,
    SetCriterion,
)
from components.semi_detr.semi_detr_defs import DETRAdapter, DETROutput, Target


class DeTrAdapter(DETRAdapter):
    class_activation = "softmax"

    def __init__(
        self,
        detr: DeTr,
        matcher: HungarianMatcher | None = None,
        criterion: SetCriterion | None = None,
        *,
        allow_teacher: bool = False,
    ):
        super().__init__()
        if detr.teacher_model is not None and not allow_teacher:
            raise ValueError("Build DeTr with teacher_model=None for Semi-DETR.")
        self.detr = detr
        self.num_classes = detr.num_classes
        self.matcher = matcher or HungarianMatcher()
        self.criterion_impl = criterion or SetCriterion(self.num_classes, self.matcher)
        self._mask_checked = False

    @classmethod
    def from_variant(
        cls, variant: str, num_classes: int, gradient_checkpointing: bool = False, **arch_options
    ) -> DeTrAdapter:
        """``arch_options``: further ``DetrArchConfig`` fields, e.g. ``attention="deformable"``."""
        arch = DetrArchConfig(variant=DetrVariant[variant], **arch_options)
        return cls(DeTr(num_classes=num_classes, arch=arch, gradient_checkpointing=gradient_checkpointing))

    @classmethod
    def from_config(cls, cfg) -> DeTrAdapter:
        """Build from a ``SemiDETRConfig`` (``detr_variant``, ``detr_attention``, ``deformable_*``, ...)."""
        return cls.from_variant(
            cfg.detr_variant,
            cfg.num_classes,
            cfg.gradient_checkpointing,
            attention=cfg.detr_attention,
            deformable_levels=cfg.deformable_levels,
            deformable_points=cfg.deformable_points,
            box_refine=cfg.box_refine,
            aux_loss=cfg.aux_loss,
            low_memory=cfg.deformable_low_memory,
            deformable_impl=cfg.deformable_impl,
        )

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
        with_aux = d.training and d.aux_loss
        out, hs = d.decode(feats, with_aux=with_aux)  # hs: (B, Q, D); standard or deformable attention
        return DETROutput(
            out["pred_logits"], out["pred_boxes"], query_embeds=hs, aux_outputs=out.get("aux_outputs", [])
        )

    def criterion(self, output: DETROutput, targets: list[Target], indices=None) -> dict[str, Tensor]:
        c = self.criterion_impl
        if indices is None:
            indices = self.hungarian_match(output, targets)
        res = c._layer_loss(
            {"pred_logits": output.pred_logits.float(), "pred_boxes": output.pred_boxes.float()},
            targets,
            indices=indices,
        )
        losses = {
            "loss_ce": c.ce_weight * res["loss_ce"],
            "loss_bbox": c.bbox_weight * res["loss_bbox"],
            "loss_giou": c.giou_weight * res["loss_giou"],
        }
        if output.aux_outputs:
            # intermediate decoder layers: matched on their own, all in one device->host transfer
            aux = [{k: v.float() for k, v in layer.items()} for layer in output.aux_outputs]
            aux_indices = c._match_all_layers(aux, targets)
            losses["loss_aux"] = sum(c._layer_loss(a, targets, indices=i)["loss"] for a, i in zip(aux, aux_indices))
        return losses

    @torch.no_grad()
    def hungarian_match(self, output: DETROutput, targets: list[Target], costs=None):
        """Same cost as HungarianMatcher, with one device->host and one host->device transfer per batch."""
        costs = self.matching_cost(output, targets) if costs is None else costs
        return self.matcher.solve(costs, output.pred_logits.device)

    @torch.no_grad()
    def matching_cost(self, output: DETROutput, targets: list[Target]) -> list[Tensor]:
        """HungarianMatcher's cost for the whole batch at once (targets padded to the largest count)."""
        return self.matcher.matching_cost(output.pred_logits, output.pred_boxes, targets)
