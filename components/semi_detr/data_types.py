"""Batch containers."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from components.semi_detr.semi_detr_defs import Target, ViewMeta


def _to(t: Tensor | None, device, nb: bool):
    return None if t is None else t.to(device, non_blocking=nb)


@dataclass
class ViewBatch:
    images: Tensor  # [B,3,H,W]
    masks: Tensor  # [B,H,W] bool, True = padding
    metas: list[ViewMeta]

    def to(self, device, non_blocking: bool = True) -> ViewBatch:
        return ViewBatch(_to(self.images, device, non_blocking), _to(self.masks, device, non_blocking), self.metas)


@dataclass
class LabeledBatch:
    images: Tensor
    masks: Tensor
    targets: list[Target]

    def to(self, device, non_blocking: bool = True) -> LabeledBatch:
        return LabeledBatch(
            _to(self.images, device, non_blocking),
            _to(self.masks, device, non_blocking),
            [{k: v.to(device, non_blocking=non_blocking) for k, v in t.items()} for t in self.targets],
        )


@dataclass
class UnlabeledBatch:
    weak: ViewBatch  # teacher input
    strong: ViewBatch  # student input
    strong2: ViewBatch | None = None  # second student view (for CQC)

    def to(self, device, non_blocking: bool = True) -> UnlabeledBatch:
        return UnlabeledBatch(
            self.weak.to(device, non_blocking),
            self.strong.to(device, non_blocking),
            None if self.strong2 is None else self.strong2.to(device, non_blocking),
        )
