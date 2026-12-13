"""Batch containers."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from components.semi_detr.semi_detr_defs import Target, ViewMeta


def _to(t: Tensor | None, device, nb: bool):
    return None if t is None else t.to(device, non_blocking=nb)


@dataclass
class ViewBatch:
    images: Tensor  # [B,3,H,W]
    masks: Tensor  # [B,H,W] bool, True = padding
    metas: list[ViewMeta]
    erased: Tensor | None = None  # [B,H,W] bool, True = overwritten by random erasing

    def to(self, device, non_blocking: bool = True) -> ViewBatch:
        return ViewBatch(
            _to(self.images, device, non_blocking),
            _to(self.masks, device, non_blocking),
            self.metas,
            _to(self.erased, device, non_blocking),
        )

    def pin_memory(self) -> ViewBatch:
        erased = None if self.erased is None else self.erased.pin_memory()
        return ViewBatch(self.images.pin_memory(), self.masks.pin_memory(), self.metas, erased)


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

    def pin_memory(self) -> LabeledBatch:
        counts, boxes, labels = _pack_targets(self.targets)
        return _unpack_labeled(
            self.images.pin_memory(), self.masks.pin_memory(), counts, boxes.pin_memory(), labels.pin_memory()
        )

    def __reduce__(self):
        # worker -> main process: two target tensors instead of two per image (file descriptors, IPC time)
        return _unpack_labeled, (self.images, self.masks, *_pack_targets(self.targets))


def _pack_targets(targets):
    return (
        [len(t["labels"]) for t in targets],
        torch.cat([t["boxes"] for t in targets]),
        torch.cat([t["labels"] for t in targets]),
    )


def _unpack_labeled(images, masks, counts, boxes, labels) -> LabeledBatch:
    targets = [{"boxes": b, "labels": c} for b, c in zip(boxes.split(counts), labels.split(counts))]
    return LabeledBatch(images, masks, targets)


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

    def pin_memory(self) -> UnlabeledBatch:
        return UnlabeledBatch(
            self.weak.pin_memory(),
            self.strong.pin_memory(),
            None if self.strong2 is None else self.strong2.pin_memory(),
        )
