"""Weak / strong views on whole batches, meant to run on the training device.

The DataLoader workers only decode and resize (uint8 CHW, see ``semi_detr_data``); flips, color jitter,
random erasing and normalization happen here, so that the workers, the inter-process transfer and the
host-to-device copy all handle 1 byte per value instead of 4 (and one copy of each unlabeled image
instead of three views). Random parameters are drawn per sample on the CPU: no device -> host sync.
"""

from __future__ import annotations

import torch
from torch import Tensor

from components.semi_detr.data_types import LabeledBatch, UnlabeledBatch, ViewBatch
from components.semi_detr.semi_detr_defs import ViewMeta

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def to_unit_float(images: Tensor) -> Tensor:
    """New float32 tensor in [0, 1] from uint8 or float images (safe to modify in place)."""
    if images.dtype == torch.uint8:
        return images.float().div_(255)
    return images.float().clone()


def color_jitter(img: Tensor, b: float = 0.4, c: float = 0.4, s: float = 0.4, p: float = 0.8) -> Tensor:
    """Brightness, contrast and saturation jitter of [B,3,H,W] in [0, 1]. Modifies ``img`` in place."""
    n = img.shape[0]
    apply = torch.rand(n) <= p

    def factors(amount: float) -> Tensor:
        f = torch.where(apply, 1 + (torch.rand(n) * 2 - 1) * amount, 1.0)  # 1 = identity
        return f.view(n, 1, 1, 1).to(img.device, non_blocking=True)

    img.mul_(factors(b))
    mean = img.mean((1, 2, 3), keepdim=True)
    img.sub_(mean).mul_(factors(c)).add_(mean)
    gray = img.mean(1, keepdim=True)
    return img.sub_(gray).mul_(factors(s)).add_(gray).clamp_(0, 1)


def random_erase(
    img: Tensor, n: tuple[int, int] = (1, 5), scale: tuple[float, float] = (0.02, 0.2), p: float = 0.7
) -> Tensor:
    """Fill ``n`` random rectangles per image of [B,3,H,W] with a random color each."""
    batch, _, H, W = img.shape
    dev = img.device
    count = torch.randint(n[0], n[1] + 1, (batch,))
    count[torch.rand(batch) > p] = 0
    area = (scale[0] + torch.rand(n[1], batch) * (scale[1] - scale[0])) * H * W
    ratio = 0.3 + torch.rand(n[1], batch) * 3.0
    h = (area * ratio).sqrt().long().clamp_max(H)
    w = (area / ratio).sqrt().long().clamp_max(W)
    y = (torch.rand(n[1], batch) * (H - h + 1)).long()
    x = (torch.rand(n[1], batch) * (W - w + 1)).long()
    active = torch.arange(n[1])[:, None] < count
    bounds = torch.stack((y, torch.where(active, y + h, y), x, x + w)).to(dev, non_blocking=True)  # [4,n,B]
    colors = torch.rand(n[1], batch, 3, 1, 1).to(dev, non_blocking=True)
    rows = torch.arange(H, device=dev)
    cols = torch.arange(W, device=dev)
    for k in range(n[1]):
        y0, y1, x0, x1 = bounds[:, k, :, None]
        inside = ((rows >= y0) & (rows < y1))[:, None, :, None] & ((cols >= x0) & (cols < x1))[:, None, None, :]
        img = torch.where(inside, colors[k], img)
    return img


class SemiTransform:
    def __init__(self, mean=IMAGENET_MEAN, std=IMAGENET_STD, flip_p: float = 0.5):
        self.mean = torch.tensor(mean).view(1, 3, 1, 1)
        self.std = torch.tensor(std).view(1, 3, 1, 1)
        self.flip_p = flip_p

    def _norm(self, img: Tensor) -> Tensor:
        """In place."""
        mean = self.mean.to(img.device, non_blocking=True)
        std = self.std.to(img.device, non_blocking=True)
        return img.sub_(mean).div_(std)

    def _flip(self, img: Tensor) -> tuple[Tensor, Tensor]:
        flip = torch.rand(img.shape[0]) < self.flip_p
        mask = flip.to(img.device, non_blocking=True).view(-1, 1, 1, 1)
        return torch.where(mask, img.flip(-1), img), flip

    def weak(self, images: Tensor) -> tuple[Tensor, list[ViewMeta]]:
        img, flip = self._flip(to_unit_float(images))
        return self._norm(img), [ViewMeta(hflip=f) for f in flip.tolist()]

    def strong(self, images: Tensor) -> tuple[Tensor, list[ViewMeta]]:
        img, flip = self._flip(to_unit_float(images))
        img = random_erase(color_jitter(img))
        return self._norm(img), [ViewMeta(hflip=f) for f in flip.tolist()]

    def labeled(self, batch: LabeledBatch) -> LabeledBatch:
        images, metas = self.weak(batch.images)
        counts = [len(t["boxes"]) for t in batch.targets]
        boxes = torch.cat([t["boxes"] for t in batch.targets])
        flip = torch.tensor([m.hflip for m in metas]).repeat_interleave(torch.tensor(counts))
        flip = flip.to(boxes.device, non_blocking=True)
        cx = torch.where(flip, 1.0 - boxes[:, 0], boxes[:, 0])
        boxes = torch.cat((cx[:, None], boxes[:, 1:]), dim=1)
        targets = [{"boxes": b, "labels": t["labels"]} for b, t in zip(boxes.split(counts), batch.targets)]
        return LabeledBatch(images, batch.masks, targets)

    def unlabeled(self, batch: ViewBatch, two_strong_views: bool = True) -> UnlabeledBatch:
        def view(augment) -> ViewBatch:
            images, metas = augment(batch.images)
            return ViewBatch(images, batch.masks, metas)

        return UnlabeledBatch(view(self.weak), view(self.strong), view(self.strong) if two_strong_views else None)
