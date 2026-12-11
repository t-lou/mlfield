"""Weak / strong views on tensors (CHW float in [0,1]). The dataset provides the base geometry
(resize / multi-scale); views only add flips (tracked in ViewMeta), photometric and cutout noise."""

from __future__ import annotations

import random

import torch
from torch import Tensor

from components.semi_detr.box_ops import hflip_boxes
from components.semi_detr.semi_detr_defs import Target, ViewMeta

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def color_jitter(img: Tensor, b: float = 0.4, c: float = 0.4, s: float = 0.4, p: float = 0.8) -> Tensor:
    if random.random() > p:
        return img

    def random_factor() -> float:
        return random.random() * 2 - 1

    img = img * (1 + random_factor() * b)
    m = img.mean()
    img = (img - m) * (1 + random_factor() * c) + m
    g = img.mean(0, keepdim=True)
    img = (img - g) * (1 + random_factor() * s) + g
    return img.clamp(0, 1)


def random_erase(
    img: Tensor, n: tuple[int, int] = (1, 5), scale: tuple[float, float] = (0.02, 0.2), p: float = 0.7
) -> Tensor:
    if random.random() > p:
        return img
    img = img.clone()
    _, H, W = img.shape
    for _ in range(random.randint(*n)):
        area = random.uniform(*scale) * H * W
        ar = random.uniform(0.3, 3.3)
        h = min(int((area * ar) ** 0.5), H)
        w = min(int((area / ar) ** 0.5), W)
        y, x = random.randint(0, H - h), random.randint(0, W - w)
        img[:, y : y + h, x : x + w] = torch.rand(3, 1, 1)
    return img


class SemiTransform:
    def __init__(self, mean=IMAGENET_MEAN, std=IMAGENET_STD, flip_p: float = 0.5):
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        self.flip_p = flip_p

    def _norm(self, img: Tensor) -> Tensor:
        return (img - self.mean) / self.std

    def _flip(self, img: Tensor) -> tuple[Tensor, ViewMeta]:
        if random.random() < self.flip_p:
            return img.flip(-1), ViewMeta(hflip=True)
        return img, ViewMeta(hflip=False)

    def weak(self, img: Tensor) -> tuple[Tensor, ViewMeta]:
        img, meta = self._flip(img)
        return self._norm(img), meta

    def strong(self, img: Tensor) -> tuple[Tensor, ViewMeta]:
        img, meta = self._flip(img)
        img = random_erase(color_jitter(img))
        return self._norm(img), meta

    def labeled(self, img: Tensor, target: Target) -> tuple[Tensor, Target]:
        img, meta = self.weak(img)
        boxes = hflip_boxes(target["boxes"]) if meta.hflip else target["boxes"]
        return img, {"boxes": boxes, "labels": target["labels"]}
