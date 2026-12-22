"""Views of an unlabeled uint8 batch, built on the device.

The teacher sees the plain image, the student a photometrically distorted and randomly mirrored copy of it, so
pseudo boxes only need the mirroring applied.

TODO (paper): Mosaic and large-scale jitter for the student view (both need pseudo-box transforms), blur.
"""

from __future__ import annotations

from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import Tensor

from components.dataset.coco_like_detection_dataset import IMAGENET_MEAN, IMAGENET_STD
from components.semi_detr.semi_detr_transform import color_jitter, random_erase, to_unit_float


@lru_cache
def _imagenet_stats(device: torch.device) -> tuple[Tensor, Tensor]:
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    return mean, torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)


def normalize(images: Tensor) -> Tensor:
    """In place, float [0, 1] -> ImageNet normalized."""
    mean, std = _imagenet_stats(images.device)
    return images.sub_(mean).div_(std)


def weak_view(images: Tensor, normalized: bool = True) -> Tensor:
    """``normalized=False`` keeps [0, 1] for detectors that normalize inside the model (torchvision)."""
    images = to_unit_float(images)
    return normalize(images) if normalized else images


def strong_view(
    images: Tensor, flip_p: float = 0.5, gray_p: float = 0.2, normalized: bool = True
) -> tuple[Tensor, Tensor, Tensor]:
    """Returns the student images, the (B,) bool mask of mirrored ones and the (B, H, W) mask of erased pixels
    (in the unmirrored frame). ``normalized=False`` keeps [0, 1], see ``weak_view``."""
    img = color_jitter(to_unit_float(images))
    batch = img.shape[0]
    gray = torch.rand(batch, device=img.device) < gray_p
    img = torch.where(gray.view(-1, 1, 1, 1), img.mean(1, keepdim=True).expand_as(img), img)
    img, erased = random_erase(img, n=(1, 3), scale=(0.02, 0.1))
    flip = torch.rand(batch, device=img.device) < flip_p
    img = torch.where(flip.view(-1, 1, 1, 1), img.flip(-1), img)
    return (normalize(img) if normalized else img), flip, erased


def drop_erased_boxes(pseudo: Tensor, erased: Tensor, max_fraction: float = 0.7) -> Tensor:
    """Remove (N, 8) pseudo boxes with more than ``max_fraction`` of their pixels erased: the student cannot
    see them. Call before ``flip_pseudo_boxes``."""
    height, width = erased.shape[-2:]
    batch = pseudo[:, 0].long()
    center, size = pseudo[:, 1:3], pseudo[:, 3:5]
    scale = pseudo.new_tensor([width, height, width, height])
    x0, y0, x1, y1 = (torch.cat((center - size / 2, center + size / 2), 1).clamp(0, 1) * scale).round().long().unbind(1)
    integral = F.pad(erased.to(torch.int32).cumsum(1, dtype=torch.int32).cumsum(2, dtype=torch.int32), (1, 0, 1, 0))
    covered = integral[batch, y1, x1] - integral[batch, y0, x1] - integral[batch, y1, x0] + integral[batch, y0, x0]
    return pseudo[covered <= max_fraction * (x1 - x0) * (y1 - y0)]


def flip_pseudo_boxes(pseudo: Tensor, flip: Tensor) -> Tensor:
    """Mirror cx of the (N, 8) pseudo boxes whose image was mirrored."""
    mirrored = flip[pseudo[:, 0].long()]
    out = pseudo.clone()
    out[:, 1] = torch.where(mirrored, 1.0 - pseudo[:, 1], pseudo[:, 1])
    return out
