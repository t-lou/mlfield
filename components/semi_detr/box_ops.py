"""Box utilities (cxcywh normalized unless stated otherwise)."""

from __future__ import annotations

import torch
from torch import Tensor


def cxcywh_to_xyxy(b: Tensor) -> Tensor:
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)


def xyxy_to_cxcywh(b: Tensor) -> Tensor:
    x0, y0, x1, y1 = b.unbind(-1)
    return torch.stack([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0], -1)


def _giou(a: Tensor, b: Tensor) -> Tensor:
    """Broadcasting GIoU on xyxy boxes [..., 4]."""
    area_a = (a[..., 2:] - a[..., :2]).clamp(min=0).prod(-1)
    area_b = (b[..., 2:] - b[..., :2]).clamp(min=0).prod(-1)
    lt = torch.max(a[..., :2], b[..., :2])
    rb = torch.min(a[..., 2:], b[..., 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    union = area_a + area_b - inter
    iou = inter / union.clamp(min=1e-7)
    lt_c = torch.min(a[..., :2], b[..., :2])
    rb_c = torch.max(a[..., 2:], b[..., 2:])
    area_c = (rb_c - lt_c).clamp(min=0).prod(-1)
    return iou - (area_c - union) / area_c.clamp(min=1e-7)


def pairwise_giou(a_xyxy: Tensor, b_xyxy: Tensor) -> Tensor:
    """[N,4] x [M,4] -> [N,M]."""
    return _giou(a_xyxy[:, None], b_xyxy[None])


def paired_giou(a_xyxy: Tensor, b_xyxy: Tensor) -> Tensor:
    """[N,4] x [N,4] -> [N]."""
    return _giou(a_xyxy, b_xyxy)


def hflip_boxes(b: Tensor) -> Tensor:
    out = b.clone()
    out[..., 0] = 1.0 - out[..., 0]
    return out


def transfer_boxes(boxes: Tensor, src, dst) -> Tensor:
    """Map boxes from the frame of view ``src`` to view ``dst`` (ViewMeta). Extend with new geometry."""
    if src.hflip != dst.hflip:
        boxes = hflip_boxes(boxes)
    return boxes
