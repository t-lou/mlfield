"""Unsupervised loss of the Pseudo Label Assigner (paper Eq. 4-6) for the anchor-free v2 head.

Per positive cell, by the score of its pseudo box:

- reliable (>= tau_high): class BCE, CIoU box loss, objectness target = IoU (as in the supervised v2 loss)
- uncertain (between):    objectness target = teacher objectness (soft), no class loss;
                          CIoU only if the teacher objectness exceeds ``obj_box_threshold``
- no pseudo box:          objectness target 0

Differences to the paper: the detector is anchor free (the paper's Dense Detector is anchor based), and images
without any pseudo box are left out of the objectness loss, so that an immature teacher cannot push the student
towards "background everywhere".

All terms are normalized by a cell count with a floor of ``MIN_CELLS_PER_IMAGE * B`` (one object, i.e. three cells,
per image), because early in SSOD a batch may hold hardly any reliable box.

Note: the in-house objectness is trained towards the IoU, so values above 0.99 should be rare and the default
``obj_box_threshold`` will hardly ever fire.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor

from components.detection.yolo import _decode_scale, _reshape_yolo_prediction

# (targets (N, 5) cxcywh+class, batch_ids, scale_index, batch_size, height, width) -> (B, H, W), -1 = no target
AssignCells = Callable[[Tensor, Tensor, int, int, int, int], Tensor]

LOSS_GAINS = {"box": 7.5, "obj": 1.0, "cls": 0.5}  # as in the supervised v2 loss
MIN_CELLS_PER_IMAGE = 3


def _cxcywh_to_xyxy(boxes: Tensor) -> Tensor:
    center, size = boxes[..., :2], boxes[..., 2:]
    return torch.cat((center - size / 2, center + size / 2), -1)


def _paired_iou(boxes_a: Tensor, boxes_b: Tensor) -> Tensor:
    """Element-wise IoU of two (..., 4) xyxy tensors."""
    top_left = torch.maximum(boxes_a[..., :2], boxes_b[..., :2])
    bottom_right = torch.minimum(boxes_a[..., 2:], boxes_b[..., 2:])
    inter = (bottom_right - top_left).clamp(min=0).prod(-1)
    area_a = (boxes_a[..., 2:] - boxes_a[..., :2]).clamp(min=0).prod(-1)
    area_b = (boxes_b[..., 2:] - boxes_b[..., :2]).clamp(min=0).prod(-1)
    return inter / (area_a + area_b - inter).clamp(min=1e-9)


def ciou_loss(boxes: Tensor, targets: Tensor, eps: float = 1e-7) -> Tensor:
    """``torchvision.ops.complete_box_iou_loss`` (no reduction) without its boolean-mask assignments, each of
    which syncs with the device."""
    x1, y1, x2, y2 = boxes.unbind(-1)
    tx1, ty1, tx2, ty2 = targets.unbind(-1)
    w, h, tw, th = x2 - x1, y2 - y1, tx2 - tx1, ty2 - ty1
    inter = (torch.minimum(x2, tx2) - torch.maximum(x1, tx1)).clamp(min=0) * (
        torch.minimum(y2, ty2) - torch.maximum(y1, ty1)
    ).clamp(min=0)
    iou = inter / (w * h + tw * th - inter + eps)
    diagonal = (torch.maximum(x2, tx2) - torch.minimum(x1, tx1)) ** 2 + (
        torch.maximum(y2, ty2) - torch.minimum(y1, ty1)
    ) ** 2
    distance = ((x1 + x2 - tx1 - tx2) / 2) ** 2 + ((y1 + y2 - ty1 - ty2) / 2) ** 2
    aspect = (4 / math.pi**2) * (torch.atan(tw / th) - torch.atan(w / h)) ** 2
    with torch.no_grad():
        alpha = aspect / (1 - iou + aspect + eps)
    return 1 - iou + distance / (diagonal + eps) + alpha * aspect


def unsupervised_loss(
    predictions: tuple[Tensor, ...],
    pseudo: Tensor,
    num_classes: int,
    assign_cells: AssignCells,
    tau_high: float,
    obj_box_threshold: float,
) -> dict[str, Tensor]:
    """``pseudo``: (N, 8) pseudo boxes with score > tau_low. Returns gain-weighted ``u_box/u_obj/u_cls``."""
    device = predictions[0].device
    raws = [_reshape_yolo_prediction(p, num_classes)[:, 0].float() for p in predictions]
    zero = sum(raw.sum() for raw in raws) * 0.0  # keeps the graph when there is nothing to learn from
    if pseudo.numel() == 0:
        return {"u_box": zero, "u_obj": zero, "u_cls": zero}

    # ascending score: when several boxes claim a cell the assigner keeps the last, i.e. the most confident one
    pseudo = pseudo[pseudo[:, 6].argsort()]
    batch_ids = pseudo[:, 0].long()
    targets = pseudo[:, 1:6]
    has_pseudo = torch.zeros(raws[0].shape[0], dtype=torch.bool, device=device)
    has_pseudo[batch_ids] = True

    # masks over all cells instead of boolean indexing, which would sync with the device several times per scale
    box_sum, obj_sum, cls_sum = zero, zero, zero
    num_reliable = torch.zeros((), device=device)
    num_regressed = torch.zeros((), device=device)
    num_assigned = torch.zeros((), device=device)
    for scale_index, raw in enumerate(raws):
        batch_size, height, width, _ = raw.shape
        winner = assign_cells(targets, batch_ids, scale_index, batch_size, height, width)
        positive = winner >= 0
        assigned = pseudo[winner.clamp(min=0)]  # (B, H, W, 8), ignored where not positive
        reliable = positive & (assigned[..., 6] >= tau_high)
        regress = positive & (reliable | (assigned[..., 7] > obj_box_threshold))

        boxes = _decode_scale(raw)
        target_boxes = _cxcywh_to_xyxy(assigned[..., 1:5])
        iou = _paired_iou(boxes.detach(), target_boxes)

        obj_target = torch.where(reliable, iou, assigned[..., 7] * positive)
        obj_error = F.binary_cross_entropy_with_logits(raw[..., 4], obj_target, reduction="none")
        obj_sum = obj_sum + (obj_error * has_pseudo.view(-1, 1, 1)).sum()

        box_sum = box_sum + (ciou_loss(boxes, target_boxes) * regress).sum()

        # scatter instead of one_hot, which checks the value range on the host
        class_target = torch.zeros_like(raw[..., 5:]).scatter_(-1, assigned[..., 5:6].long(), 1.0)
        cls_error = F.binary_cross_entropy_with_logits(raw[..., 5:], class_target, reduction="none")
        cls_sum = cls_sum + (cls_error.sum(-1) * reliable).sum()

        num_reliable = num_reliable + reliable.sum()
        num_regressed = num_regressed + regress.sum()
        num_assigned = num_assigned + positive.sum()

    floor = float(MIN_CELLS_PER_IMAGE * raws[0].shape[0])
    return {
        "u_box": LOSS_GAINS["box"] * box_sum / num_regressed.clamp(min=floor),
        "u_obj": LOSS_GAINS["obj"] * obj_sum / num_assigned.clamp(min=floor),
        "u_cls": LOSS_GAINS["cls"] * cls_sum / num_reliable.clamp(min=floor),
    }
