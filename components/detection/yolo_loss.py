"""YOLO target assignment and detection losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from components.augmentation.cnn_augmentations import xywh_to_xyxy
from components.detection.yolo import (
    _decode_scale,
    _reshape_yolo_prediction,
)
from components.efficient_teacher.losses import ciou_loss


def _build_dense_targets(predictions, targets, num_classes, device):
    """Create dense objectness, box, and class targets for each detection scale.

    Vectorized (no per-box Python loop, no GPU syncs) with the same assignment rules as before:
    boxes are assigned to a scale by their relative area (< 0.02, < 0.08, larger), to the cell that
    contains their center and to anchor 0; if several boxes fall into one cell the last one defines
    the box target and all their classes are set.
    """
    flat = _flatten_targets(targets, device)
    has_targets = flat is not None
    if has_targets:
        all_targets, all_batch_ids = flat
        num_targets = all_targets.shape[0]
        order = torch.arange(num_targets, device=device)
        area = all_targets[:, 2] * all_targets[:, 3]
        class_ids = all_targets[:, 4].long()
        class_ok = (class_ids >= 0) & (class_ids < num_classes)
        class_cols = torch.where(class_ok, class_ids, torch.full_like(class_ids, num_classes))  # num_classes = trash

    target_maps = []
    for scale_index, prediction in enumerate(predictions):
        batch_size, channels, height, width = prediction.shape
        num_anchors = channels // (num_classes + 5)
        objectness_target = torch.zeros((batch_size, num_anchors, height, width), device=device)
        box_target = torch.zeros((batch_size, num_anchors, height, width, 4), device=device)
        class_target = torch.zeros((batch_size, num_anchors, height, width, num_classes), device=device)
        positive_mask = torch.zeros((batch_size, num_anchors, height, width), dtype=torch.bool, device=device)

        if has_targets:
            if scale_index == 0:
                in_scale = area < 0.02
            elif scale_index == 1:
                in_scale = (area >= 0.02) & (area < 0.08)
            else:
                in_scale = area >= 0.08

            grid_x = (all_targets[:, 0] * width).long().clamp(0, width - 1)
            grid_y = (all_targets[:, 1] * height).long().clamp(0, height - 1)
            num_cells = batch_size * height * width
            # boxes of another scale go to an extra "trash" cell, which is dropped again below
            cell = torch.where(in_scale, (all_batch_ids * height + grid_y) * width + grid_x, num_cells)

            winner = torch.full((num_cells + 1,), -1, dtype=torch.long, device=device)
            winner.scatter_reduce_(0, cell, order, reduce="amax", include_self=True)  # last box of a cell
            has_box = winner >= 0
            box_cells = torch.where(
                has_box.unsqueeze(-1), all_targets[winner.clamp(min=0), :4], torch.zeros((), device=device)
            )
            class_cells = torch.zeros((num_cells + 1, num_classes + 1), device=device)
            class_cells[cell, class_cols] = 1.0

            objectness_target[:, 0] = has_box[:num_cells].float().view(batch_size, height, width)
            box_target[:, 0] = box_cells[:num_cells].view(batch_size, height, width, 4)
            class_target[:, 0] = class_cells[:num_cells, :num_classes].view(batch_size, height, width, num_classes)
            positive_mask[:, 0] = has_box[:num_cells].view(batch_size, height, width)

        target_maps.append((objectness_target, box_target, class_target, positive_mask))

    return target_maps


def _compute_legacy_loss(predictions, targets, num_classes=80, device="cuda"):
    """
    Compute a practical YOLO-style detection loss for the simplified head (the loss up to v1, ``loss_type="legacy"``).

    The loss combines:
    - objectness BCE over every cell
    - box regression on positive assignments
    - class BCE on positive assignments

    Computed without host syncs: positives are handled with masks instead of boolean indexing.
    Only anchor 0 is ever assigned (see ``_build_dense_targets``), so box / class terms look at it only.
    """
    predicted_maps = [_reshape_yolo_prediction(prediction, num_classes) for prediction in predictions]
    target_maps = _build_dense_targets(predictions, targets, num_classes, device)

    objectness_loss = torch.zeros((), device=device)
    box_loss = torch.zeros((), device=device)
    class_loss = torch.zeros((), device=device)
    positive_count = torch.zeros((), device=device)

    for prediction, (objectness_target, box_target, class_target, positive_mask) in zip(predicted_maps, target_maps):
        objectness_loss = objectness_loss + F.binary_cross_entropy_with_logits(
            prediction[..., 4], objectness_target, reduction="mean"
        )

        weight = positive_mask[:, 0].to(prediction.dtype)  # (B, H, W)
        box_error = F.smooth_l1_loss(torch.sigmoid(prediction[:, 0, ..., :4]), box_target[:, 0], reduction="none")
        box_loss = box_loss + (box_error.sum(-1) * weight).sum()
        class_error = F.binary_cross_entropy_with_logits(
            prediction[:, 0, ..., 5:], class_target[:, 0], reduction="none"
        )
        class_loss = class_loss + (class_error.sum(-1) * weight).sum()
        positive_count = positive_count + weight.sum()

    # without positives box_loss and class_loss are exactly 0, so only the objectness loss remains
    positive_count = positive_count.clamp(min=1.0)
    return objectness_loss + 5.0 * box_loss / positive_count + class_loss / positive_count


_LOSS_GAINS = {"box": 7.5, "obj": 1.0, "cls": 0.5}  # YOLOv8-style gains, all terms normalized by #positives


def _paired_iou(boxes_a, boxes_b):
    """Element-wise IoU of two (..., 4) xyxy tensors."""
    top_left = torch.maximum(boxes_a[..., :2], boxes_b[..., :2])
    bottom_right = torch.minimum(boxes_a[..., 2:], boxes_b[..., 2:])
    inter = (bottom_right - top_left).clamp(min=0).prod(-1)
    area_a = (boxes_a[..., 2:] - boxes_a[..., :2]).clamp(min=0).prod(-1)
    area_b = (boxes_b[..., 2:] - boxes_b[..., :2]).clamp(min=0).prod(-1)
    return inter / (area_a + area_b - inter).clamp(min=1e-9)


def _flatten_targets(targets, device):
    """(all_targets (N, 5), batch_ids (N,)) on ``device``, or None if there are no targets.

    ``targets`` is either a list of per-image (n_i, 5) tensors or the pre-flattened (N, 6) tensor
    ``[batch_index, x, y, w, h, class]`` produced by ``collate_coco_detection`` (cheaper: one pinned,
    non-blocking copy instead of a Python loop and a blocking copy per step).
    """
    if isinstance(targets, torch.Tensor):
        if targets.numel() == 0:
            return None
        targets = targets.to(device, non_blocking=True).float()
        return targets[:, 1:6], targets[:, 0].long()
    parts, batch_ids = [], []
    for batch_index, batch_targets in enumerate(targets):
        if batch_targets.numel() == 0:
            continue
        parts.append(batch_targets.reshape(-1, 5).float())
        batch_ids.append(torch.full((parts[-1].shape[0],), batch_index, dtype=torch.long))
    if not parts:
        return None
    return torch.cat(parts).to(device), torch.cat(batch_ids).to(device)


def assign_cells(all_targets, batch_ids, scale_index, batch_size, height, width):
    """Positive cells of one scale: index of the assigned target per cell, -1 where there is none (B, H, W).

    A box goes to the scale of its relative area (< 0.02, < 0.08, larger), to the cell of its centre and to the
    two neighbouring cells on the side the centre lies on (YOLOv5 style), which triples the positives.
    If several boxes claim a cell, a centre claim beats a neighbour claim (so that a neighbour cannot take a
    small object's only remaining cell); among equal claims the last box wins. No host sync, no Python loop.
    """
    device = all_targets.device
    num_targets = all_targets.shape[0]
    area = all_targets[:, 2] * all_targets[:, 3]
    if scale_index == 0:
        in_scale = area < 0.02
    elif scale_index == 1:
        in_scale = (area >= 0.02) & (area < 0.08)
    else:
        in_scale = area >= 0.08

    pos_x = all_targets[:, 0].clamp(0, 1 - 1e-6) * width
    pos_y = all_targets[:, 1].clamp(0, 1 - 1e-6) * height
    grid_x, grid_y = pos_x.floor().long(), pos_y.floor().long()
    near_x = grid_x + torch.where(pos_x - grid_x >= 0.5, 1, -1)
    near_y = grid_y + torch.where(pos_y - grid_y >= 0.5, 1, -1)
    cand_x = torch.cat([grid_x, near_x, grid_x])
    cand_y = torch.cat([grid_y, grid_y, near_y])
    valid = (cand_x >= 0) & (cand_x < width) & (cand_y >= 0) & (cand_y < height) & in_scale.repeat(3)

    num_cells = batch_size * height * width
    cell = torch.where(valid, (batch_ids.repeat(3) * height + cand_y) * width + cand_x, num_cells)  # trash cell
    order = torch.arange(num_targets, device=device).repeat(3)
    order[:num_targets] += num_targets  # centre claims rank above all neighbour claims
    winner = torch.full((num_cells + 1,), -1, dtype=torch.long, device=device)
    winner.scatter_reduce_(0, cell, order, reduce="amax", include_self=True)
    winner = torch.where(winner >= 0, winner % max(num_targets, 1), winner)
    return winner[:num_cells].view(batch_size, height, width)


def _compute_v2_loss(predictions, targets, num_classes, device):
    """Anchor-free detection loss, everything normalized by the number of positive cells.

    - box: CIoU between the decoded box and the target box (positives)
    - objectness: BCE over all cells, target = IoU of the decoded box for positives (so that the score ranks
      well-localized boxes first) and 0 elsewhere
    - class: BCE over the classes of the positive cells
    Computed in float32, without host syncs.
    """
    raws = [_reshape_yolo_prediction(p, num_classes)[:, 0].float() for p in predictions]
    flat = _flatten_targets(targets, device)

    box_sum = torch.zeros((), device=device)
    obj_sum = torch.zeros((), device=device)
    cls_sum = torch.zeros((), device=device)
    num_positive = torch.zeros((), device=device)

    for scale_index, raw in enumerate(raws):
        batch_size, height, width, _ = raw.shape
        if flat is None:
            obj_sum = obj_sum + F.binary_cross_entropy_with_logits(
                raw[..., 4], torch.zeros_like(raw[..., 4]), reduction="sum"
            )
            continue
        all_targets, batch_ids = flat
        winner = assign_cells(all_targets, batch_ids, scale_index, batch_size, height, width)
        positive = (winner >= 0).float()
        target = all_targets[winner.clamp(min=0)]  # (B, H, W, 5), meaningful where positive
        target_boxes = xywh_to_xyxy(target[..., :4])

        boxes = _decode_scale(raw)
        iou = _paired_iou(boxes.detach(), target_boxes).clamp(min=0)
        # box_loss = complete_box_iou_loss(boxes.reshape(-1, 4), target_boxes.reshape(-1, 4), reduction="none")
        box_loss = ciou_loss(boxes.reshape(-1, 4), target_boxes.reshape(-1, 4))
        box_sum = box_sum + (box_loss.view(batch_size, height, width) * positive).sum()

        obj_sum = obj_sum + F.binary_cross_entropy_with_logits(raw[..., 4], iou * positive, reduction="sum")

        class_ids = target[..., 4].long()
        class_ids = torch.where((class_ids >= 0) & (class_ids < num_classes), class_ids, num_classes)  # extra column
        # BCE with a one-hot target, summed over the classes: sum(softplus(logits)) - logit of the target class.
        # Same value and gradient as with a dense (B, H, W, C) target and error map, which are not needed this way.
        logits = raw[..., 5:]
        known = class_ids < num_classes
        target_logit = logits.gather(-1, class_ids.clamp(max=num_classes - 1).unsqueeze(-1)).squeeze(-1)
        class_error = F.softplus(logits).sum(-1) - torch.where(known, target_logit, 0.0)
        cls_sum = cls_sum + (class_error * positive).sum()
        num_positive = num_positive + positive.sum()

    scale = 1.0 / num_positive.clamp(min=1.0)
    return (_LOSS_GAINS["box"] * box_sum + _LOSS_GAINS["obj"] * obj_sum + _LOSS_GAINS["cls"] * cls_sum) * scale


def compute_yolo_loss(predictions, targets, num_classes=80, device="cuda", loss_type="v2"):
    """Detection loss; ``loss_type`` is "v2" (default, anchor free, CIoU) or "legacy" (the loss up to version 1)."""
    if loss_type == "legacy":
        return _compute_legacy_loss(predictions, targets, num_classes=num_classes, device=device)
    if loss_type == "v2":
        return _compute_v2_loss(predictions, targets, num_classes, device)
    raise ValueError(f"loss_type must be 'v2' or 'legacy', got {loss_type!r}")
