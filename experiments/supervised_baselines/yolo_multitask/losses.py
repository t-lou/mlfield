"""Multi-task loss: the detection loss of the single-task YOLO plus instance-mask and keypoint terms.

Positive cells are the ones of the detection loss (``_assign_cells``), so all tasks supervise the same cells.
Targets are the flat batch dict of ``collate_multitask``: ``boxes`` (N, 6) [batch, cx, cy, w, h, class], and
for the enabled tasks ``iscrowd`` (N,), ``masks`` (N, h, w), ``keypoints`` (N, 17, 3), all normalized.
"""

import torch
import torch.nn.functional as F
from components.augmentation.cnn_augmentations import xywh_to_xyxy
from components.cnn.yolo_multitask import NUM_KEYPOINTS, decode_keypoint_scale
from experiments.supervised_baselines.yolo.yolo import _assign_cells, compute_yolo_loss

# COCO OKS constants (pycocotools), one per keypoint
OKS_SIGMAS = (
    0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072,
    0.062, 0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089,
)  # fmt: skip


def _positives(det_maps, targets):
    """(scale, image index, row, column, target index) of all positive cells."""
    boxes = targets["boxes"]
    result = []
    for scale, prediction in enumerate(det_maps):
        height, width = prediction.shape[-2:]
        winner = _assign_cells(boxes[:, 1:6], boxes[:, 0].long(), scale, prediction.shape[0], height, width)
        image, row, column = torch.nonzero(winner >= 0, as_tuple=True)
        result.append((scale, image, row, column, winner[image, row, column]))
    return result


def _gather(maps, positives, valid):
    """Per-cell vectors (P, C) of the positive cells whose target is valid, with their image and target index."""
    vectors, images, indices, cells = [], [], [], []
    for scale, image, row, column, target in positives:
        keep = valid[target]
        image, row, column, target = image[keep], row[keep], column[keep], target[keep]
        vectors.append(maps[scale][image, :, row, column])
        images.append(image)
        indices.append(target)
        cells.append((torch.full_like(row, scale), row, column))
    return torch.cat(vectors), torch.cat(images), torch.cat(indices), [torch.cat(c) for c in zip(*cells)]


def mask_loss(proto, coef_maps, targets, positives, max_positives: int = 1024):
    """BCE between assembled and target masks inside the ground-truth box, averaged per instance.

    Crowd regions and instances whose mask is empty at prototype resolution are ignored. At most
    ``max_positives`` cells (evenly spaced) are used, which bounds the memory of crowded batches.
    """
    boxes, masks = targets["boxes"], targets["masks"]
    valid = ~targets["iscrowd"] & masks.flatten(1).any(1).bool()
    coefficients, images, indices, _ = _gather(coef_maps, positives, valid)
    if len(indices) > max_positives:
        pick = torch.linspace(0, len(indices) - 1, max_positives, device=indices.device).long()
        coefficients, images, indices = coefficients[pick], images[pick], indices[pick]
    total = proto.sum() * 0 + coefficients.sum() * 0  # keeps the heads in the graph without positives
    if len(indices) == 0:
        return total

    height, width = proto.shape[-2:]
    if masks.shape[-2:] != (height, width):
        raise ValueError(f"Target masks are {tuple(masks.shape[-2:])}, prototypes {(height, width)}")
    xyxy = xywh_to_xyxy(boxes[:, 1:5])
    columns = torch.arange(width, device=proto.device)
    rows = torch.arange(height, device=proto.device)
    for image in torch.unique(images).tolist():
        of_image = images == image
        index = indices[of_image]
        logits = (coefficients[of_image] @ proto[image].flatten(1)).view(-1, height, width)
        box = xyxy[index]
        inside_x = (columns >= (box[:, 0:1] * width).floor()) & (columns < (box[:, 2:3] * width).ceil())
        inside_y = (rows >= (box[:, 1:2] * height).floor()) & (rows < (box[:, 3:4] * height).ceil())
        crop = (inside_y[:, :, None] & inside_x[:, None, :]).float()
        error = F.binary_cross_entropy_with_logits(logits, masks[index].float(), reduction="none")
        total = total + ((error * crop).sum((1, 2)) / crop.sum((1, 2)).clamp(min=1)).sum()
    return total / len(indices)


def pose_loss(kpt_maps, targets, positives, person_class: int):
    """(location, visibility) losses over positive cells of person instances with annotated keypoints.

    Location: ``log(1 + e)`` with the OKS exponent ``e`` (box area as object scale), over annotated keypoints.
    The logarithm instead of ``1 - exp(-e)`` keeps a gradient for predictions that are still far away.
    """
    boxes, keypoints = targets["boxes"], targets["keypoints"]
    annotated = keypoints[..., 2] > 0
    valid = (boxes[:, 5].long() == person_class) & annotated.any(1) & ~targets["iscrowd"]
    decoded = [decode_keypoint_scale(m).flatten(3).permute(0, 3, 1, 2) for m in kpt_maps]  # (B, 51, H, W)
    predicted, _, indices, _ = _gather(decoded, positives, valid)
    if len(indices) == 0:
        zero = sum(m.sum() for m in kpt_maps) * 0
        return zero, zero
    predicted = predicted.view(-1, NUM_KEYPOINTS, 3)
    target, visible = keypoints[indices], annotated[indices].float()
    area = (boxes[indices, 3] * boxes[indices, 4]).clamp(min=1e-6)
    sigmas = predicted.new_tensor(OKS_SIGMAS)
    squared = (predicted[..., :2] - target[..., :2]).pow(2).sum(-1)
    exponent = squared / (2 * area[:, None] * (2 * sigmas) ** 2)
    location = (torch.log1p(exponent) * visible).sum(1) / visible.sum(1)
    visibility = F.binary_cross_entropy_with_logits(predicted[..., 2], visible)
    return location.mean(), visibility


def multitask_loss(outputs, targets, num_classes, tasks, person_class: int = 0) -> dict[str, torch.Tensor]:
    """Unweighted loss per term: "det", and "mask" / "kpt" + "kpt_vis" for the enabled tasks.

    Crowd regions are dropped for every term, so "det" equals the single-task loss.
    """
    crowd = targets.get("iscrowd")
    if crowd is not None and crowd.any():
        targets = {key: value[~crowd] for key, value in targets.items()}
    device = outputs["det"][0].device
    losses = {"det": compute_yolo_loss(outputs["det"], targets["boxes"], num_classes=num_classes, device=device)}
    if len(tasks) > 1:
        positives = _positives(outputs["det"], targets)
        if "seg" in tasks:
            losses["mask"] = mask_loss(outputs["proto"], outputs["coef"], targets, positives)
        if "pose" in tasks:
            losses["kpt"], losses["kpt_vis"] = pose_loss(outputs["kpt"], targets, positives, person_class)
    return losses
