"""Teacher predictions -> pseudo boxes (the NMS step in front of the Pseudo Label Assigner).

``components.detection.yolo.decode_predictions`` returns only the product score, on the CPU; the assigner also needs the
objectness of every kept box, and the loss wants the result on the device.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torchvision.ops import nms

from components.detection.yolo import _decode_scale, _reshape_yolo_prediction


@torch.no_grad()
def generate_pseudo_labels(
    predictions: tuple[Tensor, ...],
    num_classes: int,
    score_threshold: float,
    iou_threshold: float,
    max_det: int = 100,
    pre_nms_top_k: int = 1000,
    min_size: float = 2e-3,
    nms_on_cpu: bool = False,
) -> Tensor:
    """Raw head outputs of the three scales -> (N, 8) pseudo boxes (see ``efficient_teacher_defs``).

    Only boxes with ``score > score_threshold`` and sides above ``min_size`` (image fraction) are kept.
    """
    boxes, objectness, class_prob = [], [], []
    for prediction in predictions:
        raw = _reshape_yolo_prediction(prediction, num_classes)[:, 0].float()
        batch_size = raw.shape[0]
        boxes.append(_decode_scale(raw).reshape(batch_size, -1, 4))
        objectness.append(raw[..., 4].sigmoid().reshape(batch_size, -1))
        class_prob.append(raw[..., 5:].sigmoid().reshape(batch_size, -1, num_classes))
    boxes = torch.cat(boxes, 1).clamp(0, 1)
    objectness = torch.cat(objectness, 1)
    best_prob, labels = torch.cat(class_prob, 1).max(-1)
    scores = objectness * best_prob

    batch_size = scores.shape[0]
    top_scores, top_index = scores.topk(min(pre_nms_top_k, scores.shape[1]), dim=1)
    top_boxes = boxes.gather(1, top_index.unsqueeze(-1).expand(-1, -1, 4))
    top_labels = labels.gather(1, top_index).float()
    top_objectness = objectness.gather(1, top_index)

    keep = (top_scores > score_threshold) & (top_boxes[..., 2:] - top_boxes[..., :2] > min_size).all(-1)
    image_index = torch.arange(batch_size, device=keep.device, dtype=top_boxes.dtype).view(-1, 1)
    rows = torch.cat(
        (
            image_index.expand_as(top_scores).unsqueeze(-1),
            top_boxes,
            torch.stack((top_labels, top_scores, top_objectness), -1),
        ),
        dim=-1,
    )[keep]  # (M, 8), boxes still xyxy: the only transfer of the whole batch
    if nms_on_cpu:
        rows = rows.cpu()

    # one NMS call for all images and classes: boxes of different classes / images are shifted apart
    offset = rows[:, [5, 0]].repeat(1, 2) * 2.0
    kept = nms(rows[:, 1:5] + offset, rows[:, 6], iou_threshold)  # sorted by score
    image = rows[kept, 0].long()
    order = image.argsort(stable=True)  # by image, then by score
    image = image[order]
    rank = torch.arange(image.numel(), device=image.device) - torch.searchsorted(image, image)
    rows = rows[kept[order][rank < max_det]].to(predictions[0].device)

    x1, y1, x2, y2 = rows[:, 1:5].unbind(-1)
    cxcywh = torch.stack(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), -1)
    return torch.cat((rows[:, :1], cxcywh, rows[:, 5:]), dim=-1)
