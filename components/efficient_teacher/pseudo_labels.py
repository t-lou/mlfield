"""Teacher predictions -> pseudo boxes (the NMS step in front of the Pseudo Label Assigner).

``components.cnn.yolo.decode_predictions`` returns only the product score, on the CPU; the assigner also needs the
objectness of every kept box, and the loss wants the result on the device.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torchvision.ops import batched_nms

from components.cnn.yolo import _decode_scale, _reshape_yolo_prediction


@torch.no_grad()
def generate_pseudo_labels(
    predictions: tuple[Tensor, ...],
    num_classes: int,
    score_threshold: float,
    iou_threshold: float,
    max_det: int = 100,
    pre_nms_top_k: int = 1000,
    min_size: float = 2e-3,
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

    top_scores, top_index = scores.topk(min(pre_nms_top_k, scores.shape[1]), dim=1)
    top_boxes = boxes.gather(1, top_index.unsqueeze(-1).expand(-1, -1, 4))
    top_labels = labels.gather(1, top_index)
    top_objectness = objectness.gather(1, top_index)

    rows = []
    for batch_index in range(top_scores.shape[0]):
        sides = top_boxes[batch_index][:, 2:] - top_boxes[batch_index][:, :2]
        keep = (top_scores[batch_index] > score_threshold) & (sides > min_size).all(-1)
        image_boxes = top_boxes[batch_index][keep]
        image_scores = top_scores[batch_index][keep]
        image_labels = top_labels[batch_index][keep]
        image_objectness = top_objectness[batch_index][keep]
        kept = batched_nms(image_boxes, image_scores, image_labels, iou_threshold)[:max_det]
        x1, y1, x2, y2 = image_boxes[kept].unbind(-1)
        rows.append(
            torch.stack(
                (
                    torch.full_like(x1, batch_index),
                    (x1 + x2) / 2,
                    (y1 + y2) / 2,
                    x2 - x1,
                    y2 - y1,
                    image_labels[kept].float(),
                    image_scores[kept],
                    image_objectness[kept],
                ),
                dim=-1,
            )
        )
    return torch.cat(rows)
