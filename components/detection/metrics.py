"""Detection metrics."""

from __future__ import annotations

import numpy as np
import torch


def average_precision(detections, ground_truths, num_classes=80):
    """COCO-style AP (101-point interpolation) averaged over IoU 0.50:0.05:0.95, and AP50.

    Args:
        detections: per image ``(boxes (n, 4), scores (n,), labels (n,))`` as returned by ``decode_predictions``
        ground_truths: per image ``(boxes (m, 4), labels (m,))`` (xyxy, same normalization as the detections)
        num_classes: number of classes

    Returns:
        dict with "ap50" and "ap" (mean over the classes that have ground truth)

    Matching is greedy per class in descending score order, as before, but done once per image for all classes
    (IoU of other classes is masked) and for all ten thresholds at once; detections without any same-class
    ground truth above IoU 0.5 never enter the Python loop.
    """
    thresholds = np.arange(0.5, 0.951, 0.05)
    num_thresholds = len(thresholds)
    threshold_range = np.arange(num_thresholds)
    recall_grid = np.linspace(0.0, 1.0, 101)
    num_gt = np.zeros(num_classes, dtype=np.int64)
    all_scores, all_labels, all_tp = [], [], []

    for (det_boxes, det_scores, det_labels), (gt_boxes, gt_labels) in zip(detections, ground_truths):
        det_boxes, det_scores, det_labels = det_boxes.numpy(), det_scores.numpy(), det_labels.numpy()
        gt_boxes, gt_labels = gt_boxes.numpy(), gt_labels.numpy()
        gt_valid = (gt_labels >= 0) & (gt_labels < num_classes)
        num_gt += np.bincount(gt_labels[gt_valid], minlength=num_classes)
        if len(det_scores) == 0:
            continue
        order = np.argsort(-det_scores, kind="stable")
        det_boxes, det_scores, det_labels = det_boxes[order], det_scores[order], det_labels[order]
        tp = np.zeros((len(det_scores), num_thresholds), dtype=bool)
        if len(gt_labels):
            lt = np.maximum(det_boxes[:, None, :2], gt_boxes[None, :, :2])
            rb = np.minimum(det_boxes[:, None, 2:], gt_boxes[None, :, 2:])
            inter = np.clip(rb - lt, 0, None).prod(-1)
            area_d = np.clip(det_boxes[:, 2:] - det_boxes[:, :2], 0, None).prod(-1)
            area_g = np.clip(gt_boxes[:, 2:] - gt_boxes[:, :2], 0, None).prod(-1)
            ious = inter / np.maximum(area_d[:, None] + area_g[None, :] - inter, 1e-9)
            ious = np.where(det_labels[:, None] == gt_labels[None, :], ious, -1.0)
            matched = np.zeros((num_thresholds, len(gt_labels)), dtype=bool)
            for i in np.flatnonzero(ious.max(1) >= thresholds[0]):
                candidates = np.where(matched, -1.0, ious[i][None, :])  # (T, m)
                j = candidates.argmax(1)
                hit = candidates[threshold_range, j] >= thresholds
                matched[threshold_range[hit], j[hit]] = True
                tp[i] = hit
        all_scores.append(det_scores)
        all_labels.append(det_labels)
        all_tp.append(tp)

    has_gt = num_gt > 0
    if not has_gt.any():
        return {"ap50": 0.0, "ap": 0.0}
    ap = np.zeros((num_classes, num_thresholds))
    if all_scores:
        scores = np.concatenate(all_scores)
        labels = np.concatenate(all_labels)
        tps = np.concatenate(all_tp, 0)
        # group by class once (stable: keeps the image order within a class, as before)
        by_class = np.argsort(labels, kind="stable")
        bounds = np.searchsorted(labels[by_class], np.arange(num_classes + 1))
        for c in np.flatnonzero(has_gt):
            index = by_class[bounds[c] : bounds[c + 1]]
            if len(index) == 0:
                continue
            index = index[np.argsort(-scores[index], kind="stable")]
            tp = tps[index]
            cum_tp, cum_fp = np.cumsum(tp, 0), np.cumsum(~tp, 0)
            recall = cum_tp / num_gt[c]
            precision = cum_tp / np.maximum(cum_tp + cum_fp, 1)
            for t_index in range(num_thresholds):
                envelope = np.maximum.accumulate(precision[::-1, t_index])[::-1]
                idx = np.searchsorted(recall[:, t_index], recall_grid, side="left")
                ap[c, t_index] = np.where(idx < len(envelope), envelope[np.minimum(idx, len(envelope) - 1)], 0.0).mean()

    return {"ap50": float(ap[has_gt, 0].mean()), "ap": float(ap[has_gt].mean())}


def pairwise_iou(boxes_a, boxes_b):
    """
    Compute the Intersection over Union (IoU) between two sets of boxes.
    Args:
        boxes_a: Tensor of shape (N, 4) in [x1, y1, x2, y2] format
        boxes_b: Tensor of shape (M, 4) in [x1, y1, x2, y2] format
    Returns:
        iou: Tensor of shape (N, M) containing IoU values
    """
    top_left = torch.maximum(boxes_a[..., :2], boxes_b[..., :2])
    bottom_right = torch.minimum(boxes_a[..., 2:], boxes_b[..., 2:])
    intersection = (bottom_right - top_left).clamp(min=0)
    intersection_area = intersection[..., 0] * intersection[..., 1]

    area_a = (boxes_a[..., 2] - boxes_a[..., 0]).clamp(min=0) * (boxes_a[..., 3] - boxes_a[..., 1]).clamp(min=0)
    area_b = (boxes_b[..., 2] - boxes_b[..., 0]).clamp(min=0) * (boxes_b[..., 3] - boxes_b[..., 1]).clamp(min=0)
    union = area_a + area_b - intersection_area
    return intersection_area / union.clamp(min=1e-6)
