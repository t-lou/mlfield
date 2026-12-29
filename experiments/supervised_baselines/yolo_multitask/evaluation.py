"""COCO evaluation (pycocotools) of the multi-task YOLO: bbox, segm and keypoints AP."""

import contextlib
import io

import numpy as np
import torch
import torch.nn.functional as F
from components.detection.yolo import decode_predictions
from components.detection.yolo_multitask import NUM_KEYPOINTS, decode_keypoint_scale


def _encode_masks(logits, boxes, height: int, width: int, chunk: int = 20) -> list[dict]:
    """COCO RLEs at the original image size from mask logits (n, h, w) and normalized xyxy boxes (n, 4)."""
    from pycocotools import mask as mask_utils

    rles = []
    columns = torch.arange(width, device=logits.device) + 0.5
    rows = torch.arange(height, device=logits.device) + 0.5
    for start in range(0, len(logits), chunk):
        part = logits[start : start + chunk]
        box = boxes[start : start + chunk] * boxes.new_tensor([width, height, width, height])
        full = F.interpolate(part[None], size=(height, width), mode="bilinear", align_corners=False)[0]
        inside_x = (columns >= box[:, 0:1]) & (columns <= box[:, 2:3])
        inside_y = (rows >= box[:, 1:2]) & (rows <= box[:, 3:4])
        binary = (full > 0) & inside_y[:, :, None] & inside_x[:, None, :]  # logit 0 = probability 0.5
        array = np.asfortranarray(binary.permute(1, 2, 0).to(torch.uint8).cpu().numpy())
        rles.extend(mask_utils.encode(array))
    return rles


def _keypoint_entries(entries, labels, points, width: int, height: int, person_class: int) -> list[dict]:
    """Result entries of the person detections, with keypoints in pixels and visibility probabilities."""
    points = points.cpu()
    points[..., 0] *= width
    points[..., 1] *= height
    points[..., 2] = points[..., 2].sigmoid()
    return [
        {**entry, "keypoints": point}
        for entry, label, point in zip(entries, labels.tolist(), points.reshape(-1, NUM_KEYPOINTS * 3).tolist())
        if label == person_class
    ]


def coco_results(outputs, image_ids, image_sizes, category_ids, num_classes, person_class=0, nms_on_cpu=False):
    """COCO result entries of one batch: ``{"bbox": [...], "segm": [...], "keypoints": [...]}``.

    ``image_sizes`` are the original (height, width) per image. Boxes and masks are reported for every class,
    keypoints for person detections only.
    """
    results = {"bbox": [], "segm": [], "keypoints": []}
    detections = decode_predictions(outputs["det"], num_classes=num_classes, nms_on_cpu=nms_on_cpu, return_indices=True)
    device = outputs["det"][0].device
    coefficients = keypoints = None
    if "coef" in outputs:  # (B, cells, P), same cell order as the decoded boxes
        coefficients = torch.cat([m.float().flatten(2) for m in outputs["coef"]], 2).transpose(1, 2)
    if "kpt" in outputs:  # (B, cells, 17, 3)
        keypoints = torch.cat([decode_keypoint_scale(m.float()).flatten(1, 2) for m in outputs["kpt"]], 1)

    for batch_index, (boxes, scores, labels, cells) in enumerate(detections):
        if len(scores) == 0:
            continue
        image_id, (height, width) = image_ids[batch_index], image_sizes[batch_index]
        scale = boxes.new_tensor([width, height, width, height])
        xyxy = (boxes.clamp(0, 1) * scale).tolist()
        entries = [
            {"image_id": image_id, "category_id": category_ids[label], "score": score}
            for label, score in zip(labels.tolist(), scores.tolist())
        ]
        for entry, (x1, y1, x2, y2) in zip(entries, xyxy):
            results["bbox"].append({**entry, "bbox": [x1, y1, x2 - x1, y2 - y1]})
        cells = cells.to(device)
        if coefficients is not None:
            proto = outputs["proto"][batch_index].float()
            logits = (coefficients[batch_index, cells] @ proto.flatten(1)).view(-1, *proto.shape[-2:])
            for entry, rle in zip(entries, _encode_masks(logits, boxes.to(device), height, width)):
                results["segm"].append({**entry, "segmentation": rle})
        if keypoints is not None:
            results["keypoints"] += _keypoint_entries(
                entries, labels, keypoints[batch_index, cells], width, height, person_class
            )
    return results


def coco_ap(ground_truth, results: list[dict], iou_type: str, image_ids: list[int]) -> dict[str, float]:
    """AP@[.50:.95] and AP50 of COCOeval, restricted to ``image_ids``."""
    from pycocotools.cocoeval import COCOeval

    if not results:
        return {"ap": 0.0, "ap50": 0.0}
    with contextlib.redirect_stdout(io.StringIO()):
        evaluation = COCOeval(ground_truth, ground_truth.loadRes(results), iou_type)
        evaluation.params.imgIds = sorted(image_ids)
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()
    # -1 means there was no ground truth at all
    return {"ap": max(float(evaluation.stats[0]), 0.0), "ap50": max(float(evaluation.stats[1]), 0.0)}
