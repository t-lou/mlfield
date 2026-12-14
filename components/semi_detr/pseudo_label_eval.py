"""Compare pseudo labels with ground-truth annotations.

Predictions are matched greedily in descending score order (as COCO does): each takes the unmatched
ground-truth box of its class with the highest IoU >= ``iou_thr``. Matching in score order means the
result for a higher score threshold is a prefix of the result for a lower one, so one pass gives the
whole threshold sweep. Predictions on a crowd region of their class are ignored, not counted as wrong.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SIZES = ("small", "medium", "large")  # COCO area ranges: < 32^2, < 96^2, rest
ERRORS = ("duplicate", "wrong_class", "poor_localization", "background")
TP, IGNORED = -1, -2  # record kinds; values >= 0 index ERRORS


def box_overlaps(boxes: np.ndarray, others: np.ndarray, over_first_area: bool = False) -> np.ndarray:
    """[N,M] IoU of XYXY boxes, or intersection over the first box's area (for crowd regions)."""
    top_left = np.maximum(boxes[:, None, :2], others[None, :, :2])
    bottom_right = np.minimum(boxes[:, None, 2:], others[None, :, 2:])
    inter = np.clip(bottom_right - top_left, 0, None).prod(-1)
    area = np.clip(boxes[:, 2:] - boxes[:, :2], 0, None).prod(-1)[:, None]
    if over_first_area:
        union = np.broadcast_to(area, inter.shape)
    else:
        union = area + np.clip(others[:, 2:] - others[:, :2], 0, None).prod(-1)[None] - inter
    return inter / np.maximum(union, 1e-9)


def size_bucket(area: np.ndarray) -> np.ndarray:
    return np.digitize(area, (32**2, 96**2))


@dataclass
class ImageMatch:
    kind: np.ndarray  # per prediction: TP, IGNORED or an index into ERRORS
    iou: np.ndarray  # per prediction: IoU with its match (0 unless TP)
    gt_index: np.ndarray  # per prediction: matched ground truth (-1 unless TP)


def match_image(
    boxes: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    gt_boxes: np.ndarray,
    gt_labels: np.ndarray,
    gt_crowd: np.ndarray,
    iou_thr: float,
) -> ImageMatch:
    """Boxes are XYXY in the same frame."""
    n = len(boxes)
    kind = np.full(n, ERRORS.index("background"))
    iou_of_match = np.zeros(n)
    gt_index = np.full(n, -1)
    if not n or not len(gt_boxes):
        return ImageMatch(kind, iou_of_match, gt_index)
    iou = box_overlaps(boxes, gt_boxes)
    inside = box_overlaps(boxes, gt_boxes, over_first_area=True)
    taken = np.zeros(len(gt_boxes), dtype=bool)
    for p in np.argsort(-scores, kind="stable"):
        same = (gt_labels == labels[p]) & ~gt_crowd
        free = np.where(same & ~taken, iou[p], -1.0)
        best = int(free.argmax())
        if free[best] >= iou_thr:
            taken[best] = True
            kind[p], iou_of_match[p], gt_index[p] = TP, iou[p, best], best
        elif np.any((gt_labels == labels[p]) & gt_crowd & (inside[p] >= iou_thr)):
            kind[p] = IGNORED
        else:
            best_same = iou[p][same].max(initial=0.0)
            best_other = iou[p][(gt_labels != labels[p]) & ~gt_crowd].max(initial=0.0)
            if best_same >= iou_thr:
                error = "duplicate"
            elif best_other >= iou_thr:
                error = "wrong_class"
            elif best_same >= 0.1:
                error = "poor_localization"
            else:
                error = "background"
            kind[p] = ERRORS.index(error)
    return ImageMatch(kind, iou_of_match, gt_index)


@dataclass
class PseudoLabelMetrics:
    num_classes: int
    iou_thr: float = 0.5
    images: int = 0
    gt_count: np.ndarray = field(init=False)  # [class, size]
    _records: list = field(default_factory=list)  # (score, label, kind, iou, matched gt size)

    def __post_init__(self):
        self.gt_count = np.zeros((self.num_classes, len(SIZES)), dtype=np.int64)

    def update(self, boxes, labels, scores, gt_boxes, gt_labels, gt_crowd, gt_area) -> ImageMatch:
        """Add one image. ``gt_area`` is the annotation (segmentation) area, which defines the size bucket."""
        match = match_image(boxes, labels, scores, gt_boxes, gt_labels, gt_crowd, self.iou_thr)
        sizes = size_bucket(gt_area)
        np.add.at(self.gt_count, (gt_labels[~gt_crowd], sizes[~gt_crowd]), 1)
        matched_size = np.full(len(boxes), -1)
        hit = match.gt_index >= 0
        matched_size[hit] = sizes[match.gt_index[hit]]
        self._records.append((scores, labels, match.kind, match.iou, matched_size))
        self.images += 1
        return match

    def _columns(self):
        if not self._records:
            return tuple(np.zeros(0) for _ in range(5))
        return tuple(np.concatenate(column) for column in zip(*self._records))

    @staticmethod
    def _ratio(a, b):
        return float(a) / float(b) if b else None

    def at(self, score_thr: float) -> dict:
        """Metrics of the pseudo labels with ``score > score_thr``."""
        scores, _, kind, iou, size = self._columns()
        keep = scores > score_thr
        tp = keep & (kind == TP)
        n_tp, n_fp, n_gt = int(tp.sum()), int((keep & (kind >= 0)).sum()), int(self.gt_count.sum())
        precision, recall = self._ratio(n_tp, n_tp + n_fp), self._ratio(n_tp, n_gt)
        return {
            "score_thr": score_thr,
            "pseudo_per_img": self._ratio(keep.sum(), self.images),
            "gt_per_img": self._ratio(n_gt, self.images),
            "tp": n_tp,
            "fp": n_fp,
            "fn": n_gt - n_tp,
            "precision": precision,
            "recall": recall,
            "f1": self._ratio(2 * n_tp, 2 * n_tp + n_fp + (n_gt - n_tp)),
            "mean_tp_iou": float(iou[tp].mean()) if n_tp else None,
            "recall_by_size": {
                name: self._ratio((size[tp] == i).sum(), self.gt_count[:, i].sum()) for i, name in enumerate(SIZES)
            },
            "errors": {name: int((keep & (kind == i)).sum()) for i, name in enumerate(ERRORS)},
        }

    def per_class(self, score_thr: float) -> list[dict]:
        scores, labels, kind, _, _ = self._columns()
        keep = scores > score_thr
        labels = labels.astype(np.int64)
        tp = np.bincount(labels[keep & (kind == TP)], minlength=self.num_classes)
        fp = np.bincount(labels[keep & (kind >= 0)], minlength=self.num_classes)
        gt = self.gt_count.sum(1)
        return [
            {
                "class_index": c,
                "gt": int(gt[c]),
                "pseudo": int(tp[c] + fp[c]),
                "tp": int(tp[c]),
                "precision": self._ratio(tp[c], tp[c] + fp[c]),
                "recall": self._ratio(tp[c], gt[c]),
            }
            for c in range(self.num_classes)
        ]
