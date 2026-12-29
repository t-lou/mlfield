"""Faster R-CNN batching, optimizer and COCO-style evaluation."""

from __future__ import annotations

import torch

from components.augmentation.cnn_augmentations import gpu_color_jitter
from components.detection.fast_rcnn import (
    predict,
    to_torchvision_targets,
)
from components.detection.metrics import average_precision


def collate_detection_batch(batch):
    """uint8 images stacked, targets kept as a list of dicts (their box counts differ)."""
    images, targets, image_ids = zip(*batch)
    return torch.stack(images, dim=0), list(targets), list(image_ids)


def images_to_float(images: torch.Tensor, device: torch.device, color_jitter: bool = False) -> list[torch.Tensor]:
    """uint8 batch to a list of float images in [0, 1] (what the detector expects), optionally color-jittered.

    The photometric part of the augmentation runs here on the device: on the CPU workers the hue jitter alone costs
    tens of milliseconds per image.
    """
    batch = images.to(device, non_blocking=True).float().div_(255)
    return list(gpu_color_jitter(batch) if color_jitter else batch)


@torch.inference_mode()
def evaluate(model, loader, device, image_size: int, num_classes: int, max_batches: int = -1) -> dict[str, float]:
    """COCO-style AP / AP50 (fractions) on ``loader``; crowd regions are not part of the ground truth."""
    model.eval()
    detections, ground_truths = [], []
    for step, (images, targets, _) in enumerate(loader):
        if 0 <= max_batches <= step:
            break
        for boxes, scores, labels in predict(model, images_to_float(images, device)):
            detections.append((boxes.cpu() / image_size, scores.cpu(), labels.cpu()))
        for target in to_torchvision_targets(targets):
            ground_truths.append((target["boxes"] / image_size, target["labels"] - 1))
    return average_precision(detections, ground_truths, num_classes=num_classes)


def build_sgd_optimizer(model, learning_rate: float, momentum: float, weight_decay: float):
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [  # no weight decay on biases and normalization parameters
        {"params": [p for p in params if p.ndim > 1], "weight_decay": weight_decay},
        {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0.0},
    ]
    return torch.optim.SGD(groups, lr=learning_rate, momentum=momentum)
