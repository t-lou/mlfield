"""COCO val AP with the same code as the supervised baselines, so the numbers compare with those baselines."""

from __future__ import annotations

import torch
from components.augmentation.cnn_augmentations import xywh_to_xyxy
from components.dataset.coco_like_detection_dataset import COCOLikeDetectionDataset, Mode
from components.detection.coco_batches import collate_coco_detection, split_flat_targets
from components.detection.fast_rcnn_training import collate_detection_batch
from components.detection.metrics import average_precision
from components.detection.yolo import decode_predictions
from components.efficient_teacher.augmentation import weak_view
from components.efficient_teacher.efficient_teacher_defs import EfficientTeacherConfig
from torch import nn
from torch.utils.data import DataLoader

from experiments.supervised_baselines.fast_rcnn import fast_rcnn


class APEvaluator:
    """YOLO."""

    def __init__(self, cfg: EfficientTeacherConfig):
        dataset = COCOLikeDetectionDataset(cfg.data_root, split="val", image_size=cfg.image_size, return_uint8=True)
        self.loader = DataLoader(
            dataset,
            batch_size=cfg.eval_batch_size,
            shuffle=False,
            collate_fn=collate_coco_detection,
            num_workers=max(0, min(cfg.num_workers, 8)),
            pin_memory=cfg.pin_memory,
        )
        self.num_classes = cfg.num_classes
        self.amp = cfg.amp
        self.nms_on_cpu = cfg.nms_on_cpu

    @torch.inference_mode()
    def __call__(self, net: nn.Module) -> dict[str, float]:
        device = next(net.parameters()).device
        detections, ground_truths = [], []
        for images, targets, _ in self.loader:
            images = weak_view(images.to(device, non_blocking=True))
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=self.amp):
                predictions, _ = net(images, with_teacher=False)
            detections.extend(decode_predictions(predictions, num_classes=self.num_classes, nms_on_cpu=self.nms_on_cpu))
            for image_targets in split_flat_targets(targets, images.shape[0]):
                ground_truths.append((xywh_to_xyxy(image_targets[:, :4]), image_targets[:, 4].long()))
        return average_precision(detections, ground_truths, num_classes=self.num_classes)


class RCNNEvaluator:
    """COCO val AP of a torchvision Faster R-CNN, with ``fast_rcnn.evaluate`` of the supervised baseline."""

    def __init__(self, cfg: EfficientTeacherConfig):
        cfg = cfg.resolved()
        dataset = COCOLikeDetectionDataset(
            cfg.data_root, split="val", image_size=cfg.image_size, mode=Mode.DETR, return_uint8=True
        )
        self.loader = DataLoader(
            dataset,
            batch_size=cfg.eval_batch_size,
            shuffle=False,
            collate_fn=collate_detection_batch,
            num_workers=max(0, min(cfg.num_workers, 8)),
            pin_memory=cfg.pin_memory,
        )
        self.cfg = cfg

    def __call__(self, net: nn.Module) -> dict[str, float]:
        device = next(net.parameters()).device
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=self.cfg.amp):
            return fast_rcnn.evaluate(net, self.loader, device, self.cfg.image_size, self.cfg.num_classes)
