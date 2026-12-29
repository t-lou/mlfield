"""Building blocks shared by the YOLO trainers."""

from __future__ import annotations

import json
import math
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

from components.augmentation.cnn_augmentations import gpu_color_jitter
from components.dataset.coco_like_detection_dataset import IMAGENET_MEAN, IMAGENET_STD
from components.detection.yolo import (
    YOLOArchConfig,
    YOLOVariant,
)


@dataclass(frozen=True)
class YOLOConfig:
    """Configuration for YOLO training with flexible architecture."""

    # Architecture
    arch: YOLOArchConfig = YOLOArchConfig(variant=YOLOVariant.S)

    # Training
    image_size: int = 640  # Input image size
    batch_size: int = 32  # Adjust for GPU memory (30GB: 32-64, 4GB: 4-8)
    num_classes: int = 80  # COCO has 80 classes
    learning_rate: float = 1e-2  # SGD peak lr (YOLOv5 / YOLOv8 default; 1e-3 clearly under-trains with the v2 loss)
    weight_decay: float = 5e-4
    epochs: int = 100
    warmup_epochs: int = 5
    conf_threshold: float = 0.5  # Confidence threshold for NMS
    iou_threshold: float = 0.45  # IoU threshold for NMS


class ImagePreprocessor:
    """uint8 batch -> normalized float batch on the device, with the optional photometric augmentations.

    Doing ``/255``, color jitter, noise and the ImageNet normalization on the GPU costs very little there and
    saves the CPU workers most of their per-pixel float work; it also cuts the host -> device copy to a quarter.
    Float batches (datasets that already normalize) are only moved to the device.
    """

    def __init__(self, device, channels_last: bool = False):
        self.device = device
        self.channels_last = channels_last
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    def __call__(
        self, images: torch.Tensor, augment: bool = False, noise_prob: float = 0.15, noise_std: float = 0.02
    ) -> torch.Tensor:
        images = images.to(self.device, non_blocking=True)
        if self.channels_last:
            images = images.contiguous(memory_format=torch.channels_last)
        if images.dtype != torch.uint8:
            return images
        images = images.float().div_(255.0)
        if augment:
            images = gpu_color_jitter(images)
        if augment and noise_prob > 0:
            apply = (torch.rand(images.shape[0], 1, 1, 1, device=images.device) < noise_prob).float()
            images = images.add_(torch.randn_like(images) * (noise_std * apply)).clamp_(0.0, 1.0)
        return images.sub_(self.mean).div_(self.std)


class ModelEMA:
    """Exponential moving average of the model weights and BatchNorm statistics (as in YOLOv5 / YOLOv8).

    The decay ramps up (``decay * (1 - exp(-updates / tau))``), so the average is useful from the first epochs.
    The (frozen) teacher is not part of ``state_dict()`` and therefore not averaged.
    """

    def __init__(self, model: nn.Module, decay: float = 0.9999, tau: float = 2000.0, updates: int = 0):
        self.decay, self.tau, self.updates = decay, tau, updates
        state = model.state_dict()
        self.shadow = {k: v.detach().clone() for k, v in state.items()}
        self._float_keys = [k for k, v in self.shadow.items() if v.is_floating_point()]
        self._other_keys = [k for k in self.shadow if k not in set(self._float_keys)]
        # the state-dict tensors share storage with the live parameters, so these references stay valid
        self._source = {k: state[k] for k in self.shadow}

    @torch.no_grad()
    def update(self, model: nn.Module | None = None) -> None:
        self.updates += 1
        decay = self.decay * (1.0 - math.exp(-self.updates / self.tau))
        ema_tensors = [self.shadow[k] for k in self._float_keys]
        torch._foreach_mul_(ema_tensors, decay)
        torch._foreach_add_(ema_tensors, [self._source[k].detach() for k in self._float_keys], alpha=1.0 - decay)
        for k in self._other_keys:  # e.g. num_batches_tracked
            self.shadow[k].copy_(self._source[k])

    def state_dict(self) -> dict:
        return {k: v.detach().cpu() for k, v in self.shadow.items()}

    def load_state_dict(self, state: dict) -> None:
        for k, v in self.shadow.items():
            if k in state and state[k].shape == v.shape:
                v.copy_(state[k])

    @contextmanager
    def applied_to(self, model: nn.Module):
        """Temporarily put the averaged weights into ``model`` (for evaluation)."""
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)
        try:
            yield model
        finally:
            model.load_state_dict(backup)


def write_training_report(report_path: Path, report: dict) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = report_path.with_name(report_path.name + ".tmp")
    tmp_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp_path.replace(report_path)


def build_yolo_optimizer(model: nn.Module, config: YOLOConfig) -> torch.optim.Optimizer:
    """SGD with Nesterov momentum; weight decay only on conv / linear weights, not on BatchNorm and biases."""
    decay, no_decay = [], []
    for parameter in model.parameters():
        if parameter.requires_grad:
            (decay if parameter.ndim > 1 else no_decay).append(parameter)
    groups = [
        {"params": decay, "weight_decay": config.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.SGD(groups, lr=config.learning_rate, momentum=0.937, nesterov=True)
