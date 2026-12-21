"""General image classifier for the supervised baselines, and as teacher or student in distillation experiments.

``build_classifier`` returns any torchvision classification network (``resnet50``, ``convnext_tiny``,
``efficientnet_b0``, ``mobilenet_v3_large``, ...) or an in-house non-distilled DeiT (``deit_tiny`` / ``deit_small`` /
``deit_base`` from ``components.vit.deit``) with its last linear layer sized for ``num_classes``. All of them map a
normalized ``(B, 3, H, W)`` batch to logits ``(B, num_classes)``.

Inputs are normalized with the ImageNet statistics: ``preprocess`` turns uint8 images into that form (on the device
that holds them), so training, evaluation and teacher code do not each repeat the constants.

Example:
    >>> model = build_classifier(ClassifierConfig(arch="resnet18", num_classes=10, image_size=64))
    >>> logits = model(preprocess(images_uint8))
"""

import functools
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from components.dataset.coco_like_detection_dataset import IMAGENET_MEAN, IMAGENET_STD
from components.utils.checkpoint_io import load_checkpoint
from components.vit.deit import deit_base, deit_small, deit_tiny

_DEIT = {"deit_tiny": deit_tiny, "deit_small": deit_small, "deit_base": deit_base}


@dataclass(frozen=True)
class ClassifierConfig:
    arch: str = "resnet50"  # a torchvision classification model name, or deit_tiny / deit_small / deit_base
    num_classes: int = 1000
    pretrained: bool = False  # torchvision's default ImageNet weights (downloaded); not available for the DeiT models
    image_size: int = 224

    def __post_init__(self):
        if self.arch not in _DEIT and self.arch not in torchvision.models.list_models(module=torchvision.models):
            raise ValueError(f"unknown arch {self.arch!r}: a torchvision classification model or one of {list(_DEIT)}")
        if self.pretrained and self.arch in _DEIT:
            raise ValueError("pretrained weights are only available for torchvision architectures")


def _replace_last_linear(model: nn.Module, num_classes: int) -> None:
    """Swap the final ``nn.Linear`` (``fc`` / ``classifier[-1]`` / ``heads.head`` ...) for one with new outputs."""
    name, layer = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)][-1]
    parent_name, _, attribute = name.rpartition(".")
    setattr(
        model.get_submodule(parent_name) if parent_name else model, attribute, nn.Linear(layer.in_features, num_classes)
    )


def build_classifier(cfg: ClassifierConfig, load_pretrained: bool = True) -> nn.Module:
    """The network of ``cfg``; ``load_pretrained=False`` skips the weight download (a checkpoint provides them)."""
    if cfg.arch in _DEIT:
        return _DEIT[cfg.arch](num_classes=cfg.num_classes, distilled=False, base_res=cfg.image_size)
    if cfg.pretrained and load_pretrained:
        model = torchvision.models.get_model(cfg.arch, weights="DEFAULT")
        if cfg.num_classes != model_num_outputs(model):
            _replace_last_linear(model, cfg.num_classes)
        return model
    return torchvision.models.get_model(cfg.arch, weights=None, num_classes=cfg.num_classes)


def model_num_outputs(model: nn.Module) -> int:
    return [m for m in model.modules() if isinstance(m, nn.Linear)][-1].out_features


@functools.cache
def _normalization(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and std on the 0-255 scale, built once per device (creating them per call is a host-to-device copy)."""
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1) * 255
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1) * 255
    return mean, std


def preprocess(images: torch.Tensor) -> torch.Tensor:
    """uint8 ``(B, 3, H, W)`` (or float in [0, 255]) to the ImageNet-normalized float input of the classifiers."""
    mean, std = _normalization(images.device)
    return (images.float() - mean) / std


def load_classifier(
    path: str | Path, device: torch.device | str = "cpu", use_ema: bool = True
) -> tuple[nn.Module, ClassifierConfig]:
    """Rebuild a model from a checkpoint of ``classifier.py``; the EMA weights are used when the run kept them."""
    checkpoint = load_checkpoint(path)
    cfg = ClassifierConfig(**checkpoint["config"])
    model = build_classifier(cfg, load_pretrained=False)
    ema = checkpoint.get("ema")
    model.load_state_dict(ema["module"] if use_ema and ema is not None else checkpoint["model"])
    return model.to(device).eval(), cfg
