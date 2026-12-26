"""General image classifier for the supervised baselines, and as teacher or student in distillation experiments.

``build_classifier`` returns any torchvision classification network (``resnet50``, ``convnext_tiny``,
``efficientnet_b0``, ``mobilenet_v3_large``, ...), a small-image Wide ResNet (``wrn_28_2`` / ``wrn_28_8`` /
``wrn_37_2``) or an in-house non-distilled DeiT (``deit_tiny`` / ``deit_small`` /
``deit_base`` from ``components.vit.deit``) with its last linear layer sized for ``num_classes``. All of them map a
normalized ``(B, 3, H, W)`` batch to logits ``(B, num_classes)``.

Transformer and CNN families for comparisons at equal capacity: ``deit_*`` (patch embedding + global attention) and
``convnet_tiny`` / ``convnet_small`` / ``convnet_base`` (a ConvNeXt with a width multiplier ``width_mult`` and a
configurable patchify stem). Both use the same stem size ``patch_size``, the same drop path (0.1) and the same
optimizer groups, so the architecture is what differs. ``capacity.py`` measures parameters and FLOPs and solves
``width_mult`` so that a ``convnet_*`` has as many parameters (or FLOPs) as a given transformer.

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
from components.cnn.wide_resnet import WIDE_RESNETS, WideResNet
from components.dataset.coco_like_detection_dataset import IMAGENET_MEAN, IMAGENET_STD
from components.utils.checkpoint_io import load_checkpoint
from components.vit.deit import deit_base, deit_small, deit_tiny
from torchvision.models.convnext import CNBlockConfig, ConvNeXt

_DEIT = {"deit_tiny": deit_tiny, "deit_small": deit_small, "deit_base": deit_base}
# (stage widths, stage depths) of the ConvNeXt-T / S / B; ``width_mult`` scales the widths of any of them
_CONVNET = {
    "convnet_tiny": ((96, 192, 384, 768), (3, 3, 9, 3)),
    "convnet_small": ((96, 192, 384, 768), (3, 3, 27, 3)),
    "convnet_base": ((128, 256, 512, 1024), (3, 3, 27, 3)),
}
_DROP_PATH = 0.1  # the DeiT recipe's value, used for the convnets too


class ConvNet(ConvNeXt):
    """ConvNeXt with scaled widths and a ``patch_size`` x ``patch_size`` stride-``patch_size`` stem.

    The total stride is ``8 * patch_size`` (three 2x downsamplings after the stem), so small images want a small stem:
    32 px inputs with ``patch_size=2`` end on a 2x2 map. Widths are rounded to multiples of 8.
    """

    def __init__(self, arch: str, num_classes: int, patch_size: int = 4, width_mult: float = 1.0):
        widths, depths = _CONVNET[arch]
        widths = [max(8, round(w * width_mult / 8) * 8) for w in widths]
        stages = [CNBlockConfig(widths[i], widths[i + 1] if i < 3 else None, depths[i]) for i in range(4)]
        super().__init__(stages, stochastic_depth_prob=_DROP_PATH, num_classes=num_classes)
        if patch_size != 4:
            stem = nn.Conv2d(3, widths[0], kernel_size=patch_size, stride=patch_size)
            nn.init.trunc_normal_(stem.weight, std=0.02)
            nn.init.zeros_(stem.bias)
            self.features[0][0] = stem

    def no_weight_decay(self) -> set[str]:
        """The per-channel layer scales have three dimensions, so the shape rule of the optimizer groups misses them."""
        return {name for name, _ in self.named_parameters() if name.endswith("layer_scale")}


@dataclass(frozen=True)
class ClassifierConfig:
    arch: str = "resnet50"  # a torchvision classification model name, or deit_tiny / deit_small / deit_base
    num_classes: int = 1000
    pretrained: bool = False  # torchvision's default ImageNet weights (downloaded); not available for the DeiT models
    image_size: int = 224
    patch_size: int = 0  # stem / patch size of deit_* (default 16) and convnet_* (default 4); 0 = the default
    width_mult: float = 1.0  # channel multiplier of convnet_*

    def __post_init__(self):
        own = self.arch in _DEIT or self.arch in _CONVNET or self.arch in WIDE_RESNETS
        if self.patch_size < 0 or self.width_mult <= 0:
            raise ValueError("patch_size must be >= 0 and width_mult > 0")
        if self.patch_size and (not own or self.arch in WIDE_RESNETS):
            raise ValueError(f"patch_size is only configurable for deit_* and convnet_*, not {self.arch}")
        if self.width_mult != 1.0 and self.arch not in _CONVNET:
            raise ValueError(f"width_mult is only configurable for convnet_*, not {self.arch}")
        if self.patch_size and self.image_size % self.patch_size:
            raise ValueError(f"image_size {self.image_size} is not divisible by patch_size {self.patch_size}")
        if not own and self.arch not in torchvision.models.list_models(module=torchvision.models):
            names = [*_DEIT, *_CONVNET, *WIDE_RESNETS]
            raise ValueError(f"unknown arch {self.arch!r}: a torchvision classification model or one of {names}")
        if self.pretrained and own:
            raise ValueError("pretrained weights are only available for torchvision architectures")
        if self.pretrained and _fixed_size_kwargs(self.arch, self.image_size) and self.image_size != 224:
            raise ValueError(f"pretrained {self.arch} has position embeddings for 224 px inputs, not {self.image_size}")


def _fixed_size_kwargs(arch: str, image_size: int) -> dict:
    """Constructor arguments of the torchvision networks that are tied to one input size (ViT, MaxViT)."""
    if arch.startswith("vit_"):
        return {"image_size": image_size}
    if arch.startswith("maxvit_"):
        return {"input_size": (image_size, image_size)}
    return {}


def _drop_auxiliary_heads(model: nn.Module) -> None:
    """Inception / GoogLeNet return a tuple with auxiliary logits in train mode; the trainer wants plain logits."""
    if hasattr(model, "aux_logits"):
        model.aux_logits = False
    for name in ("AuxLogits", "aux1", "aux2"):
        if hasattr(model, name):
            setattr(model, name, None)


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
        patch = {"patch_size": cfg.patch_size} if cfg.patch_size else {}
        return _DEIT[cfg.arch](num_classes=cfg.num_classes, distilled=False, base_res=cfg.image_size, **patch)
    if cfg.arch in _CONVNET:
        return ConvNet(cfg.arch, cfg.num_classes, cfg.patch_size or 4, cfg.width_mult)
    if cfg.arch in WIDE_RESNETS:
        return WideResNet(cfg.num_classes, *WIDE_RESNETS[cfg.arch])
    auxiliary = {"aux_logits": False} if cfg.arch in ("inception_v3", "googlenet") else {}
    if cfg.pretrained and load_pretrained:
        model = torchvision.models.get_model(cfg.arch, weights="DEFAULT")
        if auxiliary:  # the pretrained weights need the heads to load; the model does not
            _drop_auxiliary_heads(model)
        if cfg.num_classes != model_num_outputs(model):
            _replace_last_linear(model, cfg.num_classes)
        return model
    kwargs = {**auxiliary, **_fixed_size_kwargs(cfg.arch, cfg.image_size)}
    return torchvision.models.get_model(cfg.arch, weights=None, num_classes=cfg.num_classes, **kwargs)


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
