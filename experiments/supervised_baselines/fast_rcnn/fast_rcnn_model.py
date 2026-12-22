"""Two-stage detector for the supervised baselines, and as teacher or student in semi-supervised experiments.

The folder is called ``fast_rcnn``, the model is the RPN-based successor, Faster R-CNN: a Fast R-CNN box head on
proposals from a learned region proposal network, on a ResNet + FPN backbone (torchvision building blocks). Fast R-CNN
proper needs externally computed proposals (Selective Search), which nothing else in this repository provides.

Conventions of this module:

* Images are float tensors in [0, 1] (a list, or a ``(B, 3, H, W)`` batch). The model normalizes with the ImageNet
  statistics itself, so callers that hold uint8 images only divide by 255.
* Class indices are 0-based outside the model (as in ``COCOLikeDetectionDataset``); torchvision reserves index 0 for the
  background, so ``to_torchvision_targets`` / ``predict`` shift by one.
* Boxes are absolute XYXY pixels of the image that is fed to the model.

Example:
    >>> model = build_fast_rcnn(FastRCNNConfig(num_classes=80))
    >>> losses = model(images, to_torchvision_targets(targets))      # train mode: dict of losses
    >>> detections = predict(model, images, score_threshold=0.5)     # [(boxes, scores, labels)] per image
"""

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from components.dataset.coco_like_detection_dataset import IMAGENET_MEAN, IMAGENET_STD
from components.utils.checkpoint_io import load_checkpoint
from components.utils.logger import logger
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.transform import GeneralizedRCNNTransform
from torchvision.ops import misc as misc_nn_ops

RESNET_BACKBONES = ("resnet18", "resnet34", "resnet50", "resnet101", "resnet152")


@dataclass(frozen=True)
class FastRCNNConfig:
    num_classes: int = 80  # foreground classes; the background class is added by the model
    backbone: str = "resnet50"  # one of RESNET_BACKBONES
    pretrained_backbone: bool = False  # ImageNet weights for the backbone (downloaded by torchvision)
    backbone_checkpoint: str = ""  # a ``classifier.py`` checkpoint (same ResNet) to start the backbone from
    trainable_layers: int = 5  # ResNet stages to train, counted from the last (5 = all, 0 = none)
    image_size: int = 640  # square input; the model's internal resize is fixed to this size
    box_score_thresh: float = 0.05  # detections below this score are dropped inside the model
    box_nms_thresh: float = 0.5
    box_detections_per_img: int = 100

    def __post_init__(self):
        if self.backbone not in RESNET_BACKBONES:
            raise ValueError(f"backbone must be one of {RESNET_BACKBONES}, got {self.backbone!r}")
        if self.pretrained_backbone and self.backbone_checkpoint:
            raise ValueError("use either pretrained_backbone or backbone_checkpoint, not both")
        if not 0 <= self.trainable_layers <= 5:
            raise ValueError("trainable_layers must be in [0, 5]")


def load_backbone_from_classifier(backbone: nn.Module, path: str | Path, arch: str) -> None:
    """Copy the ResNet weights of a ``classifier.py`` checkpoint (EMA weights if it has them) into a FPN backbone.

    Only the ResNet body is taken (``conv1`` ... ``layer4``); the classification head is dropped and the FPN stays
    randomly initialized. Raises if the checkpoint is a different architecture or lacks body weights.
    """
    from experiments.supervised_baselines.classifier.classifier_model import load_classifier

    classifier, classifier_cfg = load_classifier(path)
    if classifier_cfg.arch != arch:
        raise ValueError(f"{path} holds a {classifier_cfg.arch}, but the detector backbone is a {arch}")
    body = {k: v for k, v in classifier.state_dict().items() if not k.startswith("fc.")}
    missing, unexpected = backbone.body.load_state_dict(body, strict=False)
    if missing or unexpected:  # frozen layers of the body are not in the classifier's head, so this must be empty
        raise ValueError(f"classifier weights do not fit the backbone: missing {missing}, unexpected {unexpected}")
    if classifier_cfg.image_size < 112:
        logger.warning(
            "backbone %s was trained on %d px images; detection at larger scales usually needs a larger one",
            path,
            classifier_cfg.image_size,
        )


class FixedSizeTransform(GeneralizedRCNNTransform):
    """``GeneralizedRCNNTransform`` that skips the interpolation for images that already have the target size.

    The data pipeline delivers square ``image_size`` images, for which torchvision's resize is an identity that still
    costs an interpolation pass per image. Other sizes fall back to the regular resize, which also scales the
    ``ignore_boxes`` that the semi-supervised target of ``components.efficient_teacher.two_stage`` may carry.
    """

    def resize(self, image, target=None):
        old = tuple(image.shape[-2:])
        if old == (self.min_size[0], self.min_size[0]) == (self.max_size, self.max_size):
            return image, target
        image, target = super().resize(image, target)
        if target is not None and "ignore_boxes" in target:
            new = image.shape[-2:]
            ratio = [new[1] / old[1], new[0] / old[0]] * 2
            target["ignore_boxes"] = target["ignore_boxes"] * target["ignore_boxes"].new_tensor(ratio)
        return image, target


def _output_float32(module: nn.Module, args, output):
    """Forward hook: keep the head outputs in float32 under autocast.

    torchvision decodes boxes in the dtype of the regression deltas, so with bf16 autocast proposals and final boxes
    would sit on a grid of about 4 px at 512-1024 px images. Only the heads run in low precision, the decoding does not.
    """
    if isinstance(output, torch.Tensor):
        return output.float()
    return type(output)(_output_float32(module, args, o) for o in output)


def build_fast_rcnn(cfg: FastRCNNConfig, load_pretrained: bool = True) -> FasterRCNN:
    """ResNet-FPN Faster R-CNN; BatchNorm is frozen with ``pretrained_backbone`` and trained from scratch otherwise.

    ``load_pretrained=False`` builds the same architecture without downloading the ImageNet weights or reading the
    ``backbone_checkpoint`` (the weights come from a detector checkpoint instead). Either source of backbone weights
    freezes BatchNorm: its statistics are not re-estimated from detection batches of a few large images.
    """
    weights = None
    frozen_norm = cfg.pretrained_backbone or bool(cfg.backbone_checkpoint)
    if cfg.pretrained_backbone and load_pretrained:
        weights = torchvision.models.get_weight(f"ResNet{cfg.backbone.removeprefix('resnet')}_Weights.IMAGENET1K_V1")
    backbone = resnet_fpn_backbone(
        backbone_name=cfg.backbone,
        weights=weights,
        norm_layer=misc_nn_ops.FrozenBatchNorm2d if frozen_norm else nn.BatchNorm2d,
        trainable_layers=cfg.trainable_layers,
    )
    if cfg.backbone_checkpoint and load_pretrained:
        load_backbone_from_classifier(backbone, cfg.backbone_checkpoint, cfg.backbone)
    model = FasterRCNN(
        backbone,
        num_classes=cfg.num_classes + 1,
        min_size=cfg.image_size,
        max_size=cfg.image_size,
        image_mean=list(IMAGENET_MEAN),
        image_std=list(IMAGENET_STD),
        box_score_thresh=cfg.box_score_thresh,
        box_nms_thresh=cfg.box_nms_thresh,
        box_detections_per_img=cfg.box_detections_per_img,
    )
    t = model.transform
    model.transform = FixedSizeTransform(t.min_size[0], t.max_size, t.image_mean, t.image_std)
    model.rpn.head.register_forward_hook(_output_float32)
    model.roi_heads.box_predictor.register_forward_hook(_output_float32)
    return model


def to_torchvision_targets(targets: list[dict[str, torch.Tensor]], device: torch.device | str = "cpu") -> list[dict]:
    """Targets of ``COCOLikeDetectionDataset`` (DETR mode: absolute XYWH, 0-based labels) to torchvision's format.

    Crowd regions and boxes thinner than one pixel are dropped; labels are shifted by one (0 is the background).
    """
    converted = []
    for target in targets:
        boxes = target["boxes"].float().reshape(-1, 4)
        labels = target["labels"].long()
        keep = (target["iscrowd"] == 0) & (boxes[:, 2] >= 1) & (boxes[:, 3] >= 1)
        boxes, labels = boxes[keep], labels[keep]
        xyxy = torch.cat((boxes[:, :2], boxes[:, :2] + boxes[:, 2:]), dim=1)
        converted.append({"boxes": xyxy.to(device), "labels": (labels + 1).to(device)})
    return converted


@torch.inference_mode()
def predict(
    model: FasterRCNN, images: torch.Tensor | list[torch.Tensor], score_threshold: float = 0.0
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Detections per image as ``(boxes XYXY (n, 4), scores (n,), labels (n,))`` with 0-based labels.

    Puts the model into eval mode (and leaves it there). ``score_threshold`` is applied on top of the model's own
    ``box_score_thresh``, e.g. 0.5 or higher for pseudo labels of a teacher.
    """
    model.eval()
    results = []
    for output in model(list(images)):
        keep = output["scores"] >= score_threshold
        results.append((output["boxes"][keep], output["scores"][keep], output["labels"][keep] - 1))
    return results


def load_fast_rcnn(path: str | Path, device: torch.device | str = "cpu") -> tuple[FasterRCNN, FastRCNNConfig]:
    """Rebuild a model from a checkpoint of ``fast_rcnn.py`` (the architecture comes from the saved config)."""
    checkpoint = load_checkpoint(path)
    cfg = FastRCNNConfig(**checkpoint["config"])
    model = build_fast_rcnn(cfg, load_pretrained=False)  # the weights come from the checkpoint
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), cfg
