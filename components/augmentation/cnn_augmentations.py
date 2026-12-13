"""
Augmentations for CNN detectors and classifiers (single-file dependency)

Contents
- RandAugment, AugMix, RandomErasing: per-sample, run in the DataLoader workers (or anywhere on one image).
- MixUp, CutMix: per-batch, run on a collated batch (CPU collate or on the GPU in the training loop).
- SampleCompose, BatchMix, BatchMixCollate: glue.

Conventions (taken from yolo.py)
- Image: (C, H, W) uint8 (preferred, the cheap path) or float in [0, 1] for the per-sample transforms.
  Batches for MixUp / CutMix: (B, C, H, W), uint8 or float (also already ImageNet-normalized floats, both are linear).
- Detection targets per sample: (n, 5) tensor ``[cx, cy, w, h, class]``, normalized to [0, 1].
  Detection targets per batch: flat (N, 6) tensor ``[batch_index, cx, cy, w, h, class]`` (``_collate_coco_detection``).
- Classification: ``targets=None`` per sample; per batch hard labels (B,) or soft labels (B, num_classes).

Per-sample transforms all share the signature ``transform(image, targets=None) -> (image, targets)``, so they plug
into the existing ``yolo_transform`` slot through ``SampleCompose`` (also usable for classifiers with targets=None):

    yolo_transform = SampleCompose([RandAugment(num_ops=2, magnitude=9), RandomErasing(p=0.25)])

Batch-level mixing, either in the collate function (workers) or in the training loop (GPU):

    batch_mix = BatchMix(MixUp(alpha=32.0, prob=0.15, task="detection"), None)
    collate_fn = BatchMixCollate(_collate_coco_detection, batch_mix)       # in the DataLoader
    images, targets = batch_mix(images, targets)                           # or right after the preprocessing

All randomness comes from the torch RNG (``torch.manual_seed`` controls it; DataLoader workers are seeded by torch).
"""

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torchvision import tv_tensors
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as TF

__all__ = [
    "RandAugment",
    "AugMix",
    "RandomErasing",
    "MixUp",
    "CutMix",
    "BatchMix",
    "BatchMixCollate",
    "SampleCompose",
    "soft_target_cross_entropy",
]


# ============================================================================
# Small helpers
# ============================================================================


def _rand() -> float:
    return float(torch.rand(()))


def _uniform(low: float, high: float) -> float:
    return low + (high - low) * _rand()


def _randint(low: int, high: int) -> int:
    """Uniform integer in [low, high)."""
    return int(torch.randint(low, high, ()))


def _beta(alpha: float) -> float:
    return float(torch.distributions.Beta(torch.tensor(float(alpha)), torch.tensor(float(alpha))).sample())


def _to_uint8(image: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """uint8 image and whether the input was float (so the output can be converted back)."""
    if image.dtype == torch.uint8:
        return image, False
    return (image.clamp(0, 1) * 255).round().to(torch.uint8), True


def _restore_dtype(image: torch.Tensor, was_float: bool) -> torch.Tensor:
    return image.float().div(255.0) if was_float else image


def xywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """[cx, cy, w, h] -> [x1, y1, x2, y2] (last dim)."""
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)


def _targets_to_boxes(targets: torch.Tensor, height: int, width: int) -> tv_tensors.BoundingBoxes:
    assert targets.numel() > 0
    scale = targets.new_tensor([width, height, width, height])
    return tv_tensors.BoundingBoxes(targets[:, :4] * scale, format="CXCYWH", canvas_size=(height, width))


def _boxes_to_targets(
    boxes: torch.Tensor, labels: torch.Tensor, height: int, width: int, min_size_px: float = 1.0
) -> torch.Tensor:
    """Absolute CXCYWH boxes + labels -> normalized (n, 5) targets, clipped to the image, tiny boxes dropped."""
    scale = labels.new_tensor([width, height, width, height])
    xyxy = xywh_to_xyxy(boxes.as_subclass(torch.Tensor).to(labels.dtype) / scale).clamp(0.0, 1.0)
    box_w = xyxy[:, 2] - xyxy[:, 0]
    box_h = xyxy[:, 3] - xyxy[:, 1]
    keep = (box_w * width >= min_size_px) & (box_h * height >= min_size_px)
    out = torch.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2, box_w, box_h, labels], dim=1)
    return out[keep]


# ============================================================================
# Operation pool shared by RandAugment and AugMix
# ============================================================================

_GEOMETRIC_OPS = ("ShearX", "ShearY", "TranslateX", "TranslateY", "Rotate")
_COLOR_OPS = ("Brightness", "Color", "Contrast", "Sharpness", "Posterize", "Solarize", "AutoContrast", "Equalize")
_ALL_OPS = ("Identity",) + _GEOMETRIC_OPS + _COLOR_OPS
_INTERPOLATION = InterpolationMode.BILINEAR


_RGB_TO_YIQ = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])


def gpu_color_jitter(images, prob=0.5, brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05):
    """Per-image color jitter of a float [0, 1] batch (B, 3, H, W), applied to each image with ``prob``.

    Same ranges as ``v2.ColorJitter(0.2, 0.2, 0.2, 0.05)`` (fixed order brightness, contrast, saturation, hue).
    The hue shift is a rotation in YIQ space (one 3x3 matrix per image) instead of an RGB -> HSV round trip,
    which costs ~30 ms per 640px image on a CPU core and nothing measurable on the GPU.
    """
    batch_size, device = images.shape[0], images.device
    apply = torch.rand(batch_size, device=device) < prob

    def factor(strength):
        value = 1.0 + (torch.rand(batch_size, device=device) * 2 - 1) * strength
        return torch.where(apply, value, torch.ones_like(value)).view(-1, 1, 1, 1)

    gray_weights = _RGB_TO_YIQ[0].to(device).view(1, 3, 1, 1)
    images = (images * factor(brightness)).clamp_(0, 1)
    mean = (images * gray_weights).sum(1, keepdim=True).mean((2, 3), keepdim=True)
    images = ((images - mean) * factor(contrast) + mean).clamp_(0, 1)
    gray = (images * gray_weights).sum(1, keepdim=True)
    images = ((images - gray) * factor(saturation) + gray).clamp_(0, 1)

    angle = (torch.rand(batch_size, device=device) * 2 - 1) * hue * 2 * math.pi
    angle = torch.where(apply, angle, torch.zeros_like(angle))
    cos, sin = angle.cos(), angle.sin()
    rotation = torch.zeros(batch_size, 3, 3, device=device)
    rotation[:, 0, 0] = 1.0
    # rotation sign chosen so that a positive ``angle`` moves colors like a positive torchvision hue shift
    rotation[:, 1, 1], rotation[:, 1, 2] = cos, sin
    rotation[:, 2, 1], rotation[:, 2, 2] = -sin, cos
    to_yiq = _RGB_TO_YIQ.to(device)
    matrix = torch.linalg.inv(to_yiq) @ rotation @ to_yiq  # (B, 3, 3)
    images = torch.einsum("bij,bjhw->bihw", matrix, images)
    return images.clamp_(0, 1)


def _affine(image, boxes, fill, angle=0.0, translate=(0, 0), shear=(0.0, 0.0), center=None):
    """Affine transform of the uint8 image and (if given) the boxes with identical parameters."""
    kwargs = {
        "angle": float(angle),
        "translate": [int(translate[0]), int(translate[1])],
        "scale": 1.0,
        "shear": [float(shear[0]), float(shear[1])],
        "center": center,
    }
    image = TF.affine(image, interpolation=_INTERPOLATION, fill=[float(fill)] * image.shape[-3], **kwargs)
    if boxes is not None:
        boxes = TF.affine(boxes, **kwargs)
    return image, boxes


def _apply_op(name: str, level: float, image: torch.Tensor, boxes, fill: float):
    """Apply one op with strength ``level`` in [0, 1] (fraction of the op's maximum range).

    ``image`` is uint8 (C, H, W) with 3 channels. Geometric ops transform ``boxes`` (absolute CXCYWH
    ``BoundingBoxes`` or None) in the same way; photometric ops leave them untouched.
    Signed ops (shear, translate, rotate, brightness, ...) pick a random sign.
    """
    height, width = image.shape[-2:]
    sign = 1.0 if _rand() < 0.5 else -1.0

    if name == "Identity":
        return image, boxes
    if name in _GEOMETRIC_OPS:
        return _apply_geometric_op(name, level, image, boxes, fill, height, width, sign)
    return _apply_photometric_op(name, level, image, boxes, sign)


def _apply_geometric_op(name: str, level: float, image: torch.Tensor, boxes, fill, height, width, sign):
    if name == "ShearX":
        return _affine(image, boxes, fill, shear=(math.degrees(math.atan(sign * 0.3 * level)), 0.0), center=[0, 0])
    if name == "ShearY":
        return _affine(image, boxes, fill, shear=(0.0, math.degrees(math.atan(sign * 0.3 * level))), center=[0, 0])
    if name == "TranslateX":
        return _affine(image, boxes, fill, translate=(sign * level * 0.45 * width, 0))
    if name == "TranslateY":
        return _affine(image, boxes, fill, translate=(0, sign * level * 0.45 * height))
    if name == "Rotate":
        return _affine(image, boxes, fill, angle=sign * 30.0 * level)
    raise ValueError(f"Unknown geometric op {name!r}, choices: {_GEOMETRIC_OPS}")


def _apply_photometric_op(name: str, level: float, image: torch.Tensor, boxes, sign):
    if name == "Brightness":
        return TF.adjust_brightness(image, 1.0 + sign * 0.9 * level), boxes
    if name == "Color":
        return TF.adjust_saturation(image, 1.0 + sign * 0.9 * level), boxes
    if name == "Contrast":
        return TF.adjust_contrast(image, 1.0 + sign * 0.9 * level), boxes
    if name == "Sharpness":
        return TF.adjust_sharpness(image, 1.0 + sign * 0.9 * level), boxes
    if name == "Posterize":
        return TF.posterize(image, max(1, 8 - int(round(level * 4)))), boxes
    if name == "Solarize":
        return TF.solarize(image, 255.0 * (1.0 - level)), boxes
    if name == "AutoContrast":
        return TF.autocontrast(image), boxes
    if name == "Equalize":
        return TF.equalize(image), boxes
    raise ValueError(f"Unknown op {name!r}, choices: {_ALL_OPS}")


def _check_ops(ops: Sequence[str]) -> tuple[str, ...]:
    unknown = [op for op in ops if op not in _ALL_OPS]
    if unknown:
        raise ValueError(f"Unknown ops {unknown}, choices: {_ALL_OPS}")
    return tuple(ops)


# ============================================================================
# Per-sample transforms
# ============================================================================


class RandAugment:
    """RandAugment (Cubuk et al. 2020): ``num_ops`` random ops with one shared magnitude.

    Images are uint8 or float in [0, 1] (float values outside that range are clipped), 3 channels.
    With ``targets`` (detection) the geometric ops move the boxes along; boxes are clipped afterwards and
    boxes that become tiny are dropped. For classifiers pass ``targets=None``.

    Args:
        num_ops: Number of ops applied per image.
        magnitude: Strength in ``[0, num_magnitude_bins - 1]`` (9 of 31 is the torchvision default).
        num_magnitude_bins: Resolution of the magnitude scale.
        geometric: Include shear / translate / rotate. Set False if the box geometry must stay untouched.
        ops: Explicit op names (overrides ``geometric``), see ``_ALL_OPS``.
        fill: Fill value (0-255) for pixels uncovered by geometric ops (114 = YOLO gray).
    """

    def __init__(
        self,
        num_ops: int = 2,
        magnitude: int = 9,
        num_magnitude_bins: int = 31,
        geometric: bool = True,
        ops: Sequence[str] | None = None,
        fill: float = 114,
    ):
        if not 0 <= magnitude < num_magnitude_bins:
            raise ValueError(f"magnitude must be in [0, {num_magnitude_bins - 1}], got {magnitude}")
        if ops is None:
            ops = ("Identity",) + (_GEOMETRIC_OPS if geometric else ()) + _COLOR_OPS
        self.ops = _check_ops(ops)
        self.num_ops = num_ops
        self.level = magnitude / max(num_magnitude_bins - 1, 1)
        self.fill = fill

    def __call__(self, image: torch.Tensor, targets: torch.Tensor | None = None):
        image, was_float = _to_uint8(image)
        height, width = image.shape[-2:]
        boxes = _targets_to_boxes(targets, height, width) if targets is not None else None

        for _ in range(self.num_ops):
            name = self.ops[_randint(0, len(self.ops))]
            image, boxes = _apply_op(name, self.level, image, boxes, self.fill)

        image = _restore_dtype(image, was_float)
        if targets is not None:
            targets = _boxes_to_targets(boxes, targets[:, 4], height, width)
        return image, targets


class AugMix:
    """AugMix (Hendrycks et al. 2020): convex mix of several random augmentation chains with the original image.

    Detection: only photometric ops are used by default (``geometric=False``), so the boxes stay valid and are
    passed through. ``geometric=True`` is for classifiers only (raises if targets are given), because every
    chain would move the content differently.
    The JSD consistency loss of the paper is not part of this module.

    Args:
        severity: Strength 1-10 (ops are sampled up to ``severity / 10`` of their maximum range).
        mixture_width: Number of chains.
        chain_depth: Ops per chain; -1 = random 1-3.
        alpha: Beta / Dirichlet concentration for the mixing weights.
        all_ops: Also use brightness / color / contrast / sharpness (excluded in the original for ImageNet-C).
        geometric: Include shear / translate / rotate (classification only).
        fill: Fill value (0-255) for geometric ops.
    """

    def __init__(
        self,
        severity: int = 3,
        mixture_width: int = 3,
        chain_depth: int = -1,
        alpha: float = 1.0,
        all_ops: bool = False,
        geometric: bool = False,
        fill: float = 114,
    ):
        if mixture_width < 1:
            raise ValueError(f"mixture_width must be >= 1, got {mixture_width}")
        if not 1 <= severity <= 10:
            raise ValueError(f"severity must be in [1, 10], got {severity}")
        ops = ["AutoContrast", "Equalize", "Posterize", "Solarize"]
        if all_ops:
            ops += ["Brightness", "Color", "Contrast", "Sharpness"]
        if geometric:
            ops += list(_GEOMETRIC_OPS)
        self.ops = _check_ops(ops)
        self.severity = severity
        self.mixture_width = mixture_width
        self.chain_depth = chain_depth
        self.alpha = alpha
        self.geometric = geometric
        self.fill = fill

    def __call__(self, image: torch.Tensor, targets: torch.Tensor | None = None):
        if targets is not None and self.geometric:
            raise ValueError("AugMix(geometric=True) cannot be used with box targets")
        image, was_float = _to_uint8(image)

        chain_weights = torch.distributions.Dirichlet(torch.full((self.mixture_width,), float(self.alpha))).sample()
        chain_weights = chain_weights.tolist()
        original_weight = _beta(self.alpha)

        mixed = torch.zeros(image.shape, dtype=torch.float32, device=image.device)
        for weight in chain_weights:
            augmented = image.clone()
            depth = self.chain_depth if self.chain_depth > 0 else _randint(1, 4)
            for _ in range(depth):
                name = self.ops[_randint(0, len(self.ops))]
                level = min(_uniform(0.1, float(self.severity)) / 10.0, 1.0)
                augmented, _ = _apply_op(name, level, augmented, None, self.fill)
            mixed += weight * augmented.float()

        out = (1.0 - original_weight) * image.float() + original_weight * mixed
        image = out.round().clamp_(0, 255).to(torch.uint8)
        return _restore_dtype(image, was_float), targets


class RandomErasing:
    """Random erasing (Zhong et al. 2020): fill one random rectangle of the image.

    Works on a single (C, H, W) image; a (B, C, H, W) batch gets the same rectangle for every image.

    Args:
        p: Probability of erasing.
        scale: Range of the erased area as a fraction of the image.
        ratio: Range of the aspect ratio (w / h) of the rectangle.
        value: "random" (uint8: uniform noise, float: standard normal noise), or a number used as constant fill
            (in the image's own value range, e.g. 114 for uint8, 0.0 for a normalized float image).
        max_attempts: Tries to sample a rectangle that fits into the image.
        max_covered: Detection only. If set (e.g. 0.8), boxes whose area is covered by the rectangle by more
            than this fraction are removed. None keeps all boxes (the object may still be partly visible).
    """

    def __init__(
        self,
        p: float = 0.25,
        scale: tuple[float, float] = (0.02, 0.33),
        ratio: tuple[float, float] = (0.3, 3.3),
        value: str | float = "random",
        max_attempts: int = 10,
        max_covered: float | None = None,
    ):
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p}")
        if not 0 < scale[0] <= scale[1] <= 1 or not 0 < ratio[0] <= ratio[1]:
            raise ValueError(f"invalid scale {scale} or ratio {ratio}")
        if value != "random" and not isinstance(value, (int, float)):
            raise ValueError(f"value must be 'random' or a number, got {value!r}")
        self.p = p
        self.scale = scale
        self.ratio = ratio
        self.value = value
        self.max_attempts = max_attempts
        self.max_covered = max_covered

    def _sample_rectangle(self, height: int, width: int):
        area = height * width
        log_ratio = (math.log(self.ratio[0]), math.log(self.ratio[1]))
        for _ in range(self.max_attempts):
            erase_area = area * _uniform(*self.scale)
            aspect = math.exp(_uniform(*log_ratio))
            erase_h = int(round(math.sqrt(erase_area / aspect)))
            erase_w = int(round(math.sqrt(erase_area * aspect)))
            if 0 < erase_h < height and 0 < erase_w < width:
                top = _randint(0, height - erase_h + 1)
                left = _randint(0, width - erase_w + 1)
                return top, left, erase_h, erase_w
        return None

    def __call__(self, image: torch.Tensor, targets: torch.Tensor | None = None):
        if _rand() >= self.p:
            return image, targets
        assert image.ndim == 3, "To avoid error when batching is silently accepted"
        channels, height, width = image.shape[-3:]
        rectangle = self._sample_rectangle(height, width)
        if rectangle is None:
            return image, targets
        top, left, erase_h, erase_w = rectangle

        image = image.clone()
        region_shape = (*image.shape[:-2], erase_h, erase_w)
        if self.value == "random":
            if image.dtype == torch.uint8:
                fill = torch.randint(0, 256, region_shape, dtype=torch.uint8, device=image.device)
            else:
                fill = torch.randn(region_shape, dtype=image.dtype, device=image.device)
            image[..., top : top + erase_h, left : left + erase_w] = fill
        else:
            image[..., top : top + erase_h, left : left + erase_w] = self.value

        if targets is not None and self.max_covered is not None and targets.numel() > 0:
            boxes = xywh_to_xyxy(targets[:, :4])
            ix1 = torch.maximum(boxes[:, 0], torch.tensor(left / width, device=boxes.device))

            iy1 = torch.maximum(boxes[:, 1], torch.tensor(top / height, device=boxes.device))

            ix2 = torch.minimum(boxes[:, 2], torch.tensor((left + erase_w) / width, device=boxes.device))

            iy2 = torch.minimum(boxes[:, 3], torch.tensor((top + erase_h) / height, device=boxes.device))
            inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
            area = (targets[:, 2] * targets[:, 3]).clamp(min=1e-9)
            targets = targets[inter / area <= self.max_covered]
        return image, targets


class SampleCompose:
    """Chain per-sample transforms with the ``(image, targets) -> (image, targets)`` signature."""

    def __init__(self, transforms: Sequence):
        self.transforms = list(transforms)

    def __call__(self, image: torch.Tensor, targets: torch.Tensor | None = None):
        for transform in self.transforms:
            image, targets = transform(image, targets)
        return image, targets


# ============================================================================
# Batch-level transforms (MixUp, CutMix)
# ============================================================================


def _to_soft_labels(labels: torch.Tensor, num_classes: int, smoothing: float = 0.0) -> torch.Tensor:
    """Hard labels (B,) -> (B, num_classes) soft labels; labels that are already soft (B, C) pass through."""
    if labels.ndim == 2:
        return labels.float()
    off_value = smoothing / num_classes
    soft = torch.full((labels.shape[0], num_classes), off_value, device=labels.device)
    soft.scatter_(1, labels.long().view(-1, 1), 1.0 - smoothing + off_value)
    return soft


def soft_target_cross_entropy(logits: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
    """Cross entropy against soft labels, the loss to use with the mixed labels of MixUp / CutMix."""
    return -(soft_targets * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


def _permuted_targets(targets: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    """Flat (N, 6) detection targets of the source images, re-indexed to the images they get pasted / mixed into.

    Destination image ``d`` receives source image ``perm[d]``, so the targets of source ``s`` belong to ``inv[s]``.
    """
    inverse = torch.empty_like(perm)
    inverse[perm] = torch.arange(perm.numel(), device=perm.device)
    moved = targets.clone()
    # batch indices stored as float for homogeneous tensor
    moved[:, 0] = inverse.to(targets.device)[targets[:, 0].long()].to(targets.dtype)
    return moved


class _BatchMixBase:
    def __init__(
        self,
        alpha: float,
        prob: float,
        task: str,
        num_classes: int | None,
        label_smoothing: float,
    ):
        if task not in ("classification", "detection"):
            raise ValueError(f"task must be 'classification' or 'detection', got {task!r}")
        if task == "classification" and num_classes is None:
            raise ValueError("num_classes is required for task='classification'")
        if alpha <= 0:
            raise ValueError(f"alpha must be > 0, got {alpha}")
        if not 0.0 <= prob <= 1.0:
            raise ValueError(f"prob must be in [0, 1], got {prob}")
        if not 0.0 <= label_smoothing < 1.0:
            raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")
        self.alpha = alpha
        self.prob = prob
        self.task = task
        self.num_classes = num_classes
        self.label_smoothing = label_smoothing

    def _passthrough(self, targets: torch.Tensor) -> torch.Tensor:
        """Unmixed batches keep the label format of mixed ones (soft labels for classification)."""
        if self.task == "classification":
            return _to_soft_labels(targets, self.num_classes, self.label_smoothing)
        return targets

    def _soft(self, targets: torch.Tensor) -> torch.Tensor:
        return _to_soft_labels(targets, self.num_classes, self.label_smoothing)


class MixUp(_BatchMixBase):
    """MixUp (Zhang et al. 2018): pixel-wise blend of every image with another image of the batch.

    - classification: returns soft labels ``lam * y + (1 - lam) * y[perm]``, shape (B, num_classes).
    - detection: boxes of both images are kept (YOLO-style, no label weighting) and the flat target tensor grows.

    Args:
        alpha: Beta(alpha, alpha) parameter. ~0.2-1.0 for classification, ~32 (lam close to 0.5) for detection.
        prob: Probability that a batch is mixed at all.
        task: "classification" or "detection".
        num_classes: Required for classification.
        label_smoothing: Classification only.
    """

    def __init__(
        self,
        alpha: float = 0.2,
        prob: float = 1.0,
        task: str = "classification",
        num_classes: int | None = None,
        label_smoothing: float = 0.0,
    ):
        super().__init__(alpha, prob, task, num_classes, label_smoothing)

    def __call__(self, images: torch.Tensor, targets: torch.Tensor):
        if _rand() >= self.prob:
            return images, self._passthrough(targets)

        lam = _beta(self.alpha)
        perm = torch.randperm(images.shape[0], device=images.device)
        # in-place on one float copy (a uint8 batch of 32x640^2 would otherwise need three float temporaries)
        mixed = images.float().mul_(lam).add_(images[perm].float(), alpha=1.0 - lam)
        mixed = mixed.round_().clamp_(0, 255).to(torch.uint8) if images.dtype == torch.uint8 else mixed.to(images.dtype)

        if self.task == "classification":
            soft = self._soft(targets)
            targets = lam * soft + (1.0 - lam) * soft[perm.to(soft.device)]
        else:
            targets = torch.cat([targets, _permuted_targets(targets, perm)], dim=0)
        return mixed, targets


class CutMix(_BatchMixBase):
    """CutMix (Yun et al. 2019): paste the same random rectangle of a permuted batch into every image.

    - classification: soft labels weighted by the pasted area (``lam`` is corrected for the clipped rectangle).
    - detection: boxes of the pasted source images are clipped to the rectangle and kept if at least
      ``min_visible`` of their area lies inside it; boxes of the base image are dropped if less than
      ``min_visible`` of them stays visible. Partially covered base boxes are kept unchanged.

    Detection targets must be normalized.
    Absolute pixel coordinates are unsupported.

    Args:
        alpha: Beta(alpha, alpha) parameter (rectangle area ~ 1 - lam).
        prob: Probability that a batch is mixed at all.
        task: "classification" or "detection".
        num_classes: Required for classification.
        label_smoothing: Classification only.
        min_visible: Detection only, minimum visible area fraction of a box (see above).
        min_box_size_px: Detection only, clipped pasted boxes smaller than this (pixels) are dropped.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        prob: float = 1.0,
        task: str = "classification",
        num_classes: int | None = None,
        label_smoothing: float = 0.0,
        min_visible: float = 0.25,
        min_box_size_px: float = 2.0,
    ):
        super().__init__(alpha, prob, task, num_classes, label_smoothing)
        if not 0.0 < min_visible <= 1.0:
            raise ValueError(f"min_visible must be in (0, 1], got {min_visible}")
        self.min_visible = min_visible
        self.min_box_size_px = min_box_size_px

    @staticmethod
    def _random_rectangle(height: int, width: int, lam: float) -> tuple[int, int, int, int]:
        """(x1, y1, x2, y2) in pixels, centre uniform in the image, clipped at the borders."""
        cut_ratio = math.sqrt(1.0 - lam)
        cut_h, cut_w = int(height * cut_ratio), int(width * cut_ratio)
        center_y, center_x = _randint(0, height), _randint(0, width)
        x1, x2 = max(center_x - cut_w // 2, 0), min(center_x + cut_w // 2, width)
        y1, y2 = max(center_y - cut_h // 2, 0), min(center_y + cut_h // 2, height)
        return x1, y1, x2, y2

    def _detection_targets(self, targets, perm, rectangle, height, width):
        x1, y1, x2, y2 = rectangle
        rx1, ry1, rx2, ry2 = x1 / width, y1 / height, x2 / width, y2 / height

        boxes = xywh_to_xyxy(targets[:, 1:5])
        area = ((boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)).clamp(min=1e-9)
        ix1, iy1 = boxes[:, 0].clamp(min=rx1), boxes[:, 1].clamp(min=ry1)
        ix2, iy2 = boxes[:, 2].clamp(max=rx2), boxes[:, 3].clamp(max=ry2)
        inside_w, inside_h = ix2 - ix1, iy2 - iy1
        inside = inside_w.clamp(min=0) * inside_h.clamp(min=0)
        inside_fraction = inside / area

        # base image: drop boxes that the pasted patch hides almost completely
        base = targets[(1.0 - inside_fraction) >= self.min_visible]

        # pasted patch: source boxes clipped to the rectangle
        selected = (
            (inside_fraction >= self.min_visible)
            & (inside_w * width >= self.min_box_size_px)
            & (inside_h * height >= self.min_box_size_px)
        )
        pasted = _permuted_targets(targets, perm)[selected]
        clipped = torch.stack(
            [(ix1 + ix2) / 2, (iy1 + iy2) / 2, inside_w, inside_h],
            dim=1,
        )[selected]
        pasted[:, 1:5] = clipped
        return torch.cat([base, pasted], dim=0)

    def __call__(self, images: torch.Tensor, targets: torch.Tensor):
        if _rand() >= self.prob:
            return images, self._passthrough(targets)

        batch_size, _, height, width = images.shape
        lam = _beta(self.alpha)
        perm = torch.randperm(batch_size, device=images.device)
        rectangle = self._random_rectangle(height, width, lam)
        x1, y1, x2, y2 = rectangle

        images = images.clone()
        images[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]

        if self.task == "classification":
            lam = 1.0 - (x2 - x1) * (y2 - y1) / (height * width)  # exact area after clipping
            soft = self._soft(targets)
            targets = lam * soft + (1.0 - lam) * soft[perm.to(soft.device)]
        else:
            targets = self._detection_targets(targets, perm, rectangle, height, width)
        return images, targets


class BatchMix:
    """Pick MixUp or CutMix per batch (``switch_prob`` = probability of CutMix); either may be None.

    The chosen transform still applies its own ``prob``, i.e. the overall mixing rate is
    ``prob`` of the chosen one. Unmixed classification batches are returned with soft labels.
    """

    def __init__(self, mixup: MixUp | None = None, cutmix: CutMix | None = None, switch_prob: float = 0.5):
        if mixup is None and cutmix is None:
            raise ValueError("BatchMix needs at least one of mixup / cutmix")
        self.mixup = mixup
        self.cutmix = cutmix
        self.switch_prob = switch_prob

    def __call__(self, images: torch.Tensor, targets: torch.Tensor):
        if self.mixup is None:
            transform = self.cutmix
        elif self.cutmix is None:
            transform = self.mixup
        else:
            transform = self.cutmix if _rand() < self.switch_prob else self.mixup
        return transform(images, targets)


class BatchMixCollate:
    """Wrap a collate function that returns ``(images, targets, *rest)`` and mix the collated batch.

    Picklable (module level class), so it works with DataLoader workers. Mixing on the CPU costs a float copy of
    the batch; for big detection batches prefer calling ``batch_mix`` on the GPU in the training loop instead.
    """

    def __init__(self, collate_fn, batch_mix: BatchMix):
        self.collate_fn = collate_fn
        self.batch_mix = batch_mix

    def __call__(self, batch):
        images, targets, *rest = self.collate_fn(batch)
        images, targets = self.batch_mix(images, targets)
        return (images, targets, *rest)
