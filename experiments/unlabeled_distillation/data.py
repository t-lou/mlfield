"""Image pipeline of the distillation experiments.

The workers return **uint8** tensors (plus a patch mask for the ViT branch); the conversion to float and the ImageNet
normalisation run on the GPU. That is 4x less data through the worker -> main process queue and pinned memory, and it
moves ToTensor / Normalize off the (usually scarce) CPU cores.
"""

import copy
import math
import random

import numpy as np
import torch
from components.dataset.image_only_dataset import ImageOnlyDataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_MEAN_UINT8 = tuple(round(m * 255) for m in IMAGENET_MEAN)
_BICUBIC = transforms.InterpolationMode.BICUBIC


class BlockMaskGenerator:
    """iBOT / BEiT block-wise masking: per image a ratio ~ U(min_ratio, max_ratio) of the patches is masked by
    rectangular blocks of random size and aspect ratio. Returns a bool tensor ``(H * W,)``, True = masked.

    Uses the global ``random`` module, which PyTorch seeds differently in every DataLoader worker.
    """

    def __init__(
        self,
        grid: tuple[int, int],
        min_ratio: float = 0.1,
        max_ratio: float = 0.5,
        min_block: int = 4,
        aspect: tuple[float, float] = (0.3, 1 / 0.3),
    ):
        self.grid = grid
        self.min_ratio, self.max_ratio, self.min_block = min_ratio, max_ratio, min_block
        self.log_aspect = (math.log(aspect[0]), math.log(aspect[1]))

    def _add_block(self, mask: np.ndarray, remaining: int) -> int:
        height, width = self.grid
        for _ in range(10):
            area = random.uniform(self.min_block, max(self.min_block, remaining))
            aspect = math.exp(random.uniform(*self.log_aspect))
            bh, bw = round(math.sqrt(area * aspect)), round(math.sqrt(area / aspect))
            if bh < 1 or bw < 1 or bh > height or bw > width:
                continue
            top, left = random.randint(0, height - bh), random.randint(0, width - bw)
            new = bh * bw - int(mask[top : top + bh, left : left + bw].sum())
            if 0 < new <= remaining:
                mask[top : top + bh, left : left + bw] = True
                return new
        return 0

    def __call__(self) -> torch.Tensor:
        height, width = self.grid
        total = height * width
        target = max(1, round(total * random.uniform(self.min_ratio, self.max_ratio)))
        mask = np.zeros((height, width), dtype=bool)
        count = 0
        while count < target:
            added = self._add_block(mask, target - count)
            if added == 0:
                break
            count += added
        if count == 0:
            mask.reshape(-1)[random.randrange(total)] = True
        return torch.from_numpy(mask.reshape(-1))


class DistillTransform:
    """Image ops (PIL -> uint8 tensor) and, optionally, a patch mask: ``image`` or ``(image, mask)``."""

    def __init__(self, ops, mask_generator: BlockMaskGenerator | None = None, min_decode_size: int = 0):
        self.ops = ops
        self.mask_generator = mask_generator
        self.min_decode_size = min_decode_size or None  # read by the dataset's JPEG draft mode

    def __call__(self, image):
        tensor = self.ops(image)
        return tensor if self.mask_generator is None else (tensor, self.mask_generator())


def train_ops(image_size: int, augmentation: str):
    ops = [
        transforms.RandomResizedCrop(image_size, scale=(0.08, 1.0), interpolation=_BICUBIC),
        transforms.RandomHorizontalFlip(),
    ]
    if augmentation == "deit":
        ops.append(transforms.RandAugment(num_ops=2, magnitude=9))
    ops.append(transforms.PILToTensor())
    if augmentation == "deit":
        # constant (= mean colour, i.e. 0 after normalisation) instead of timm's per-pixel noise: works on uint8
        ops.append(transforms.RandomErasing(p=0.25, value=_MEAN_UINT8))
    return transforms.Compose(ops)


def val_ops(image_size: int):
    return transforms.Compose(
        [
            transforms.Resize(round(image_size / 0.875), interpolation=_BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.PILToTensor(),
        ]
    )


_STATS: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def normalize_on_device(images: torch.Tensor, device: torch.device) -> torch.Tensor:
    """uint8 (B, 3, H, W) -> ImageNet-normalised float32 on ``device`` (mean / std are cached: no per-step H2D copy)."""
    if device not in _STATS:
        _STATS[device] = (
            torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1),
            torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1),
        )
    mean, std = _STATS[device]
    return images.to(device, non_blocking=True).float().div_(255.0).sub_(mean).div_(std)


def with_transform(dataset: ImageOnlyDataset, transform) -> ImageOnlyDataset:
    """A view of ``dataset`` with another transform that shares the (large) archive indexes.

    Avoids scanning a big TAR / ZIP a second time for the validation split.
    """
    view = copy.copy(dataset)
    view.datasets = []
    for sub in dataset.datasets:
        sub_view = copy.copy(sub)
        sub_view._transform = transform
        sub_view._pool = None  # never share thread pools / file handles with the original
        sub_view._local = None
        view.datasets.append(sub_view)
    view._transform = transform
    view.dataset = torch.utils.data.ConcatDataset(view.datasets)
    return view


def split_indices(num_items: int, num_val: int, seed: int) -> tuple[list[int], list[int]]:
    """Seeded train / held-out split; the held-out images are never trained on."""
    num_val = min(num_val, max(0, num_items // 20))
    order = torch.randperm(num_items, generator=torch.Generator().manual_seed(seed)).tolist()
    return order[num_val:], order[:num_val]


def build_datasets(cfg, mask_generator: BlockMaskGenerator | None = None):
    """``(train_set, held_out_set or None)``. The held-out images are excluded from training."""
    train_tf = DistillTransform(train_ops(cfg.image_size, cfg.augmentation), mask_generator, cfg.decode_min_size)
    val_tf = DistillTransform(val_ops(cfg.image_size), mask_generator)
    base = ImageOnlyDataset(root_dirs=cfg.data_dirs, transform=train_tf)
    train_idx, val_idx = split_indices(len(base), cfg.val_images, cfg.seed)
    train_set = torch.utils.data.Subset(base, train_idx)
    val_set = torch.utils.data.Subset(with_transform(base, val_tf), val_idx) if val_idx else None
    return train_set, val_set
