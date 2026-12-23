"""COCO data for DETR V2 with the augmentation of the official Deformable DETR code (``datasets/coco.py``):
horizontal flip, multi-scale resize (short side 480..800, long side at most 1333), half of the time a random
crop in between. Images keep their aspect ratio and are padded per batch."""

import json
import random
from pathlib import Path

import numpy as np
import torch
from components.dataset.coco_like_detection_dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    COCOLikeDetectionDataset,
    Mode,
)
from torch.utils.data import DataLoader, Sampler
from torchvision.transforms.v2 import functional as TF

PAPER_SCALES = (480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800)


def resized_size(height, width, short, max_size):
    """(height, width) with the short side ``short``, reduced so that the long side stays <= ``max_size``."""
    small, large = min(height, width), max(height, width)
    if large / small * short > max_size:
        short = round(max_size * small / large)
    if width < height:
        return int(short * height / width), short
    return short, int(short * width / height)


class DetrTransform:
    """(image uint8 or float, dataset targets in absolute XYWH) -> (image, {"labels", "boxes" cxcywh in [0, 1],
    "orig_size" (w, h), "image_id"}). Crowd annotations and boxes that become empty are removed."""

    def __init__(self, augment, scales=PAPER_SCALES, max_size=1333):
        self.augment, self.scales, self.max_size = augment, tuple(scales), max_size
        factor = max(self.scales) / 800  # the paper's crop sizes, scaled along with smaller test settings
        self.pre_scales = [max(1, round(s * factor)) for s in (400, 500, 600)]
        self.crop_range = (max(1, round(384 * factor)), max(1, round(600 * factor)))

    @staticmethod
    def _resize(image, boxes, short, max_size):
        height, width = image.shape[-2:]
        new_height, new_width = resized_size(height, width, short, max_size)
        image = TF.resize(image, [new_height, new_width], antialias=True)
        scale = boxes.new_tensor([new_width / width, new_height / height] * 2)
        return image, boxes * scale

    def _crop(self, image, boxes):
        height, width = image.shape[-2:]
        low, high = self.crop_range
        crop_width = random.randint(min(low, width), min(width, high))
        crop_height = random.randint(min(low, height), min(height, high))
        top, left = random.randint(0, height - crop_height), random.randint(0, width - crop_width)
        image = TF.crop(image, top, left, crop_height, crop_width)
        boxes = boxes - boxes.new_tensor([left, top, left, top])
        boxes = torch.minimum(boxes.clamp(min=0), boxes.new_tensor([crop_width, crop_height] * 2))
        return image, boxes

    def __call__(self, image, targets):
        orig_height, orig_width = image.shape[-2:]
        keep = targets["iscrowd"] == 0
        xywh, labels = targets["boxes"][keep].float(), targets["labels"][keep]
        boxes = torch.cat((xywh[:, :2], xywh[:, :2] + xywh[:, 2:].clamp(min=0)), 1)
        boxes = torch.minimum(boxes.clamp(min=0), boxes.new_tensor([orig_width, orig_height] * 2))

        if self.augment:
            if random.random() < 0.5:
                image = TF.horizontal_flip(image)
                boxes = torch.stack((orig_width - boxes[:, 2], boxes[:, 1], orig_width - boxes[:, 0], boxes[:, 3]), 1)
            if random.random() < 0.5:
                image, boxes = self._resize(image, boxes, random.choice(self.pre_scales), max_size=10**9)
                image, boxes = self._crop(image, boxes)
            image, boxes = self._resize(image, boxes, random.choice(self.scales), self.max_size)
        else:
            image, boxes = self._resize(image, boxes, max(self.scales), self.max_size)

        nonempty = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes, labels = boxes[nonempty], labels[nonempty]
        height, width = image.shape[-2:]
        cxcywh = torch.cat(((boxes[:, :2] + boxes[:, 2:]) / 2, boxes[:, 2:] - boxes[:, :2]), 1)
        cxcywh = cxcywh / cxcywh.new_tensor([width, height, width, height])
        return image, {
            "labels": labels,
            "boxes": cxcywh,
            "orig_size": torch.tensor([orig_width, orig_height]),
            "image_id": targets["image_id"],
        }


def collate(batch):
    """Pad to the largest image of the batch; returns (images, padding_mask (True = padding), targets)."""
    images, targets, _ = zip(*batch)
    height = max(i.shape[-2] for i in images)
    width = max(i.shape[-1] for i in images)
    padded = images[0].new_zeros((len(images), 3, height, width))
    mask = torch.ones((len(images), height, width), dtype=torch.bool)
    for index, image in enumerate(images):
        h, w = image.shape[-2:]
        padded[index, :, :h, :w] = image
        mask[index, :h, :w] = False
    return padded, mask, list(targets)


def normalize(images, mask):
    """Padded uint8 batch -> ImageNet-normalized float on the same device, zero on the padding."""
    mean = images.new_tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = images.new_tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
    images = images.float().div_(255.0).sub_(mean).div_(std)
    return images.masked_fill_(mask[:, None], 0.0)


def landscape_flags(annotation_file, cache_dir):
    """width >= height of every image, in the order of the annotation file (= dataset order); cached."""
    annotation_file = Path(annotation_file)
    stat = annotation_file.stat()
    cache = Path(cache_dir) / f"{annotation_file.stem}.{stat.st_size}.{stat.st_mtime_ns}.aspect.npy"
    if cache.exists():
        return np.load(cache)
    images = json.loads(annotation_file.read_text(encoding="utf-8"))["images"]
    flags = np.array([image["width"] >= image["height"] for image in images], dtype=bool)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, flags)
    return flags


class AspectGroupedBatchSampler(Sampler):
    """Shuffled batches that hold only landscape or only portrait images (less padding: time and memory).

    The order depends on (seed, epoch) alone, so a resumed run continues it: ``set_epoch`` picks the epoch
    and leaves out its first ``skip`` batches without loading them. ``len`` is always the whole epoch."""

    def __init__(self, flags, batch_size, seed):
        self.groups = [np.flatnonzero(flags), np.flatnonzero(~flags)]
        self.batch_size = batch_size
        self.seed = seed
        self.epoch, self.skip = 0, 0

    def set_epoch(self, epoch, skip=0):
        self.epoch, self.skip = epoch, skip

    def __len__(self):
        return sum(len(group) // self.batch_size for group in self.groups)

    def __iter__(self):
        generator = np.random.default_rng((self.seed, self.epoch))
        batches = []
        for group in self.groups:
            order = generator.permutation(group)
            full = len(order) // self.batch_size * self.batch_size
            batches.extend(order[:full].reshape(-1, self.batch_size).tolist())
        for index in generator.permutation(len(batches))[self.skip :]:
            yield batches[index]


def make_loaders(data_root, batch_size, num_workers, seed, augment, scales, max_size, cache_dir=None):
    """Loaders of padded uint8 batches (see ``normalize``). Training batches are grouped by orientation if a
    ``cache_dir`` for the image shapes is given."""
    loaders = []
    for split in ("train", "val"):
        is_train = split == "train"
        dataset = COCOLikeDetectionDataset(
            data_root,
            split=split,
            image_size=None,  # original size; DetrTransform resizes
            mode=Mode.DETR,
            detr_transform=DetrTransform(augment and is_train, scales, max_size),
            return_uint8=True,  # a quarter of the bytes and a much faster resize than float32
        )
        common = {
            "num_workers": num_workers,
            "collate_fn": collate,
            "pin_memory": torch.cuda.is_available(),
            "persistent_workers": num_workers > 0,
        }
        if is_train:
            # without a cache_dir every image is in one group: a plain shuffle
            flags = np.ones(len(dataset), bool) if cache_dir is None else landscape_flags(dataset.ann_file, cache_dir)
            common["batch_sampler"] = AspectGroupedBatchSampler(flags, batch_size, seed)
        else:
            common["batch_size"] = batch_size
        loaders.append(DataLoader(dataset, **common))
    return loaders
