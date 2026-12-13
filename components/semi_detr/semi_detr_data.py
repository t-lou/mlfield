"""Datasets, collate and loaders.

Base datasets are yours: ``base[i] -> (image CHW uint8, target)`` for labeled data
(target = {"boxes": [N,4] cxcywh normalized, "labels": [N]}) and ``image`` or ``(image, _)`` for
unlabeled data. Float images in [0,1] work too but cost 4x the transfer. Resizing belongs into the
base dataset; augmentation runs on the device (``semi_detr_transform``).
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, RandomSampler, Sampler

from components.semi_detr.data_types import LabeledBatch, ViewBatch
from components.semi_detr.semi_detr_defs import SemiDETRConfig
from components.semi_detr.semi_detr_transform import SemiTransform


class LabeledDataset(Dataset):
    """Returns the base sample untouched; ``transform.labeled`` augments the collated batch on the device."""

    def __init__(self, base: Dataset, transform: SemiTransform):
        self.base, self.tf = base, transform

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        return self.base[i]


class UnlabeledDataset(Dataset):
    """Returns only the image; ``transform.unlabeled`` builds the views from the batch on the device."""

    def __init__(self, base: Dataset, transform: SemiTransform, two_strong_views: bool = True):
        self.base, self.tf, self.two = base, transform, two_strong_views

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x = self.base[i]
        return x[0] if isinstance(x, (tuple, list)) else x


def stack_images(imgs: list[Tensor]) -> tuple[Tensor, Tensor]:
    """Fixed-size batch and its (all False) padding mask. Batched flips require equal sizes."""
    if any(img.shape != imgs[0].shape for img in imgs):
        raise ValueError("All images of a batch must have the same size; resize in the base dataset")
    images = torch.stack(imgs)
    return images, torch.zeros((len(imgs), *images.shape[-2:]), dtype=torch.bool)


def collate_labeled(batch) -> LabeledBatch:
    imgs, tgts = zip(*batch)
    images, masks = stack_images(list(imgs))
    return LabeledBatch(images, masks, list(tgts))


def collate_unlabeled(batch) -> ViewBatch:
    images, masks = stack_images(list(batch))
    return ViewBatch(images, masks, [])


class RepeatSampler(Sampler[int]):
    """Cycles through ``sampler`` forever, so the workers keep prefetching across epoch boundaries."""

    def __init__(self, sampler: Sampler[int]):
        self.sampler = sampler

    def __iter__(self):
        while True:
            yield from self.sampler


def build_loader(
    ds: Dataset, batch_size: int, cfg: SemiDETRConfig, collate_fn, sampler: Sampler[int] | None = None
) -> DataLoader:
    if len(ds) < batch_size:
        raise ValueError(f"Dataset has {len(ds)} images, fewer than batch size {batch_size} with drop_last=True")
    nw = cfg.num_workers
    return DataLoader(
        ds,
        batch_size=batch_size,
        sampler=RepeatSampler(sampler if sampler is not None else RandomSampler(ds)),
        drop_last=True,
        collate_fn=collate_fn,
        num_workers=nw,
        pin_memory=cfg.pin_memory,
        persistent_workers=cfg.persistent_workers and nw > 0,
        prefetch_factor=cfg.prefetch_factor if nw > 0 else None,
    )


class InfiniteIterator:
    """Endless iterator over a DataLoader; the underlying iterator is created lazily
    (so unlabeled workers are not spawned during burn-in)."""

    def __init__(self, loader: DataLoader):
        self.loader, self._it = loader, None

    def __iter__(self):
        return self

    def __next__(self):
        if self._it is None:
            self._it = iter(self.loader)
        try:
            return next(self._it)
        except StopIteration:
            self._it = iter(self.loader)
            return next(self._it)
