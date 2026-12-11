"""Datasets, collate and loaders.

Base datasets are yours: ``base[i] -> (image CHW float [0,1], target)`` for labeled data
(target = {"boxes": [N,4] cxcywh normalized, "labels": [N]}) and ``image`` or ``(image, _)`` for
unlabeled data. Resizing / multi-scale belongs into the base dataset.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Sampler

from components.semi_detr.data_types import LabeledBatch, UnlabeledBatch, ViewBatch
from components.semi_detr.semi_detr_defs import SemiDETRConfig
from components.semi_detr.semi_detr_transform import SemiTransform


class LabeledDataset(Dataset):
    def __init__(self, base: Dataset, transform: SemiTransform):
        self.base, self.tf = base, transform

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img, tgt = self.base[i]
        return self.tf.labeled(img, tgt)


class UnlabeledDataset(Dataset):
    def __init__(self, base: Dataset, transform: SemiTransform, two_strong_views: bool = True):
        self.base, self.tf, self.two = base, transform, two_strong_views

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x = self.base[i]
        img = x[0] if isinstance(x, (tuple, list)) else x
        views = {"weak": self.tf.weak(img), "strong": self.tf.strong(img)}
        if self.two:
            views["strong2"] = self.tf.strong(img)
        return views


def pad_images(imgs: list[Tensor]) -> tuple[Tensor, Tensor]:
    H = max(i.shape[1] for i in imgs)
    W = max(i.shape[2] for i in imgs)
    out = imgs[0].new_zeros(len(imgs), 3, H, W)
    mask = torch.ones(len(imgs), H, W, dtype=torch.bool)
    for k, im in enumerate(imgs):
        out[k, :, : im.shape[1], : im.shape[2]] = im
        mask[k, : im.shape[1], : im.shape[2]] = False
    return out, mask


def collate_labeled(batch) -> LabeledBatch:
    imgs, tgts = zip(*batch)
    images, masks = pad_images(list(imgs))
    return LabeledBatch(images, masks, list(tgts))


def collate_unlabeled(batch) -> UnlabeledBatch:
    def view(name: str) -> ViewBatch | None:
        if name not in batch[0]:
            return None
        imgs, metas = zip(*[s[name] for s in batch])
        images, masks = pad_images(list(imgs))
        return ViewBatch(images, masks, list(metas))

    return UnlabeledBatch(view("weak"), view("strong"), view("strong2"))


def build_loader(
    ds: Dataset, batch_size: int, cfg: SemiDETRConfig, collate_fn, sampler: Sampler[int] | None = None
) -> DataLoader:
    if len(ds) < batch_size:
        raise ValueError(f"Dataset has {len(ds)} images, fewer than batch size {batch_size} with drop_last=True")
    nw = cfg.num_workers
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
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
