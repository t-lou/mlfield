"""Builds the train / validation datasets from the experiment config."""

import bisect

import torch
from components.dataset.gaze_dataset import GazeDataset, SampleFormat, build_gaze_dataset, gaze_collate
from components.utils.logger import logger
from torch.utils.data import DataLoader

from .config import DataConfig


class KeyedDataset(torch.utils.data.Dataset):
    """Accepts ``(pass, position)`` keys of ``ResumableBatchSampler`` as well as plain indices."""

    def __init__(self, base: torch.utils.data.Dataset):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, key):
        return self.base[key[1] if isinstance(key, tuple) else key]

    def __getitems__(self, keys):
        indices = [key[1] if isinstance(key, tuple) else key for key in keys]
        if hasattr(self.base, "__getitems__"):
            return self.base.__getitems__(indices)
        return [self.base[index] for index in indices]


class ConcatGazeDataset(torch.utils.data.ConcatDataset):
    """``ConcatDataset`` with batched reads: one ``__getitems__`` call per member keeps the threaded loading."""

    def __getitems__(self, indices: list[int]):
        groups: dict[int, tuple[list[int], list[int]]] = {}  # member -> (positions in batch, member indices)
        for position, index in enumerate(indices):
            member = bisect.bisect_right(self.cumulative_sizes, index)
            offset = index - (self.cumulative_sizes[member - 1] if member else 0)
            positions, offsets = groups.setdefault(member, ([], []))
            positions.append(position)
            offsets.append(offset)
        out = [None] * len(indices)
        for member, (positions, offsets) in groups.items():
            dataset = self.datasets[member]
            items = dataset.__getitems__(offsets) if hasattr(dataset, "__getitems__") else [dataset[i] for i in offsets]
            for position, item in zip(positions, items):
                out[position] = item
        return out


def build_source(source: dict, cfg: DataConfig) -> GazeDataset:
    kwargs = dict(source)
    name, root = kwargs.pop("name"), kwargs.pop("root")
    if kwargs.get("held_out") is None:
        kwargs.pop("held_out", None)  # GazeCapture has no such argument
    fmt = SampleFormat(cfg.image_size, cfg.grid_size, cfg.return_uint8)
    return build_gaze_dataset(name, root, sample_format=fmt, prefetch_threads=cfg.prefetch_threads, **kwargs)


def build_concat(sources: list[dict], cfg: DataConfig) -> torch.utils.data.Dataset:
    if not sources:
        raise ValueError("No data sources configured (data.train_sources / data.val_sources)")
    datasets = [build_source(source, cfg) for source in sources]
    for source, dataset in zip(sources, datasets):
        if not len(dataset):
            raise ValueError(f"Data source contains no usable gaze samples: {source}")
    return datasets[0] if len(datasets) == 1 else ConcatGazeDataset(datasets)


def build_datasets(cfg: DataConfig) -> tuple[torch.utils.data.Dataset, torch.utils.data.Dataset]:
    if cfg.max_train_samples < 0 or cfg.max_val_samples < 0:
        raise ValueError("max_train_samples and max_val_samples must be non-negative")
    if cfg.prefetch_threads < 1:
        raise ValueError("data.prefetch_threads must be at least 1")
    train_set = build_concat(cfg.train_sources, cfg)
    val_set = build_concat(cfg.val_sources, cfg)
    if cfg.max_train_samples and len(train_set) > cfg.max_train_samples:
        train_set = torch.utils.data.Subset(train_set, range(cfg.max_train_samples))
    if cfg.max_val_samples and len(val_set) > cfg.max_val_samples:
        # fixed, evenly spread subset so that validation numbers are comparable between steps
        step = len(val_set) / cfg.max_val_samples
        val_set = torch.utils.data.Subset(val_set, [int(i * step) for i in range(cfg.max_val_samples)])
    logger.info(f"Data: {len(train_set)} train, {len(val_set)} val samples")
    return KeyedDataset(train_set), val_set


def build_val_loader(dataset, batch_size: int, num_workers: int, prefetch_factor: int = 2) -> DataLoader:
    """Workers stay alive between validations (they would otherwise be re-spawned every time)."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        collate_fn=gaze_collate,
    )
