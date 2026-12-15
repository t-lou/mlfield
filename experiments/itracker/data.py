"""Builds the train / validation datasets from the experiment config."""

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
    return datasets[0] if len(datasets) == 1 else torch.utils.data.ConcatDataset(datasets)


def build_datasets(cfg: DataConfig) -> tuple[torch.utils.data.Dataset, torch.utils.data.Dataset]:
    train_set = build_concat(cfg.train_sources, cfg)
    val_set = build_concat(cfg.val_sources, cfg)
    if cfg.max_val_samples and len(val_set) > cfg.max_val_samples:
        # fixed, evenly spread subset so that validation numbers are comparable between steps
        step = len(val_set) / cfg.max_val_samples
        val_set = torch.utils.data.Subset(val_set, [int(i * step) for i in range(cfg.max_val_samples)])
    logger.info(f"Data: {len(train_set)} train, {len(val_set)} val samples")
    return KeyedDataset(train_set), val_set


def build_val_loader(dataset, batch_size: int, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=gaze_collate,
    )
