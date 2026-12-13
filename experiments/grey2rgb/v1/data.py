"""Builds the train and validation datasets from the experiment config."""

from components.dataset.crop_dataset import CropDataset, ResizeShorterSide, hash_split, sample_keys, stable_hash
from components.dataset.image_only_dataset import ImageOnlyDataset
from components.utils.logger import logger

from .config import DataConfig


def build_datasets(cfg: DataConfig, seed: int) -> tuple[CropDataset, CropDataset]:
    if not cfg.train_paths:
        raise ValueError("data.train_paths is empty")
    if cfg.resize_size < cfg.image_size:
        raise ValueError("data.resize_size must be >= data.image_size")
    transform = ResizeShorterSide(cfg.resize_size)
    base = ImageOnlyDataset(cfg.train_paths, transform, cfg.prefetch_threads)
    keys = sample_keys(base)

    if cfg.val_paths:
        val_base = ImageOnlyDataset(cfg.val_paths, transform, cfg.prefetch_threads)
        val_keys = sample_keys(val_base)
        train_idx, val_idx = list(range(len(base))), list(range(len(val_base)))
    else:
        val_base, val_keys = base, keys
        train_idx, val_idx = hash_split(keys, cfg.val_fraction)

    if not train_idx or not val_idx:
        raise ValueError(f"Empty split: {len(train_idx)} train, {len(val_idx)} val images")
    # Hash order gives a mixed, reproducible subset across all sources.
    val_idx.sort(key=lambda i: stable_hash(val_keys[i]))
    if cfg.max_val_images:
        val_idx = val_idx[: cfg.max_val_images]
    logger.info(f"Split: {len(train_idx)} train, {len(val_idx)} val images")

    train_set = CropDataset(base, train_idx, cfg.image_size, seed, cfg.hflip, min_scale=cfg.crop_scale_min)
    val_set = CropDataset(val_base, val_idx, cfg.image_size, substitute=False)
    return train_set, val_set
