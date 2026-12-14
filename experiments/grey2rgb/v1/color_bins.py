"""Glue between the v1/v2 experiments and ``components.colorization``: enabled by ``loss.kind: color_bins``."""

from pathlib import Path

import torch
from components.colorization.color import split_batch
from components.colorization.color_bins import (
    BinnedColorizer,
    ColorBinLoss,
    ColorBins,
    subsample,
    use_bin_head,
)
from components.dataset.crop_dataset import collate_skip_broken
from components.utils.logger import logger
from components.utils.train_utils import to_float
from torch.utils.data import DataLoader

LOSS_KINDS = ("regression", "color_bins")


def uses_color_bins(loss_cfg) -> bool:
    if loss_cfg.kind not in LOSS_KINDS:
        raise ValueError(f"loss.kind must be one of {LOSS_KINDS}, got {loss_cfg.kind!r}")
    return loss_cfg.kind == "color_bins"


def adapt_model(net, loss_cfg):
    """Replace the two-channel regression head by the classification head (no-op for regression)."""
    if uses_color_bins(loss_cfg):
        if loss_cfg.bin_stride not in (1, 2, 4, 8):
            raise ValueError("loss.bin_stride must be 1, 2, 4 or 8")
        use_bin_head(net, ColorBins(loss_cfg.bin_size).size, loss_cfg.bin_stride)
    return net


def inference_model(net, loss_cfg):
    """The model with the L -> ab / 110 contract, for validation, evaluation and colorization."""
    if not uses_color_bins(loss_cfg):
        return net
    bins = ColorBins(loss_cfg.bin_size).to(next(net.parameters()).device)
    return BinnedColorizer(net, bins, loss_cfg.temperature, loss_cfg.bin_stride).eval()


def build_bin_loss(loss_cfg, train_set, data_cfg, train_cfg, device, output_dir: Path) -> ColorBinLoss:
    """The color prior comes from a fixed random subset of the training images; it is cached in the run folder."""
    bins = ColorBins(loss_cfg.bin_size).to(device)
    cache = output_dir / "color_prior.pt"
    if cache.exists():
        prior = torch.load(cache, map_location=device, weights_only=True)
        if len(prior) != bins.size:
            raise ValueError(f"{cache} was made with another loss.bin_size: delete it")
    else:
        count = min(loss_cfg.prior_images, len(train_set))
        indices = torch.randperm(len(train_set), generator=torch.Generator().manual_seed(train_cfg.seed))[:count]
        logger.info(f"Estimating the color prior from {count} training images")
        loader = DataLoader(
            train_set,
            batch_size=train_cfg.batch_size,
            sampler=indices.tolist(),  # int keys: center crops
            num_workers=train_cfg.num_workers,
            collate_fn=collate_skip_broken,
        )
        prior = torch.zeros(bins.size, device=device)
        for batch in loader:
            if batch is None:
                continue
            _, ab = split_batch(to_float(batch, device), data_cfg.gray_mode)
            ab = ab[ab.norm(dim=1).mean(dim=(1, 2)) >= loss_cfg.min_image_chroma]
            if len(ab):
                prior += bins.histogram(subsample(ab, loss_cfg.bin_stride))
        if prior.sum() == 0:
            raise RuntimeError("No color images to estimate the color prior from")
        torch.save(prior.cpu(), cache)
    return ColorBinLoss(bins, prior, loss_cfg.rebalance, loss_cfg.bin_stride, loss_cfg.min_image_chroma)
