"""MixPL experiment: https://arxiv.org/abs/2312.07006.

The default method uses pseudo Mixup with the previous iteration's strong views,
four-image pseudo Mosaic, and category-frequency labeled resampling.

python experiments/mixed_pl/train.py --method mixpl --labeled-ratio 0.1
python experiments/mixed_pl/train.py --method supervised --labeled-ratio 0.1
python experiments/mixed_pl/train.py --method mean-teacher --labeled-ratio 0.1

Data splitting, external unlabeled folders, checkpointing and COCO val2017 mAP
are shared with the Semi-DETR experiment. Both teacher methods filter images
without pseudo-labels. This uses the existing fixed-resolution DETR, not the
paper's DINO or multiscale Mosaic recipe: Mixup is 50:50 and Mosaic fills a 2x2
grid at the input resolution. After a cache warm-up step, B strong images produce
B Mixup images plus ceil(B/4) mosaics. The previous strong batch stays on the
training device and is included (on CPU) in checkpoints. Logged pseudo counts/confidence describe the raw
teacher predictions before mixing, not duplicated targets in the mixed images.
erase_dropped counts pseudo boxes removed per iteration because more than 70% of
them was covered by random erasing (both teacher methods).
Labeled sampling uses replacement with weights max_c (1/f(c))**resample_power;
f(c) counts images in the labeled subset, not instances or the full train split.
Set --resample-power 0 to disable resampling. Other methods never resample.
Set the same ratio, seed, training budget and detector in both baselines.
For teacher training, --burn-in-iters must be smaller than --total-iters.
When resuming, keep the same method, dataset and split options; checkpoints do
not verify the dataset or split. Raise the open-file limit (e.g. ulimit -Sn 65536)
when using large detection batches with worker prefetching.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import math
from collections import Counter
from dataclasses import dataclass, fields

import torch
from components.semi_detr.semi_detr_data import LabeledDataset, UnlabeledDataset
from components.semi_detr.semi_detr_defs import SemiDETRConfig, Stage
from components.semi_detr.semi_detr_transform import SemiTransform
from components.utils.config import dump_yaml, load_yaml
from components.utils.logger import configure_logger, logger
from experiments.mixed_pl.model import MeanTeacher, MixedPseudoLabels
from experiments.semi_detr.semi_detr_trainer import SemiDETRTrainer
from experiments.semi_detr.train import (
    _COCOLabeledBase,
    _parse_bool,
    build_datasets,
    build_detr,
    build_evaluator,
    build_labeled_base,
)
from torch.utils.data import Dataset, Subset, WeightedRandomSampler


@dataclass
class MixPLConfig(SemiDETRConfig):
    method: str = "mixpl"
    resample_power: float = 0.5
    unsup_weight: float = 2.0
    output_dir: str = "runs/mixed_pl"


class MeanTeacherTrainer(SemiDETRTrainer):
    def _stage_label(self, stage: Stage) -> str:
        if stage == Stage.BURN_IN:
            return "burn_in"
        return "mixpl" if isinstance(self.model, MixedPseudoLabels) else "mean_teacher"


def labeled_repeat_factors(dataset: Dataset, power: float) -> torch.Tensor:
    """Image-level max inverse-frequency factors from the selected annotations only."""
    if not 0 <= power <= 1:
        raise ValueError("resample_power must be between 0 and 1")
    if power == 0:
        return torch.ones(len(dataset), dtype=torch.float64)
    base = dataset.dataset if isinstance(dataset, Subset) else dataset
    if not isinstance(base, _COCOLabeledBase):
        raise TypeError("Expected a COCO labeled dataset to compute repeat factors")
    indices = dataset.indices if isinstance(dataset, Subset) else range(len(dataset))
    categories = [base.dataset.get_category_indices(int(i)) for i in indices]
    counts = Counter(category for image_categories in categories for category in image_categories)
    return torch.tensor(
        [
            max(((len(dataset) / counts[c]) ** power for c in image_categories), default=1.0)
            for image_categories in categories
        ],
        dtype=torch.float64,
    )


def parse_args() -> MixPLConfig:
    parser = argparse.ArgumentParser(description="Train MixPL or supervised / mean-teacher baselines.")
    parser.add_argument(
        "--path-config",
        type=Path,
        default=Path("experiments/mixed_pl/default_mixed_pl.yaml"),
        help="Path to YAML configuration (missing files are created with defaults).",
    )
    parser.add_argument(
        "--method",
        choices=("mixpl", "supervised", "mean-teacher"),
        default=None,
        help="Training method (default: mixpl).",
    )
    help_text = {
        "unlabeled_root": "External unlabeled images; omit to split the COCO train split.",
        "labeled_ratio": "Labeled fraction of the COCO train split (default: 0.1).",
        "split_seed": "Seed for the fixed COCO split (default: 42).",
        "burn_in_iters": "Supervised-only iterations before mean-teacher training.",
        "eval_interval": "Evaluate on COCO val2017 every N iterations and at the end.",
        "unsup_weight": "Weight of pseudo-label loss; 0 disables its contribution.",
        "resample_power": "Labeled inverse-frequency sampling exponent in [0, 1]; 0 disables it (default: 0.5).",
    }
    names = {
        "detr_variant",
        "gradient_checkpointing",
        "num_classes",
        "data_root",
        "labeled_split",
        "unlabeled_root",
        "labeled_ratio",
        "split_seed",
        "image_size",
        "batch_labeled",
        "batch_unlabeled",
        "num_workers",
        "prefetch_factor",
        "pin_memory",
        "persistent_workers",
        "burn_in_iters",
        "total_iters",
        "warmup_iters",
        "lr",
        "weight_decay",
        "grad_clip",
        "amp",
        "split_backward",
        "ema_decay",
        "score_thr",
        "unsup_weight",
        "log_interval",
        "ckpt_interval",
        "eval_interval",
        "eval_batch_size",
        "output_dir",
        "resume",
        "resample_power",
    }
    for f in fields(MixPLConfig):
        if f.name not in names:
            continue
        flag = "--" + f.name.replace("_", "-")
        kind = str(f.type).split(" | ")[0]
        value_type = {"bool": _parse_bool, "int": int, "float": float, "str": str}[kind]
        parser.add_argument(flag, type=value_type, default=None, help=help_text.get(f.name))
    args = vars(parser.parse_args())
    config_path = args.pop("path_config")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = load_yaml(config_path, MixPLConfig)
    for name, value in args.items():
        if value is not None:
            setattr(cfg, name, value)
    return cfg


def _validate_teacher_config(cfg: MixPLConfig) -> None:
    if cfg.burn_in_iters >= cfg.total_iters:
        raise ValueError(f"{cfg.method} requires burn_in_iters < total_iters to train on unlabeled data")
    if not 0 <= cfg.score_thr <= 1 or not 0 <= cfg.ema_decay <= 1:
        raise ValueError("score_thr and ema_decay must be between 0 and 1")
    if not math.isfinite(cfg.unsup_weight) or cfg.unsup_weight < 0:
        raise ValueError("unsup_weight must be finite and non-negative")
    if cfg.method == "mixpl":
        if cfg.image_size < 2:
            raise ValueError("MixPL requires image_size of at least two pixels")
        if not 0 <= cfg.resample_power <= 1:
            raise ValueError("resample_power must be between 0 and 1")


def validate_config(cfg: MixPLConfig) -> None:
    if cfg.method not in ("mixpl", "supervised", "mean-teacher"):
        raise ValueError(f"Unknown method {cfg.method!r}")
    if cfg.image_size < 1:
        raise ValueError("image_size must be positive")
    if cfg.total_iters < 1 or cfg.burn_in_iters < 0:
        raise ValueError("total_iters must be positive and burn_in_iters must be non-negative")
    if min(cfg.log_interval, cfg.ckpt_interval, cfg.eval_interval) <= 0:
        raise ValueError("log_interval, ckpt_interval and eval_interval must be positive")
    if cfg.method != "supervised":
        _validate_teacher_config(cfg)


def main() -> None:
    cfg = parse_args()
    validate_config(cfg)
    configure_logger("mixed_pl", log_dir=cfg.output_dir)
    dump_yaml(cfg, Path(cfg.output_dir) / "config.yaml")
    logger.info("Config: %s", cfg)
    if cfg.method == "supervised" and cfg.unlabeled_root:
        labeled, unlabeled = build_labeled_base(cfg), None
    else:
        labeled, unlabeled = build_datasets(cfg)
    if cfg.method == "supervised":
        unlabeled = None
    elif unlabeled is None:
        raise ValueError(f"{cfg.method} requires unlabeled data; set --labeled-ratio below 1 or --unlabeled-root")
    logger.info(
        "Method: %s%s; labeled=%d unlabeled=%d %s",
        cfg.method,
        "" if cfg.method == "mixpl" else " (not MixPL)",
        len(labeled),
        len(unlabeled) if unlabeled is not None else 0,
        (
            f"external_unlabeled={cfg.unlabeled_root}{' (unused)' if cfg.method == 'supervised' else ''}"
            if cfg.unlabeled_root
            else f"labeled_ratio={cfg.labeled_ratio} split_seed={cfg.split_seed}"
        ),
    )
    sampler = None
    if cfg.method == "mixpl" and cfg.resample_power > 0:
        factors = labeled_repeat_factors(labeled, cfg.resample_power)
        sampler = WeightedRandomSampler(factors, num_samples=len(labeled), replacement=True)
        logger.info("Labeled resampling: power=%.2f repeat_factor_max=%.3f", cfg.resample_power, factors.max())
    # MixPL strong views (paper appendix): 1-20 erased patches, each side 0-10% of the image
    transform = SemiTransform(n=(1, 20), side=(0.0, 0.1), p=1.0)
    model_type = MixedPseudoLabels if cfg.method == "mixpl" else MeanTeacher
    trainer = MeanTeacherTrainer(
        model_type(build_detr(cfg), cfg),
        cfg,
        LabeledDataset(labeled, transform),
        UnlabeledDataset(unlabeled, transform, two_strong_views=False) if unlabeled is not None else None,
        evaluator=build_evaluator(cfg, labeled),
        labeled_sampler=sampler,
    )
    trainer.train()


if __name__ == "__main__":
    main()
