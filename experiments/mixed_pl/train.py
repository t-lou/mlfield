"""MixPL experiment: https://arxiv.org/abs/2312.07006.

The default method uses pseudo Mixup with the previous iteration's strong views,
four-image pseudo Mosaic, and category-frequency labeled resampling.

python experiments/mixed_pl/train.py --path-config experiments/mixed_pl/mixed_pl_10.yaml --method mixpl
python experiments/mixed_pl/train.py --path-config experiments/mixed_pl/mixed_pl_10.yaml --method supervised
python experiments/mixed_pl/train.py --path-config experiments/mixed_pl/mixed_pl_10.yaml --method mean-teacher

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
Set --resample-power 0 to disable resampling. Use --resample-baselines true to
match MixPL's labeled sampling in supervised and mean-teacher baselines.
Set the same ratio, split seed, training seed, training budget and detector in
both baselines. The split seed alone does not seed training.
For example, compare the longer-burn-in configuration with a supervised run:

python experiments/mixed_pl/train.py --path-config experiments/mixed_pl/mixed_pl_10.yaml
python experiments/mixed_pl/train.py --path-config experiments/mixed_pl/mixed_pl_10.yaml --burn-in-iters 30000 --output-dir runs/mixed_pl_10_short_burn_in
python experiments/mixed_pl/train.py --path-config experiments/mixed_pl/mixed_pl_10.yaml --method supervised --resample-baselines true --output-dir runs/mixed_pl_10_supervised

The 60k burn-in and 90k MixPL iterations are an experiment, not a guarantee of
improvement. The 30k control and supervised baseline above share the same 150k
total budget and learning-rate schedule. Compare their validation curves and
pseudo-label quality; do not initialize the 10% run from the 90% labeled model.
Use the corresponding 90% config and separate output directories for that split.
Deformable DETR (multi-scale deformable attention, converges in far fewer epochs) is an option for every
method: add --detr-attention deformable (see --deformable-levels / --deformable-points / --box-refine /
--aux-loss). Keep it identical when resuming; fewer --deformable-levels is faster.
The experimental --detr-loss-recipe improved changes both supervised and
pseudo-label set losses (background class weight 0.1 and summed L1 coordinates).
Compare it with legacy at the same seed and budget, including a supervised-only
baseline. It is not a validated AP improvement. Do not select thresholds using
hidden annotations from the unlabeled training subset for model training.
For teacher training, --burn-in-iters must be smaller than --total-iters.
When resuming, keep the same method, dataset and split options; checkpoints do
not verify the dataset or split or restore random-number-generator state.
Raise the open-file limit (e.g. ulimit -Sn 65536)
when using large detection batches with worker prefetching.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import math
import random
from collections import Counter
from dataclasses import dataclass, fields

import numpy as np
import torch
from components.semi_detr.checkpoint import read_run_config, validate_resume_architecture
from components.semi_detr.detr_adapter import DeTrAdapter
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
    detr_loss_recipe: str = "legacy"
    resample_power: float = 0.5
    resample_baselines: bool = False
    train_seed: int | None = None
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
        help="Path to an existing YAML configuration.",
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
        "resample_baselines": "Apply the same labeled resampling to supervised and mean-teacher baselines.",
        "train_seed": "Seed training randomness separately from the dataset split (default: unset).",
        "detr_loss_recipe": "Set loss recipe: legacy or experimental improved.",
        "detr_attention": "standard, or deformable for Deformable DETR (much faster convergence; see deformable_*).",
        "deformable_levels": "Deformable: pyramid levels 1-4 (default: 2 = strides 16/32; 3 adds stride 8, ~4x slower).",
        "deformable_points": "Deformable: sampled points per head and level (default: 4).",
        "box_refine": "Deformable: refine boxes layer by layer (default: true).",
        "aux_loss": "Deformable: one-to-one set loss on every decoder layer (default: true).",
        "deformable_low_memory": "Deformable: recompute sampling in backward; less memory, slower, torch impl (default: false).",
        "deformable_impl": "Deformable: kernels = prebuilt hub CUDA kernel (default, pip install kernels, no fallback); torch = pure PyTorch (slower, explicit).",
    }
    names = {
        "detr_variant",
        "detr_attention",
        "deformable_levels",
        "deformable_points",
        "box_refine",
        "aux_loss",
        "deformable_low_memory",
        "deformable_impl",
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
        "resample_baselines",
        "train_seed",
        "detr_loss_recipe",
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
    if not config_path.is_file():
        parser.error(f"configuration file not found: {config_path}")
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
    if cfg.method == "mixpl" and cfg.image_size < 2:
        raise ValueError("MixPL requires image_size of at least two pixels")


def validate_config(cfg: MixPLConfig) -> None:
    if cfg.method not in ("mixpl", "supervised", "mean-teacher"):
        raise ValueError(f"Unknown method {cfg.method!r}")
    if cfg.detr_loss_recipe not in ("legacy", "improved"):
        raise ValueError("detr_loss_recipe must be 'legacy' or 'improved'")
    if cfg.image_size < 1:
        raise ValueError("image_size must be positive")
    if cfg.total_iters < 1 or cfg.burn_in_iters < 0:
        raise ValueError("total_iters must be positive and burn_in_iters must be non-negative")
    if min(cfg.log_interval, cfg.ckpt_interval, cfg.eval_interval) <= 0:
        raise ValueError("log_interval, ckpt_interval and eval_interval must be positive")
    if (cfg.method == "mixpl" or cfg.resample_baselines) and not 0 <= cfg.resample_power <= 1:
        raise ValueError("resample_power must be between 0 and 1")
    if cfg.train_seed is not None and not 0 <= cfg.train_seed < 2**32:
        raise ValueError("train_seed must be between 0 and 2**32 - 1")
    if cfg.method != "supervised":
        _validate_teacher_config(cfg)


def validate_resume_loss(cfg: MixPLConfig) -> None:
    if not cfg.resume:
        return
    saved = read_run_config(Path(cfg.resume))
    if not saved and cfg.detr_loss_recipe != "legacy":
        raise ValueError("Resume with an improved DETR loss requires the checkpoint's run config")
    if saved.get("detr_loss_recipe", "legacy") != cfg.detr_loss_recipe:
        raise ValueError("Resume requires the same DETR loss recipe as the checkpoint's run config")


def build_mixpl_detector(cfg: MixPLConfig) -> DeTrAdapter:
    detector = build_detr(cfg)
    if cfg.detr_loss_recipe == "improved":
        detector.criterion_impl.background_weight = 0.1
        detector.criterion_impl.bbox_coordinate_sum = True
    return detector


def main() -> None:
    cfg = parse_args()
    validate_config(cfg)
    validate_resume_loss(cfg)
    validate_resume_architecture(cfg)
    if cfg.train_seed is not None:
        random.seed(cfg.train_seed)
        np.random.seed(cfg.train_seed)
        torch.manual_seed(cfg.train_seed)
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
    if (cfg.method == "mixpl" or cfg.resample_baselines) and cfg.resample_power > 0:
        factors = labeled_repeat_factors(labeled, cfg.resample_power)
        sampler = WeightedRandomSampler(factors, num_samples=len(labeled), replacement=True)
        logger.info("Labeled resampling: power=%.2f repeat_factor_max=%.3f", cfg.resample_power, factors.max())
    # MixPL strong views (paper appendix): 1-20 erased patches, each side 0-10% of the image
    transform = SemiTransform(n=(1, 20), side=(0.0, 0.1), p=1.0)
    model_type = MixedPseudoLabels if cfg.method == "mixpl" else MeanTeacher
    detector = build_mixpl_detector(cfg)
    logger.info("DETR loss recipe: %s", cfg.detr_loss_recipe)
    trainer = MeanTeacherTrainer(
        model_type(detector, cfg),
        cfg,
        LabeledDataset(labeled, transform),
        UnlabeledDataset(unlabeled, transform, two_strong_views=False) if unlabeled is not None else None,
        evaluator=build_evaluator(cfg, labeled),
        labeled_sampler=sampler,
    )
    trainer.train()


if __name__ == "__main__":
    main()
