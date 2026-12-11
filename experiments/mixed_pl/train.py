"""MixPL experiment scaffold: https://arxiv.org/abs/2312.07006.

MixPL itself is not implemented: pseudo-label cache, pseudo Mixup, pseudo Mosaic,
and labeled resampling still need to be added. The default mode fails immediately
instead of producing a misleading MixPL run. Available baselines:

python experiments/mixed_pl/train.py --method supervised --labeled-ratio 0.1
python experiments/mixed_pl/train.py --method mean-teacher --labeled-ratio 0.1

Data splitting, external unlabeled folders, checkpointing and COCO val2017 mAP
are shared with the Semi-DETR experiment. The mean-teacher baseline filters
images without pseudo-labels and uses the existing DETR, not the paper's DINO.
Set the same ratio, seed, training budget and detector in both baselines.
For mean-teacher training, --burn-in-iters must be smaller than --total-iters.
When resuming, keep the same method, dataset and split options; checkpoints do
not verify them.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import math
from dataclasses import dataclass, fields

from components.semi_detr.semi_detr_data import LabeledDataset, UnlabeledDataset
from components.semi_detr.semi_detr_defs import SemiDETRConfig, Stage
from components.semi_detr.semi_detr_transform import SemiTransform
from components.utils.config import dump_yaml, load_yaml
from components.utils.logger import configure_logger, logger
from experiments.mixed_pl.model import MeanTeacher
from experiments.semi_detr.semi_detr_trainer import SemiDETRTrainer
from experiments.semi_detr.train import _parse_bool, build_datasets, build_detr, build_evaluator, build_labeled_base


@dataclass
class MixPLConfig(SemiDETRConfig):
    method: str = "mixpl"
    unsup_weight: float = 2.0
    output_dir: str = "runs/mixed_pl"


class MeanTeacherTrainer(SemiDETRTrainer):
    def _stage_label(self, stage: Stage) -> str:
        return "burn_in" if stage == Stage.BURN_IN else "mean_teacher"


def parse_args() -> MixPLConfig:
    parser = argparse.ArgumentParser(description="MixPL scaffold; MixPL itself is not yet implemented.")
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
        help="Choose a baseline; the default mixpl mode is not implemented.",
    )
    help_text = {
        "unlabeled_root": "External unlabeled images; omit to split the COCO train split.",
        "labeled_ratio": "Labeled fraction of the COCO train split (default: 0.1).",
        "split_seed": "Seed for the fixed COCO split (default: 42).",
        "burn_in_iters": "Supervised-only iterations before mean-teacher training.",
        "eval_interval": "Evaluate on COCO val2017 every N iterations and at the end.",
        "unsup_weight": "Weight of pseudo-label loss; 0 disables its contribution.",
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


def validate_config(cfg: MixPLConfig) -> None:
    if cfg.method not in ("mixpl", "supervised", "mean-teacher"):
        raise ValueError(f"Unknown method {cfg.method!r}")
    if cfg.method == "mixpl":
        raise NotImplementedError(
            "MixPL is a skeleton: pseudo-label cache, Mixup, Mosaic and labeled resampling are not implemented. "
            "Use --method supervised or --method mean-teacher for a baseline."
        )
    if cfg.image_size < 1:
        raise ValueError("image_size must be positive")
    if cfg.total_iters < 1 or cfg.burn_in_iters < 0:
        raise ValueError("total_iters must be positive and burn_in_iters must be non-negative")
    if min(cfg.log_interval, cfg.ckpt_interval, cfg.eval_interval) <= 0:
        raise ValueError("log_interval, ckpt_interval and eval_interval must be positive")
    if cfg.method == "mean-teacher" and cfg.burn_in_iters >= cfg.total_iters:
        raise ValueError("mean-teacher requires burn_in_iters < total_iters to train on unlabeled data")
    if cfg.method == "mean-teacher":
        if not 0 <= cfg.score_thr <= 1 or not 0 <= cfg.ema_decay <= 1:
            raise ValueError("score_thr and ema_decay must be between 0 and 1")
        if not math.isfinite(cfg.unsup_weight) or cfg.unsup_weight < 0:
            raise ValueError("unsup_weight must be finite and non-negative")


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
        raise ValueError("mean-teacher requires unlabeled data; set --labeled-ratio below 1 or --unlabeled-root")
    logger.info(
        "Method: %s (not MixPL); labeled=%d unlabeled=%d %s",
        cfg.method,
        len(labeled),
        len(unlabeled) if unlabeled is not None else 0,
        (
            f"external_unlabeled={cfg.unlabeled_root}{' (unused)' if cfg.method == 'supervised' else ''}"
            if cfg.unlabeled_root
            else f"labeled_ratio={cfg.labeled_ratio} split_seed={cfg.split_seed}"
        ),
    )
    transform = SemiTransform()
    trainer = MeanTeacherTrainer(
        MeanTeacher(build_detr(cfg), cfg),
        cfg,
        LabeledDataset(labeled, transform),
        UnlabeledDataset(unlabeled, transform, two_strong_views=False) if unlabeled is not None else None,
        evaluator=build_evaluator(cfg, labeled),
    )
    trainer.train()


if __name__ == "__main__":
    main()
