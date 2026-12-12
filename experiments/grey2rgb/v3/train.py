"""Training entry point: python -m experiments.grey2rgb.v3.train --data /path/to/images"""

import argparse
from dataclasses import asdict, fields
from pathlib import Path

import yaml
from components.definitions.train_config import TrainConfig
from components.utils.checkpoint_io import load_checkpoint
from components.utils.config import load_yaml
from components.utils.logger import configure_logger, logger

from experiments.grey2rgb.v2.train import add_training_arguments, apply_train_arguments

from .config import (
    MODEL_PRESETS,
    ColorizationConfigV3,
    DataConfig,
    apply_overrides,
    config_from_dict,
    validate,
)
from .trainer import Trainer

DEFAULT_CONFIG = Path("experiments/grey2rgb/v3/default_grey2rgb_v3.yaml")


def config_from_resume_or_yaml(args, stored):
    cfg = config_from_dict(stored) if stored is not None else load_yaml(args.path_config, ColorizationConfigV3)
    if args.preset:
        cfg.model.__dict__.update(MODEL_PRESETS[args.preset])
    for cls, section in ((DataConfig, cfg.data), (TrainConfig, cfg.train)):
        for field in fields(cls):
            value = getattr(args, field.name, None)
            if value is not None:
                setattr(section, field.name, value)
    apply_overrides(cfg, args.overrides)
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--path-config", type=Path, default=DEFAULT_CONFIG, help="YAML (missing files are created with defaults)"
    )
    parser.add_argument("--preset", choices=MODEL_PRESETS)
    parser.add_argument("--data", nargs="+", help="training folders / .zip / .tar")
    parser.add_argument("--val-data", nargs="+")
    parser.add_argument("--output-dir")
    parser.add_argument("--init-from", help="warm start (weights only) from a v2, v1 or v3 checkpoint")
    parser.add_argument("--resume", help="checkpoint to continue from (uses its stored config)")
    parser.add_argument("--set", nargs="*", default=[], metavar="section.key=value", dest="overrides")
    add_training_arguments(parser)
    args = parser.parse_args()

    if args.resume and (args.path_config != DEFAULT_CONFIG or args.preset or args.init_from):
        parser.error("--resume uses the stored config; change single values with --set")
    stored = load_checkpoint(args.resume)["config"] if args.resume else None
    cfg = config_from_resume_or_yaml(args, stored)
    apply_train_arguments(args, cfg)
    validate(cfg)

    configure_logger("colorization v3 train", log_dir=cfg.train.output_dir)
    logger.info("Training setup:\n%s", yaml.safe_dump(asdict(cfg), sort_keys=False))

    Trainer(cfg, resume=args.resume).fit()


if __name__ == "__main__":
    main()
