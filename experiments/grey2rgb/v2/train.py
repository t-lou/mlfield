"""Training entry point: python -m experiments.grey2rgb.v2.train --data /path/to/images"""

import argparse
from dataclasses import asdict

import yaml

from components.utils.checkpoint_io import load_checkpoint
from components.utils.logger import configure_logger, logger

from .config import MODEL_PRESETS, load_config
from .trainer import Trainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="YAML config file")
    parser.add_argument("--preset", choices=MODEL_PRESETS)
    parser.add_argument("--data", nargs="+", help="training folders / .zip / .tar")
    parser.add_argument("--val-data", nargs="+")
    parser.add_argument("--output-dir")
    parser.add_argument(
        "--init-from", help="warm start (weights only) from a v1 checkpoint or a v2 pretrain checkpoint"
    )
    parser.add_argument("--resume", help="checkpoint to continue from (uses its stored config)")
    parser.add_argument("--set", nargs="*", default=[], metavar="section.key=value", dest="overrides")
    args = parser.parse_args()

    if args.resume and (args.config or args.preset or args.init_from):
        parser.error("--resume uses the stored config; change single values with --set")
    stored = load_checkpoint(args.resume)["config"] if args.resume else None
    cfg = load_config(
        args.config or ("experiments/grey2rgb/v2/configs/full.yaml" if stored is None else None),
        args.preset,
        args.overrides,
        base=stored,
    )
    if args.data:
        cfg.data.train_paths = args.data
    if args.val_data:
        cfg.data.val_paths = args.val_data
    if args.output_dir:
        cfg.train.output_dir = args.output_dir
    if args.init_from:
        cfg.train.init_from = args.init_from

    configure_logger("colorization v2 train", log_dir=cfg.train.output_dir)
    logger.info("Training setup:\n%s", yaml.safe_dump(asdict(cfg), sort_keys=False))

    Trainer(cfg, resume=args.resume).fit()


if __name__ == "__main__":
    main()
