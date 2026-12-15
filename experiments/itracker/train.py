"""Training entry point: python -m experiments.itracker.train --gazecapture /path/to/GazeCapture"""

import argparse
from dataclasses import asdict
from pathlib import Path

import yaml
from components.utils.checkpoint_io import load_checkpoint
from components.utils.config import load_yaml
from components.utils.logger import configure_logger, logger

from .config import ITrackerExperimentConfig, config_from_dict, parse_overrides
from .trainer import Trainer

DEFAULT_CONFIG = Path("experiments/itracker/default_itracker.yaml")


def add_source_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("--gazecapture", help="GazeCapture root (folders 00002, 00003, ...)")
    parser.add_argument("--mpiigaze", help="MPIIGaze root (contains Data/Original)")
    parser.add_argument("--held-out", nargs="+", help="MPIIGaze participants used as validation / test set")


def sources_from_args(args, gazecapture_split: str, mpii_split: str) -> list[dict]:
    sources = []
    if args.gazecapture:
        sources.append({"name": "gazecapture", "root": args.gazecapture, "split": gazecapture_split})
    if args.mpiigaze:
        sources.append({"name": "mpiigaze", "root": args.mpiigaze, "split": mpii_split, "held_out": args.held_out})
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--path-config", type=Path, default=DEFAULT_CONFIG, help="YAML (created with defaults if missing)"
    )
    add_source_arguments(parser)
    parser.add_argument("--output-dir")
    parser.add_argument("--resume", help="checkpoint to continue from (uses its stored config)")
    parser.add_argument("--set", nargs="*", default=[], metavar="section.key=value", dest="overrides")
    args = parser.parse_args()

    if args.resume and args.path_config != DEFAULT_CONFIG:
        parser.error("--resume uses the stored config; change single values with --set")
    if args.resume:
        cfg = config_from_dict(load_checkpoint(args.resume)["config"])
    else:
        cfg = load_yaml(args.path_config, ITrackerExperimentConfig)
    if args.gazecapture or args.mpiigaze:
        cfg.data.train_sources = sources_from_args(args, "train", "train")
        cfg.data.val_sources = sources_from_args(args, "val", "test")
    if args.output_dir:
        cfg.train.output_dir = args.output_dir
    parse_overrides(cfg, args.overrides)

    configure_logger("itracker train", log_dir=cfg.train.output_dir)
    logger.info("Training setup:\n%s", yaml.safe_dump(asdict(cfg), sort_keys=False))
    Trainer(cfg, resume=args.resume).fit()


if __name__ == "__main__":
    main()
