"""Training entry point: python -m experiments.grey2rgb.v1.train --data /path/to/images"""

import argparse
from dataclasses import asdict, fields
from pathlib import Path

import yaml
from components.definitions.train_config import TrainConfig
from components.utils.checkpoint_io import load_checkpoint
from components.utils.config import load_yaml
from components.utils.logger import configure_logger, logger

from .config import MODEL_PRESETS, ColorizationConfig, DataConfig, config_from_dict
from .trainer import Trainer


def _arg_type(field_type):
    return {"int": int, "float": float, "str": str}.get(str(field_type).split(" | ")[0], str)


def config_from_resume_or_yaml(args, stored):
    cfg = config_from_dict(stored) if stored is not None else load_yaml(args.path_config, ColorizationConfig)
    if args.preset:
        cfg.model.__dict__.update(MODEL_PRESETS[args.preset])
    for cls, section in ((DataConfig, cfg.data), (TrainConfig, cfg.train)):
        for field in fields(cls):
            value = getattr(args, field.name, None)
            if value is not None:
                setattr(section, field.name, value)
    for item in args.overrides:
        key, raw = item.split("=", 1)
        value = yaml.safe_load(raw)
        if value is None:
            value = raw
        for part in reversed(key.split(".")):
            value = {part: value}
        from .config import _update

        _update(cfg, value)
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--path-config",
        type=Path,
        default=Path("experiments/grey2rgb/default_grey2rgb.yaml"),
        help="YAML configuration (missing files are created with defaults)",
    )
    parser.add_argument("--preset", choices=MODEL_PRESETS)
    parser.add_argument("--data", nargs="+", help="training folders / .zip / .tar")
    parser.add_argument("--val-data", nargs="+")
    parser.add_argument("--output-dir")
    parser.add_argument("--resume", help="checkpoint to continue from (uses its stored config)")
    parser.add_argument("--set", nargs="*", default=[], metavar="section.key=value", dest="overrides")
    for cls in (DataConfig, TrainConfig):
        for field in fields(cls):
            if field.name in {"train_paths", "val_paths", "output_dir"}:
                continue
            flag = "--" + field.name.replace("_", "-")
            if str(field.type).split(" | ")[0] == "bool" or field.type is bool:
                parser.add_argument(
                    flag, nargs="?", const=True, type=lambda value: value.lower() in {"1", "true", "yes"}
                )
            else:
                parser.add_argument(flag, type=_arg_type(field.type))
                if field.name == "lr":
                    parser.add_argument("--learning-rate", dest="lr", type=float)
    args = parser.parse_args()

    if args.resume and (args.path_config != Path("experiments/grey2rgb/default_grey2rgb.yaml") or args.preset):
        parser.error("--resume uses the stored config; change single values with --set")
    stored = load_checkpoint(args.resume)["config"] if args.resume else None
    cfg = config_from_resume_or_yaml(args, stored)
    if args.data:
        cfg.data.train_paths = args.data
    if args.val_data:
        cfg.data.val_paths = args.val_data
    if args.output_dir:
        cfg.train.output_dir = args.output_dir

    configure_logger("colorization train", log_dir=cfg.train.output_dir)
    logger.info("Training setup:\n%s", yaml.safe_dump(asdict(cfg), sort_keys=False))

    Trainer(cfg, resume=args.resume).fit()


if __name__ == "__main__":
    main()
