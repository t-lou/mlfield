"""Training entry point shared by v1, v2 and v3: config file, flags for every data / train field, overrides."""

import argparse
from collections.abc import Callable
from dataclasses import fields
from pathlib import Path

from components.definitions.train_config import TrainConfig
from components.utils.checkpoint_io import load_checkpoint
from components.utils.config import apply_overrides, load_yaml, update_config
from components.utils.run import setup_run

from experiments.grey2rgb.v1.config import DataConfig

# Fields that have their own, differently shaped flag (--data, --val-data, --output-dir, --init-from).
_OWN_FLAGS = {"train_paths", "val_paths", "output_dir", "init_from"}


def _arg_type(field_type):
    return {"int": int, "float": float, "str": str}.get(str(field_type).split(" | ")[0], str)


def add_training_arguments(parser: argparse.ArgumentParser):
    """One ``--field-name`` flag per ``DataConfig`` / ``TrainConfig`` field (``None`` = keep the config value)."""
    for cls in (DataConfig, TrainConfig):
        for field in fields(cls):
            if field.name in _OWN_FLAGS:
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


def config_from_resume_or_yaml(args, stored, config_cls, config_from_dict: Callable, presets: dict):
    """Stored checkpoint config on resume, else the YAML file (created with defaults if missing); then
    preset < field flags < ``--set`` overrides."""
    cfg = config_from_dict(stored) if stored is not None else load_yaml(args.path_config, config_cls)
    if args.preset:
        update_config(cfg.model, presets[args.preset])
    for cls, section in ((DataConfig, cfg.data), (TrainConfig, cfg.train)):
        for field in fields(cls):
            value = getattr(args, field.name, None)
            if value is not None:
                setattr(section, field.name, value)
    apply_overrides(cfg, args.overrides)
    return cfg


def train_main(
    doc: str,
    run_name: str,
    default_config: Path,
    config_cls,
    config_from_dict: Callable,
    presets: dict,
    trainer_cls,
    init_from_help: str = "warm start (weights only) from a checkpoint",
    validate: Callable | None = None,
):
    parser = argparse.ArgumentParser(description=doc)
    parser.add_argument(
        "--path-config",
        type=Path,
        default=default_config,
        help="YAML configuration (missing files are created with defaults)",
    )
    parser.add_argument("--preset", choices=presets)
    parser.add_argument("--data", nargs="+", help="training folders / .zip / .tar")
    parser.add_argument("--val-data", nargs="+")
    parser.add_argument("--output-dir", help="logs, config.yaml, metrics and checkpoints of the run go here")
    parser.add_argument("--init-from", help=init_from_help)
    parser.add_argument("--resume", help="checkpoint to continue from (uses its stored config)")
    parser.add_argument("--set", nargs="*", default=[], metavar="section.key=value", dest="overrides")
    add_training_arguments(parser)
    args = parser.parse_args()

    if args.resume and (args.path_config != default_config or args.preset or args.init_from):
        parser.error("--resume uses the stored config; change single values with --set")
    stored = load_checkpoint(args.resume)["config"] if args.resume else None
    cfg = config_from_resume_or_yaml(args, stored, config_cls, config_from_dict, presets)
    if args.data:
        cfg.data.train_paths = args.data
    if args.val_data:
        cfg.data.val_paths = args.val_data
    if args.output_dir:
        cfg.train.output_dir = args.output_dir
    if args.init_from:
        cfg.train.init_from = args.init_from
    if validate is not None:
        validate(cfg)

    setup_run(run_name, cfg.train.output_dir, cfg)
    trainer_cls(cfg, resume=args.resume).fit()
