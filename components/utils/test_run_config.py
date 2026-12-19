import argparse
import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import pytest
import yaml

from components.utils.config import (
    apply_overrides,
    dump_yaml,
    load_config,
    load_yaml,
    parse_args_with_yaml,
    parse_config_args,
)
from components.utils.run import setup_run


class Mode(Enum):
    A = "a"
    B = "b"


@dataclass
class Inner:
    lr: float = 1e-3
    steps: int | None = None


@dataclass
class Cfg:
    name: str = "x"
    mode: Mode = Mode.A
    inner: Inner = field(default_factory=Inner)
    paths: list[str] = field(default_factory=list)


def test_load_creates_missing_file_with_defaults(tmp_path):
    path = tmp_path / "sub" / "cfg.yaml"
    cfg = load_yaml(path, Cfg)
    assert path.exists() and (cfg.name, cfg.inner, cfg.paths) == ("x", Inner(), [])
    assert yaml.safe_load(path.read_text())["mode"] == "a"


def test_overrides_coerce_numbers_and_reject_unknown_keys(tmp_path):
    cfg = load_config(tmp_path / "c.yaml", Cfg, ["inner.lr=5e-4", "inner.steps=10", "name=null"])
    assert cfg.inner.lr == 5e-4 and cfg.inner.steps == 10 and cfg.name is None
    with pytest.raises(KeyError):
        apply_overrides(cfg, ["inner.nope=1"])
    with pytest.raises(ValueError):
        apply_overrides(cfg, ["inner.lr"])


def test_yaml_scientific_notation_without_dot_is_a_number(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("inner:\n  lr: 5e-4\n")
    assert load_config(path, Cfg).inner.lr == 5e-4


def _restore_root_logger(previous):
    root = logging.getLogger()
    for handler in root.handlers[:]:
        if handler not in previous[0]:
            root.removeHandler(handler)
            handler.close()
    root.handlers[:] = previous[0]
    root.name, root.level, root.propagate = previous[1]


def test_setup_run_logs_and_snapshots_into_output_dir(tmp_path):
    root = logging.getLogger()
    previous = (list(root.handlers), (root.name, root.level, root.propagate))
    try:
        out = setup_run("unit run", tmp_path / "run", Cfg())
        logging.getLogger().info("hello")
        assert len(list(out.glob("unit_run_*.log"))) == 1
        assert (out / "config.yaml").exists()
        # unchanged resume: no second snapshot; changed resume: original kept, new one added
        setup_run("unit run", out, Cfg())
        assert len(list(out.glob("config*.yaml"))) == 1
        setup_run("unit run", out, Cfg(name="y"))
        assert len(list(out.glob("config*.yaml"))) == 2
        assert yaml.safe_load((out / "config.yaml").read_text())["name"] == "x"
    finally:
        _restore_root_logger(previous)


def test_setup_run_with_args_namespace(tmp_path):
    root = logging.getLogger()
    previous = (list(root.handlers), (root.name, root.level, root.propagate))
    try:
        out = setup_run("args run", tmp_path, args=argparse.Namespace(save_dir=Path("a"), epochs=3, path_config=None))
        assert yaml.safe_load((out / "config.yaml").read_text()) == {"save_dir": "a", "epochs": 3}
    finally:
        _restore_root_logger(previous)


def _parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--epochs", type=int, default=1)
    return parser


def test_parse_args_with_yaml_creates_then_loads_and_cli_wins(tmp_path):
    path = tmp_path / "args.yaml"
    args = parse_args_with_yaml(_parser(), ["--data-root", "d", "--epochs", "5", "--path-config", str(path)])
    assert args.epochs == 5 and yaml.safe_load(path.read_text()) == {"data_root": "d", "epochs": 5}
    args = parse_args_with_yaml(_parser(), ["--path-config", str(path)])  # required arg comes from the file
    assert (args.data_root, args.epochs) == ("d", 5)
    args = parse_args_with_yaml(_parser(), ["--path-config", str(path), "--epochs", "7"])
    assert args.epochs == 7


def test_dump_yaml_handles_enums(tmp_path):
    dump_yaml(Cfg(mode=Mode.B), tmp_path / "c.yaml")
    assert load_yaml(tmp_path / "c.yaml", Cfg).mode == "b"


@dataclass
class Flat:
    steps: int = 10
    lr: float = 1e-3
    name: str = "a"
    amp: bool = True
    note: str | None = None
    paths: list[str] = field(default_factory=list)


def test_parse_config_args_flags_override_yaml_and_create_missing_file(tmp_path):
    path = tmp_path / "flat.yaml"
    parser = argparse.ArgumentParser()
    cfg = parse_config_args(parser, Flat, path, argv=["--steps", "3", "--no-amp", "--note", "x"])
    assert (cfg.steps, cfg.lr, cfg.amp, cfg.note) == (3, 1e-3, False, "x") and path.exists()
    path.write_text("steps: 7\nlr: 5e-4\n")
    cfg = parse_config_args(argparse.ArgumentParser(), Flat, path, argv=["--amp", "false", "--name", "b"])
    assert (cfg.steps, cfg.lr, cfg.amp, cfg.name) == (7, 5e-4, False, "b")
    cfg = parse_config_args(argparse.ArgumentParser(), Flat, path, argv=["--amp"])
    assert cfg.amp is True
    with pytest.raises(SystemExit):
        parse_config_args(argparse.ArgumentParser(), Flat, path, argv=["--paths", "x"])  # lists: YAML only
