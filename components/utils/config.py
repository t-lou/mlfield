"""YAML configuration for dataclass configs: dump, load (created with defaults if missing), override.

Conventions shared by all experiments:

* ``load_yaml(path, cls)``: a missing file is written with the defaults of ``cls`` first, then loaded.
* ``apply_overrides(cfg, ["section.key=value", ...])``: command line overrides on top of the loaded file.
* ``components.utils.run.setup_run`` stores the effective config in the run's output directory.
* Scripts configured by ``argparse`` only use ``load_args_defaults`` / ``dump_args`` below.
"""

import argparse
from dataclasses import MISSING, asdict, fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import TypeVar, get_args, get_type_hints

import yaml

from components.utils.logger import logger

T = TypeVar("T")


def _plain(value):
    """Reduce a value to what ``yaml.safe_dump`` can write: Enums to their values, Paths to strings."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def config_to_dict(obj) -> dict:
    """Dataclass to a plain, field-ordered dict. Dataclasses may provide ``yaml_dict()`` to control what is
    written (e.g. keep derived fields as null)."""
    raw = _plain(obj.yaml_dict() if hasattr(obj, "yaml_dict") else asdict(obj))
    return {f.name: raw[f.name] for f in fields(obj)}


def config_to_text(obj) -> str:
    return yaml.safe_dump(config_to_dict(obj), sort_keys=False)


def dump_yaml[T](obj: T, path: Path) -> None:
    """Dump a dataclass object to a YAML file, preserving field order and converting Enums to their values."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(config_to_text(obj), encoding="utf-8")


def create_default[T](cls: type[T], path: Path) -> None:
    """Create a default instance of a dataclass and dump it to a YAML file."""
    defaults = {}
    for f in fields(cls):
        if f.default is not MISSING:
            defaults[f.name] = f.default
        elif f.default_factory is not MISSING:
            defaults[f.name] = f.default_factory()
        else:
            defaults[f.name] = None

    obj = cls(**defaults)
    dump_yaml(obj, path)


def _get_field_types[T](cls: type[T]) -> dict[str, object]:
    try:
        return get_type_hints(cls)
    except Exception:
        return {f.name: f.type for f in fields(cls)}


def load_yaml_recursive[T](data: dict, cls: type[T]) -> T:
    """Recursively convert a dict to a dataclass, handling nested dataclasses. Unknown keys are ignored."""
    allowed = _get_field_types(cls)
    filtered = {}
    for k, v in data.items():
        if k in allowed:
            field_type = allowed[k]
            # Check if the field type is a dataclass and v is a dict
            if v is not None and hasattr(field_type, "__dataclass_fields__") and isinstance(v, dict):
                filtered[k] = load_yaml_recursive(v, field_type)
            else:
                filtered[k] = v

    return cls(**filtered)


def load_yaml[T](path: Path, cls: type[T]) -> T:
    """Load a YAML file into a dataclass object, ignoring unknown fields.

    A missing file is first created with the default values of ``cls``, so the file can be edited afterwards.
    """
    path = Path(path)
    if not path.exists():
        logger.info(f"Cannot find config {path}, will create it with default values.")
        create_default(cls, path)

    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    return load_yaml_recursive(data, cls)


# ---------------------------------------------------------------------------------------------------------------
# Overrides and type coercion
# ---------------------------------------------------------------------------------------------------------------


def coerce_value(value, hint, name: str):
    """YAML 1.1 reads ``1e-3`` or ``5e-4`` (no dot) as a *string*: turn numeric strings into numbers.

    Only fields whose type is int / float (optionally ``| None``) are touched; everything else is kept.
    """
    options = [h for h in get_args(hint) if h is not type(None)] or [hint]
    if isinstance(value, bool) or not isinstance(value, (int, float, str)) or str in options:
        return value
    try:
        if float in options and int not in options:
            return float(value)
        if int in options and isinstance(value, str):
            number = float(value)
            return int(number) if number.is_integer() else value
    except ValueError:
        pass
    if (float in options or int in options) and isinstance(value, str):
        raise ValueError(f"Config key {name} expects a number, got {value!r}")
    return value


def _hints(cls) -> dict:
    try:
        return get_type_hints(cls)
    except Exception:  # unresolvable forward references: no coercion
        return {}


def update_config(obj, values: dict, prefix: str = ""):
    """Recursively apply a dict to a dataclass; unknown keys are errors, numeric strings become numbers."""
    known = {f.name for f in fields(obj)}
    hints = _hints(type(obj))
    for key, value in values.items():
        if key not in known:
            raise KeyError(f"Unknown config key: {prefix}{key}")
        current = getattr(obj, key)
        if is_dataclass(current):
            update_config(current, value, f"{prefix}{key}.")
        else:
            setattr(obj, key, coerce_value(value, hints.get(key), f"{prefix}{key}"))


def normalize_config(obj, prefix: str = ""):
    """Apply ``coerce_value`` to a config that was built directly from YAML, and re-run ``__post_init__``
    (e.g. ``num_workers: null`` means "choose automatically")."""
    hints = _hints(type(obj))
    for f in fields(obj):
        current = getattr(obj, f.name)
        if is_dataclass(current):
            normalize_config(current, f"{prefix}{f.name}.")
        else:
            setattr(obj, f.name, coerce_value(current, hints.get(f.name), f"{prefix}{f.name}"))
    if hasattr(obj, "__post_init__"):
        obj.__post_init__()
    return obj


def apply_overrides(cfg, overrides: list[str] | None):
    """``section.key=value`` items; the value is parsed as YAML (``key=null`` is None, ``key=`` is an empty string)."""
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like section.key=value, got {item!r}")
        key, raw = item.split("=", 1)
        value = yaml.safe_load(raw) if raw.strip() else ""
        for part in reversed(key.split(".")):
            value = {part: value}
        update_config(cfg, value)
    return cfg


def load_config[T](path: str | Path, cls: type[T], overrides: list[str] | None = None) -> T:
    """Defaults < YAML file (created if missing) < ``section.key=value`` overrides."""
    cfg = load_yaml(Path(path), cls)
    normalize_config(cfg)
    return apply_overrides(cfg, overrides)


# ---------------------------------------------------------------------------------------------------------------
# Command line flags generated from a (flat) dataclass config
# ---------------------------------------------------------------------------------------------------------------


def parse_bool(value: str) -> bool:
    if value.lower() in ("1", "true", "yes"):
        return True
    if value.lower() in ("0", "false", "no"):
        return False
    raise argparse.ArgumentTypeError(f"expected true/false, got {value!r}")


def _scalar_kind(field_type) -> str:
    """``bool`` / ``int`` / ``float`` / ``str`` for plain and ``| None`` annotations (also string annotations)."""
    if isinstance(field_type, type):
        return field_type.__name__
    return str(field_type).split(" | ")[0]


def add_config_arguments(
    parser: argparse.ArgumentParser,
    cls,
    include: set[str] | None = None,
    exclude: tuple[str, ...] = (),
    help_text: dict[str, str] | None = None,
) -> None:
    """One ``--field-name`` flag per scalar field of ``cls`` (default None: keep the value of the config file).

    Booleans take ``--flag``, ``--flag false`` or ``--no-flag``. Dests that the parser already has keep their own flag.
    """
    help_text = help_text or {}
    taken = {action.dest for action in parser._actions}
    for f in fields(cls):
        if f.name in taken or f.name in exclude or (include is not None and f.name not in include):
            continue
        kind = _scalar_kind(f.type)
        if kind not in ("bool", "int", "float", "str"):
            continue  # lists and nested sections: edit the YAML
        flag = "--" + f.name.replace("_", "-")
        if kind == "bool":
            parser.add_argument(flag, nargs="?", const=True, type=parse_bool, default=None, help=help_text.get(f.name))
            parser.add_argument(
                "--no-" + flag[2:], dest=f.name, action="store_false", default=None, help=argparse.SUPPRESS
            )
        else:
            parser.add_argument(
                flag, type={"int": int, "float": float, "str": str}[kind], default=None, help=help_text.get(f.name)
            )


def parse_config_args[T](
    parser: argparse.ArgumentParser,
    cls: type[T],
    default_path: str | Path,
    include: set[str] | None = None,
    exclude: tuple[str, ...] = (),
    help_text: dict[str, str] | None = None,
    argv: list[str] | None = None,
) -> T:
    """Flags for the fields of ``cls``, then: YAML file (created with defaults if missing) < flags that were given."""
    parser.add_argument(
        "--path-config",
        type=Path,
        default=Path(default_path),
        help="YAML configuration (missing files are created with defaults).",
    )
    add_config_arguments(parser, cls, include, exclude, help_text)
    args = vars(parser.parse_args(argv))
    cfg = load_config(args.pop("path_config"), cls)
    for name, value in args.items():
        if value is not None:
            setattr(cfg, name, value)
    return cfg


# ---------------------------------------------------------------------------------------------------------------
# argparse-only scripts
# ---------------------------------------------------------------------------------------------------------------


def args_to_dict(args: argparse.Namespace, exclude: tuple[str, ...] = ("path_config",)) -> dict:
    return {k: _plain(v) for k, v in vars(args).items() if k not in exclude}


def dump_args(args: argparse.Namespace, path: Path, exclude: tuple[str, ...] = ("path_config",)) -> None:
    """Write parsed arguments as YAML (the run's config for scripts that have no dataclass config)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(args_to_dict(args, exclude), sort_keys=False), encoding="utf-8")


def parse_args_with_yaml(parser: argparse.ArgumentParser, argv: list[str] | None = None) -> argparse.Namespace:
    """``parser.parse_args`` with a ``--path-config`` YAML of argument values.

    Precedence: parser defaults < YAML file < command line. A missing file is created from the parsed arguments
    (defaults plus command line), so the next run can be started from, and edited in, that file.
    """
    parser.add_argument(
        "--path-config",
        type=Path,
        default=None,
        help="YAML with argument values (command line wins). Created from the given arguments if missing.",
    )
    pre = argparse.ArgumentParser(add_help=False)  # the real parser may fail on arguments that the YAML provides
    pre.add_argument("--path-config", type=Path, default=None)
    path = pre.parse_known_args(argv)[0].path_config
    if path is not None and Path(path).exists():
        values = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        actions = {action.dest: action for action in parser._actions}
        unknown = sorted(set(values) - set(actions))
        if unknown:
            raise KeyError(f"Unknown keys in {path}: {unknown}")
        for key in values:
            actions[key].required = False
        parser.set_defaults(**values)
    args = parser.parse_args(argv)
    if path is not None and not Path(path).exists():
        logger.info(f"Cannot find config {path}, will create it from the given arguments.")
        dump_args(args, Path(path))
    return args
