"""Configuration dataclasses, YAML loading and ``section.key=value`` overrides."""

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import get_args, get_type_hints

import yaml
from components.definitions.train_config import TrainConfig as BaseTrainConfig
from components.gaze.gazetr_config import GazeTRConfig
from components.gaze.itracker_config import ITrackerConfig
from components.utils.config import dump_yaml, load_yaml


@dataclass
class DataConfig:
    # Each source: {"name": "gazecapture" | "mpiigaze", "root": path, "split": "train" | "val" | "test" | "all",
    # "held_out": [participants] (MPIIGaze only), plus optional dataset kwargs such as eye_scale}.
    train_sources: list[dict] = field(default_factory=list)
    val_sources: list[dict] = field(default_factory=list)
    image_size: int = 224  # face / eye crops; also sets model.image_size
    grid_size: int = 25  # face grid; also sets model.grid_size
    return_uint8: bool = True  # the model normalizes uint8 images itself
    prefetch_threads: int = 8
    max_train_samples: int = 0  # 0 = all; useful for a small overfit check
    max_val_samples: int = 0  # 0 = all


@dataclass
class TrainConfig(BaseTrainConfig):
    """Defaults follow the paper's training setup (SGD, batch 256, 150k iterations, lr drop after half)."""

    batch_size: int = 256
    max_steps: int = 150_000
    lr: float = 1e-3
    weight_decay: float = 5e-4
    momentum: float = 0.9
    lr_drop_step: int = 75_000
    lr_drop_factor: float = 0.1
    grad_clip: float = 0.0  # 0 = off (not used in the paper)
    val_every: int = 5000
    save_every: int = 5000
    log_every: int = 50
    best_metric: str = "error_cm"  # lower is better
    output_dir: str = "runs/itracker"
    optimizer: str = "sgd"  # "sgd" (momentum) or "adamw" (no weight decay on biases, norms, tokens, positions)
    loss: str = "euclidean"  # training loss: "euclidean" (paper, 1/2 squared distance) or "l1" (mean abs. error)
    warmup_steps: int = 0  # linear LR warmup (the base default of 1000 is not used by the paper setup)


@dataclass
class ITrackerExperimentConfig:
    arch: str = "itracker"  # "itracker" or "gazetr": which of ``model`` / ``gazetr`` is trained
    data: DataConfig = field(default_factory=DataConfig)
    model: ITrackerConfig = field(default_factory=ITrackerConfig)
    gazetr: GazeTRConfig = field(default_factory=GazeTRConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


ARCHS = ("itracker", "gazetr")


def default_config(arch: str = "itracker") -> ITrackerExperimentConfig:
    """Defaults per architecture. The GazeTR values are untuned starting points: AdamW as in the paper
    (lr 5e-4), plus warmup, one LR drop, gradient clipping and a smaller batch than its 512."""
    if arch not in ARCHS:
        raise ValueError(f"Unknown arch {arch!r}; expected one of {ARCHS}")
    cfg = ITrackerExperimentConfig(arch=arch)
    if arch == "gazetr":
        t = cfg.train
        t.optimizer, t.loss = "adamw", "l1"
        t.lr, t.weight_decay, t.warmup_steps, t.grad_clip = 5e-4, 0.05, 2000, 1.0
        t.batch_size, t.output_dir = 128, "runs/gazetr"
    return cfg


def _coerce(value, hint, name: str):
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


def _update(obj, values: dict, prefix: str = ""):
    """Recursively apply a dict to a dataclass; unknown keys are errors, numeric strings become numbers."""
    known = {f.name for f in fields(obj)}
    hints = get_type_hints(type(obj))
    for key, value in values.items():
        if key not in known:
            raise KeyError(f"Unknown config key: {prefix}{key}")
        current = getattr(obj, key)
        if is_dataclass(current):
            _update(current, value, f"{prefix}{key}.")
        else:
            setattr(obj, key, _coerce(value, hints.get(key), f"{prefix}{key}"))


def _normalize(obj, prefix: str = ""):
    """Apply ``_coerce`` to a config that was built directly from YAML, and resolve ``None`` defaults."""
    hints = get_type_hints(type(obj))
    for f in fields(obj):
        current = getattr(obj, f.name)
        if is_dataclass(current):
            _normalize(current, f"{prefix}{f.name}.")
        else:
            setattr(obj, f.name, _coerce(current, hints.get(f.name), f"{prefix}{f.name}"))
    if hasattr(obj, "__post_init__"):  # e.g. ``num_workers: null`` means "choose automatically"
        obj.__post_init__()
    return obj


def config_from_dict(values: dict) -> ITrackerExperimentConfig:
    cfg = ITrackerExperimentConfig()
    _update(cfg, values)
    return _normalize(cfg)


def parse_overrides(cfg: ITrackerExperimentConfig, overrides: list[str] | None):
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like section.key=value, got {item!r}")
        key, raw = item.split("=", 1)
        value = yaml.safe_load(raw) if raw.strip() else ""  # ``key=`` sets an empty string, ``key=null`` None
        for part in reversed(key.split(".")):
            value = {part: value}
        _update(cfg, value)
    _normalize(cfg)


def load_experiment_config(path: str | Path, arch: str = "itracker") -> ITrackerExperimentConfig:
    """YAML file (created with the defaults of ``arch`` if missing) as a normalized config."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        dump_yaml(default_config(arch), path)
    return _normalize(load_yaml(path, ITrackerExperimentConfig))


def load_config(
    path: str | Path | None = None, overrides: list[str] | None = None, base: dict | None = None
) -> ITrackerExperimentConfig:
    """Precedence: defaults < YAML file (or ``base`` dict) < ``section.key=value`` overrides."""
    if base is not None:
        cfg = config_from_dict(base)
    elif path:
        cfg = load_experiment_config(path)
    else:
        cfg = default_config()
    parse_overrides(cfg, overrides)
    return cfg


def save_config(cfg: ITrackerExperimentConfig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    dump_yaml(cfg, path)
