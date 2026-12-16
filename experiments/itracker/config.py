"""Configuration dataclasses, YAML loading and ``section.key=value`` overrides."""

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml
from components.definitions.train_config import TrainConfig as BaseTrainConfig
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


@dataclass
class ITrackerExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ITrackerConfig = field(default_factory=ITrackerConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _update(obj, values: dict, prefix: str = ""):
    """Recursively apply a dict to a dataclass; unknown keys are errors."""
    known = {f.name for f in fields(obj)}
    for key, value in values.items():
        if key not in known:
            raise KeyError(f"Unknown config key: {prefix}{key}")
        current = getattr(obj, key)
        if is_dataclass(current):
            _update(current, value, f"{prefix}{key}.")
        else:
            setattr(obj, key, value)


def config_from_dict(values: dict) -> ITrackerExperimentConfig:
    cfg = ITrackerExperimentConfig()
    _update(cfg, values)
    return cfg


def parse_overrides(cfg: ITrackerExperimentConfig, overrides: list[str] | None):
    for item in overrides or []:
        key, raw = item.split("=", 1)
        value = yaml.safe_load(raw)
        if value is None:
            value = raw
        for part in reversed(key.split(".")):
            value = {part: value}
        _update(cfg, value)


def load_config(
    path: str | Path | None = None, overrides: list[str] | None = None, base: dict | None = None
) -> ITrackerExperimentConfig:
    """Precedence: defaults < YAML file (or ``base`` dict) < ``section.key=value`` overrides."""
    if base is not None:
        cfg = config_from_dict(base)
    elif path:
        cfg = load_yaml(Path(path), ITrackerExperimentConfig)
    else:
        cfg = ITrackerExperimentConfig()
    parse_overrides(cfg, overrides)
    return cfg


def save_config(cfg: ITrackerExperimentConfig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    dump_yaml(cfg, path)
