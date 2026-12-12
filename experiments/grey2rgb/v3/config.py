"""v3 configuration. Data and train sections are shared with v1/v2, ``augment`` is v2's; new is ``flow``."""

from dataclasses import dataclass, field
from pathlib import Path

import yaml
from components.cnn.time_unet_config import TimeUNetConfig
from components.definitions.train_config import TrainConfig
from components.utils.config import dump_yaml, load_yaml

from experiments.grey2rgb.v1.config import DataConfig, _update
from experiments.grey2rgb.v2.config import MODEL_PRESETS, AugmentConfig  # noqa: F401  (same preset widths as v2)

VERSION = 3


@dataclass
class ModelConfig(TimeUNetConfig):
    name: str = "flowunet"


@dataclass
class FlowConfig:
    data_scale: float = 5.0  # ab / AB_SCALE is small compared to unit noise; this brings both to a similar range
    time_sampling: str = "logit_normal"  # or "uniform"
    solver: str = "heun"  # or "euler"
    sample_steps: int = 20
    val_sample_steps: int = 10  # during training only: sampling metrics are for monitoring
    num_samples: int = 4  # colorizations per image in validation / evaluation / colorize
    val_sample_batches: int = 4  # sampling is slow: diversity metrics use only the first batches; 0 = all


@dataclass
class LossConfig:
    # > 0 up-weights saturated pixels. Off by default: it shifts the learned color distribution.
    chroma_weight: float = 0.0
    min_image_chroma: float = 2.0  # ignore (near-)grayscale training images


@dataclass
class FlowTrainConfig(TrainConfig):
    # Class-level defaults, so they also apply to a YAML file that sets only part of the ``train`` section.
    output_dir: str = "runs/grey2rgb_v3"
    best_metric: str = "flow_loss"


@dataclass
class ColorizationConfigV3:
    version: int = VERSION
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    train: FlowTrainConfig = field(default_factory=FlowTrainConfig)


def config_from_dict(values: dict) -> ColorizationConfigV3:
    cfg = ColorizationConfigV3()
    _update(cfg, values)
    return cfg


def apply_overrides(cfg: ColorizationConfigV3, overrides: list[str] | None):
    """``section.key=value`` items, as in v1/v2."""
    for item in overrides or []:
        key, raw = item.split("=", 1)
        value = yaml.safe_load(raw)
        if value is None:
            value = raw
        for part in reversed(key.split(".")):
            value = {part: value}
        _update(cfg, value)


def load_config(path: str | None = None, preset: str | None = None, overrides: list[str] | None = None):
    """Precedence: defaults < YAML file < preset < ``section.key=value`` overrides."""
    cfg = load_yaml(Path(path), ColorizationConfigV3) if path else ColorizationConfigV3()
    if preset:
        _update(cfg.model, MODEL_PRESETS[preset])
    apply_overrides(cfg, overrides)
    validate(cfg)
    return cfg


def validate(cfg: ColorizationConfigV3):
    if cfg.model.patch_size != 1:
        raise ValueError("v3 needs model.patch_size=1: upsampled outputs cannot represent per-pixel velocity")
    if cfg.flow.num_samples < 1 or min(cfg.flow.sample_steps, cfg.flow.val_sample_steps) < 1:
        raise ValueError("flow.num_samples, flow.sample_steps and flow.val_sample_steps must be >= 1")


def save_config(cfg: ColorizationConfigV3, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    dump_yaml(cfg, path)
