"""Configuration dataclasses, model presets, JSON loading and CLI overrides."""

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

from components.cnn.res_unet_config import ResUNetConfig
from components.utils.config import dump_yaml, load_yaml


@dataclass
class DataConfig:
    train_paths: list[str] = field(default_factory=list)  # folders, .zip, .tar
    val_paths: list[str] = field(default_factory=list)  # empty: hash split of train_paths
    val_fraction: float = 0.02
    image_size: int = 256
    resize_size: int = 288  # shorter side before cropping
    gray_mode: str = "lab"  # "lab" (CIE L*) or "luma" (BT.601, like PIL "L")
    hflip: bool = True
    batch_size: int = 32
    num_workers: int = 4
    prefetch_threads: int = 8
    max_val_images: int = 2000  # 0 = all


@dataclass
class ModelConfig(ResUNetConfig):
    name: str = "resunet"


@dataclass
class LossConfig:
    smooth_l1_beta: float = 0.05
    chroma_weight: float = 2.0  # up-weights saturated pixels to counter dull colors
    gradient_weight: float = 0.5  # matches ab edges to reduce color bleeding
    min_image_chroma: float = 2.0  # ignore (near-)grayscale training images


@dataclass
class TrainConfig:
    output_dir: str = "runs/grey2rgb"
    seed: int = 42
    deterministic: bool = False
    max_steps: int = 100_000
    lr: float = 2e-4
    min_lr_ratio: float = 0.05
    warmup_steps: int = 1000
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    amp: str = "bf16"  # "bf16", "fp16", "off"
    compile: bool = False
    log_every: int = 50
    val_every: int = 2000
    save_every: int = 1000  # last.pt
    keep_every: int = 0  # additional step_*.pt snapshots; 0 = off
    preview_images: int = 8


@dataclass
class ColorizationConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


MODEL_PRESETS = {
    "tiny": {"base_channels": 32, "blocks_per_stage": 1, "attention_blocks": 1, "attention_heads": 4},
    "small": {"base_channels": 48, "blocks_per_stage": 2},
    "base": {"base_channels": 64, "blocks_per_stage": 2},
}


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


def config_from_dict(values: dict) -> ColorizationConfig:
    cfg = ColorizationConfig()
    _update(cfg, values)
    return cfg


def load_config(
    path: str | None = None,
    preset: str | None = None,
    overrides: list[str] | None = None,
    base: dict | None = None,
):
    """Precedence: defaults < ``base`` or JSON/YAML file < preset < ``section.key=value`` overrides."""
    if path:
        config_path = Path(path)
        if config_path.suffix.lower() in {".yaml", ".yml"}:
            cfg = load_yaml(config_path, ColorizationConfig)
            base = asdict(cfg)
        else:
            base = json.loads(config_path.read_text(encoding="utf-8"))
    cfg = config_from_dict(base or {})
    if preset:
        _update(cfg.model, MODEL_PRESETS[preset])
    for item in overrides or []:
        key, raw = item.split("=", 1)
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        for part in reversed(key.split(".")):
            value = {part: value}
        _update(cfg, value)
    return cfg


def save_config(cfg: ColorizationConfig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {".yaml", ".yml"}:
        dump_yaml(cfg, path)
    else:
        path.write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
