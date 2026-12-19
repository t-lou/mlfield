"""Configuration dataclasses, model presets, YAML loading and CLI overrides."""

from dataclasses import dataclass, field
from pathlib import Path

from components.cnn.res_unet_config import ResUNetConfig
from components.definitions.train_config import TrainConfig
from components.utils.config import apply_overrides, dump_yaml, load_yaml, update_config


@dataclass
class DataConfig:
    train_paths: list[str] = field(default_factory=list)  # folders, .zip, .tar
    val_paths: list[str] = field(default_factory=list)  # empty: hash split of train_paths
    val_fraction: float = 0.02
    image_size: int = 256
    resize_size: int = 288  # shorter side before cropping
    gray_mode: str = "lab"  # "lab" (CIE L*) or "luma" (BT.601, like PIL "L")
    hflip: bool = True
    prefetch_threads: int = 8
    crop_scale_min: float = 0.0  # > 0: random crop side in [this * shorter side, shorter side], then resize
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
    # "regression": smooth L1 on ab (the settings above). "color_bins": classification over quantized ab colors.
    kind: str = "regression"
    bin_size: float = 10.0
    bin_stride: int = 4  # logits at 1/bin_stride resolution (memory)
    rebalance: float = 0.5  # 0 = none, 1 = weight colors by inverse frequency
    temperature: float = 0.38  # decoding: 1 = mean color (dull), lower = more saturated
    prior_images: int = 2000  # training images used to estimate the color frequencies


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


def config_from_dict(values: dict) -> ColorizationConfig:
    values = migrate_training_fields(values)
    cfg = ColorizationConfig()
    update_config(cfg, values)
    return cfg


def migrate_training_fields(values: dict) -> dict:
    values = dict(values)
    data = dict(values.get("data", {}))
    train = dict(values.get("train", {}))
    if "batch_size" in data:
        train["batch_size"] = data.pop("batch_size")
    if "num_workers" in data:
        train["num_workers"] = data.pop("num_workers")
    if data:
        values["data"] = data
    else:
        values.pop("data", None)
    if train:
        values["train"] = train
    return values


def load_config(
    path: str | None = None,
    preset: str | None = None,
    overrides: list[str] | None = None,
    base: dict | None = None,
):
    """Precedence: defaults < YAML file < preset < ``section.key=value`` overrides."""
    if base is not None:
        cfg = config_from_dict(base)
    elif path:
        cfg = load_yaml(Path(path), ColorizationConfig)
    else:
        cfg = ColorizationConfig()
    if preset:
        update_config(cfg.model, MODEL_PRESETS[preset])
    apply_overrides(cfg, overrides)
    return cfg


save_config = dump_yaml  # creates the parent directory
