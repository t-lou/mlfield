"""v2 configuration. Data, loss and train sections extend the frozen v1 dataclasses; new sections are
``semantic`` (frozen SSL teacher), ``augment`` (luminance robustness) and ``pretrain`` (masked luminance)."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from components.cnn.context_unet_config import ContextUNetConfig
from components.utils.config import dump_yaml, load_yaml

from experiments.grey2rgb.v1.config import DataConfig, _update
from experiments.grey2rgb.v1.config import LossConfig as V1LossConfig
from experiments.grey2rgb.v1.config import TrainConfig as V1TrainConfig

VERSION = 2


@dataclass
class ModelConfig(ContextUNetConfig):
    # "ctxunet": hybrid CNN + global context (v2). "resunet": the v1 architecture, trained with the v2 recipe
    # (ablation: separates the effect of the recipe from the effect of the architecture).
    name: str = "ctxunet"


@dataclass
class SemanticConfig:
    """Frozen self-supervised ViT from ``components.vit`` (DINO / MAE / I-JEPA). Training only, never at inference."""

    teacher: str = "none"  # "dino", "dino-v2", "mae", "ijepa", "none"
    checkpoint: str | None = None
    variant: str = "auto"
    input_size: int = 224
    recompute_grad: bool = (
        False  # recompute the teacher in backward of the perceptual loss: -activations, +~50% teacher time
    )
    random_init: bool = False  # control experiment: same architecture, random frozen weights (see ablations)


@dataclass
class LossConfig(V1LossConfig):
    """v1 terms (pixel, gradient) are unchanged; the two new terms need ``semantic.teacher``."""

    perceptual_weight: float = 0.0  # 1 - cos(teacher(pred RGB), teacher(true RGB)): "does it look like the same scene"
    distill_weight: float = 0.0  # 1 - cos(context head(gray), teacher(true RGB)): scene semantics from gray alone


@dataclass
class AugmentConfig:
    """Tone/quality changes applied to the luminance *input* only (targets stay untouched); simulates old,
    low-contrast, noisy or soft photographs to narrow the gap to out-of-distribution inputs."""

    enabled: bool = False
    prob: float = 0.5  # per image
    gamma: list[float] = field(default_factory=lambda: [0.6, 1.6])
    contrast: list[float] = field(default_factory=lambda: [0.6, 1.2])
    noise_std: float = 0.03  # in normalized L units (L in [-1, 1])
    blur_prob: float = 0.3
    levels: list[int] = field(default_factory=lambda: [24, 256])  # random tonal quantization (scan/jpeg-like banding)


@dataclass
class PretrainConfig:
    """Stage A (optional): masked luminance modeling on L only, any (even truly gray) images."""

    mask_ratio: float = 0.6
    mask_block: int = 16  # pixels; multiple of the network stride works best
    max_steps: int = 50_000
    lr: float = 3e-4
    warmup_steps: int = 1000


@dataclass
class TrainConfig(V1TrainConfig):
    output_dir: str = "runs/grey2rgb_v2"
    init_from: str | None = None  # weights only: a v1 checkpoint or a v2 pretrain checkpoint
    freeze_init_steps: int = 0  # keep warm-started weights frozen while the new modules adapt
    init_lr_mult: float = 1.0  # lr multiplier of warm-started weights afterwards (e.g. 0.3)
    best_metric: str = "delta_e"  # lower is better; any key of the validation metrics
    channels_last: bool = False  # NHWC memory format: usually faster convolutions with AMP on GPUs, not measured here


@dataclass
class ColorizationConfigV2:
    version: int = VERSION  # v1 checkpoints have no such key
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    semantic: SemanticConfig = field(default_factory=SemanticConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    pretrain: PretrainConfig = field(default_factory=PretrainConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


# Same preset names as v1, widths unchanged, so cost differences come from the context module only.
MODEL_PRESETS = {
    "tiny": {
        "base_channels": 32,
        "blocks_per_stage": 1,
        "context_depth": 2,
        "context_heads": 4,
        "scene_tokens": 8,
        "refine_blocks": 1,
    },
    "small": {"base_channels": 48, "blocks_per_stage": 2, "context_depth": 4, "scene_tokens": 16},
    "base": {"base_channels": 64, "blocks_per_stage": 2, "context_depth": 6, "scene_tokens": 32},
}


def config_from_dict(values: dict) -> ColorizationConfigV2:
    cfg = ColorizationConfigV2()
    _update(cfg, values)
    return cfg


def load_config(
    path: str | None = None,
    preset: str | None = None,
    overrides: list[str] | None = None,
    base: dict | None = None,
) -> ColorizationConfigV2:
    """Precedence: defaults < ``base`` or JSON/YAML file < preset < ``section.key=value`` overrides (as in v1)."""
    if path:
        config_path = Path(path)
        if config_path.suffix.lower() in {".yaml", ".yml"}:
            cfg = load_yaml(config_path, ColorizationConfigV2)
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
    validate(cfg)
    return cfg


def validate(cfg: ColorizationConfigV2):
    needs_teacher = cfg.loss.perceptual_weight > 0 or cfg.loss.distill_weight > 0
    if needs_teacher and cfg.semantic.teacher == "none":
        raise ValueError("loss.perceptual_weight / loss.distill_weight > 0 need semantic.teacher (and .checkpoint)")
    if cfg.loss.distill_weight > 0 and cfg.model.name != "ctxunet":
        raise ValueError("loss.distill_weight needs model.name=ctxunet (the semantic head sits on the context output)")


def save_config(cfg: ColorizationConfigV2, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {".yaml", ".yml"}:
        dump_yaml(cfg, path)
    else:
        path.write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
