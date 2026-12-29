"""v3 configuration. Data and train sections are shared with v1/v2, ``augment`` and ``semantic`` are v2's; new is
``flow``. ``loss.kind=color_bins`` and the ``loss.bin_*`` fields use the v1/v2 names and defaults."""

from dataclasses import dataclass, field
from pathlib import Path

from components.cnn.time_unet_config import TimeUNetConfig
from components.definitions.train_config import TrainConfig
from components.utils.config import apply_overrides, dump_yaml, load_yaml, update_config

from experiments.grey2rgb.v1.config import DataConfig
from experiments.grey2rgb.v2.config import (  # same preset widths as v2
    MODEL_PRESETS,
    AugmentConfig,
    SemanticConfig,
)

VERSION = 3


@dataclass
class ModelConfig(TimeUNetConfig):
    name: str = "flowunet"
    # Frozen-teacher features of the *gray* input as dense conditioning at the bottleneck (needs ``semantic`` and
    # the teacher again at inference). ``cond_dim`` / ``repa_dim`` are set from the teacher by the trainer.
    semantic_input: bool = False
    cond_dim: int = 0
    repa_dim: int = 0


@dataclass
class FlowConfig:
    data_scale: float = 5.0  # ab / AB_SCALE is small compared to unit noise; this brings both to a similar range
    time_sampling: str = "logit_normal"  # or "uniform"
    solver: str = "heun"  # or "euler"
    sample_steps: int = 20
    val_sample_steps: int = 10  # during training only: sampling metrics are for monitoring
    num_samples: int = 4  # colorizations per image in validation / evaluation / colorize
    # Only with loss.kind=color_bins: share of the color-bin estimate in the sampler's velocity. 0 = pure flow
    # (the bin head then only shapes the features); 1 = every step heads for the sharpened bin color (vivid,
    # little diversity). Free to change after training: python -m ...v3.evaluate --bin-guidance 0.5
    bin_guidance: float = 0.5
    val_sample_batches: int = 4  # sampling is slow: diversity metrics use only the first batches; 0 = all
    # "v": the network outputs the velocity. "x": it outputs the clean ``ab`` (JiT, arXiv 2511.13720) and the
    # velocity is ``(x_hat - x_t) / max(1 - t, x_floor)``; the loss stays the velocity MSE.
    prediction: str = "v"
    x_floor: float = 0.05
    # Classifier-free guidance. ``cond_dropout`` > 0 trains the "no image" case (L blanked, null embedding) on that
    # share of the samples; ``guidance_scale`` w then samples ``v_null + w * (v_cond - v_null)`` (1 = off, > 1 =
    # stronger commitment to the image: more vivid colors, less diversity). Free to change after training:
    # python -m ...v3.evaluate --cfg 1.5
    cond_dropout: float = 0.0
    guidance_scale: float = 1.0


LOSS_KINDS = ("flow", "color_bins")


@dataclass
class LossConfig:
    # "flow": velocity MSE only. "color_bins": plus a color-bin classifier on the same network (rebalanced soft
    # cross-entropy on the clean ``ab``, see components/colorization/color_bins.py) that can steer the sampler.
    kind: str = "flow"
    # > 0 up-weights saturated pixels. Off by default: it shifts the learned color distribution.
    chroma_weight: float = 0.0
    min_image_chroma: float = 2.0  # ignore (near-)grayscale training images
    # --- loss.kind=color_bins (same names and defaults as v1/v2) ---
    bin_size: float = 10.0
    bin_stride: int = 4  # logits at 1/bin_stride resolution (memory)
    rebalance: float = 0.5  # 0 = none, 1 = weight colors by inverse frequency
    temperature: float = 0.38  # decoding: 1 = mean color (dull), lower = more saturated
    prior_images: int = 2000  # training images used to estimate the color frequencies
    bin_weight: float = 0.2  # cross-entropy is ~10x larger than the flow loss: keep it from dominating the trunk
    # --- frozen semantic teacher (needs the ``semantic`` section), as in v2 ---
    # 1 - cos(teacher(decoded estimate of the clean image), teacher(true RGB)), weighted by t ** time_power so that
    # nearly pure noise inputs (where the estimate is only the average color) count little.
    perceptual_weight: float = 0.0
    perceptual_time_power: float = 1.0  # also the time weight of colorfulness_weight
    # --- representation alignment (REPA, arXiv 2410.06940; iREPA, 2512.10794; HASTE) ---
    # 1 - cos(conv_proj(bottleneck features at time t), teacher features of the true *color* image), the target
    # tokens spatially normalized (subtract ``repa_gamma`` * spatial mean, divide by spatial std). Needs ``semantic``.
    # ``repa_stop_step`` > 0 switches it off from that step on (REPA speeds up early training and can hurt later).
    repa_weight: float = 0.0
    repa_gamma: float = 0.7
    repa_stop_step: int = 0
    # --- colorfulness (DDColor, arXiv 2212.11613) ---
    # Hasler-Suesstrunk colorfulness of the decoded clean estimate against that of the true image. ``deficit``
    # only penalizes being *less* colorful than the truth (the usual failure: grey / brown averages); ``absolute``
    # is DDColor's own form, 1 - CF/100, which also rewards oversaturation.
    colorfulness_weight: float = 0.0
    colorfulness_mode: str = "deficit"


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
    semantic: SemanticConfig = field(default_factory=SemanticConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    train: FlowTrainConfig = field(default_factory=FlowTrainConfig)


def config_from_dict(values: dict) -> ColorizationConfigV3:
    cfg = ColorizationConfigV3()
    update_config(cfg, values)
    return cfg


def load_config(path: str | None = None, preset: str | None = None, overrides: list[str] | None = None):
    """Precedence: defaults < YAML file < preset < ``section.key=value`` overrides."""
    cfg = load_yaml(Path(path), ColorizationConfigV3) if path else ColorizationConfigV3()
    if preset:
        update_config(cfg.model, MODEL_PRESETS[preset])
    apply_overrides(cfg, overrides)
    validate(cfg)
    return cfg


def _rules(cfg: ColorizationConfigV3):
    """(violated, message) per rule, evaluated one after the other."""
    yield (
        cfg.model.patch_size != 1,
        "v3 needs model.patch_size=1: upsampled outputs cannot represent per-pixel velocity",
    )
    yield (
        cfg.loss.kind not in LOSS_KINDS,
        f"loss.kind must be one of {LOSS_KINDS}, got {cfg.loss.kind!r}",
    )
    yield (
        cfg.loss.bin_stride not in (1, 2, 4, 8),
        "loss.bin_stride must be 1, 2, 4 or 8",
    )
    yield (
        not 0 <= cfg.flow.bin_guidance <= 1,
        "flow.bin_guidance must be in [0, 1]",
    )
    yield (
        cfg.loss.perceptual_weight > 0 and cfg.semantic.teacher == "none",
        "loss.perceptual_weight > 0 needs semantic.teacher (and .checkpoint)",
    )
    yield (
        cfg.flow.prediction not in ("v", "x"),
        "flow.prediction must be 'v' or 'x'",
    )
    yield (
        not 0 < cfg.flow.x_floor < 1,
        "flow.x_floor must be in (0, 1)",
    )
    yield (
        not 0 <= cfg.flow.cond_dropout < 1,
        "flow.cond_dropout must be in [0, 1)",
    )
    yield (
        cfg.flow.guidance_scale < 0 or (cfg.flow.guidance_scale != 1 and cfg.flow.cond_dropout == 0),
        "flow.guidance_scale != 1 needs a network trained with flow.cond_dropout > 0",
    )
    yield (
        cfg.model.semantic_input and cfg.semantic.teacher == "none",
        "model.semantic_input needs semantic.teacher (and .checkpoint)",
    )
    yield (
        cfg.loss.repa_weight > 0 and cfg.semantic.teacher == "none",
        "loss.repa_weight > 0 needs semantic.teacher (and .checkpoint)",
    )
    yield (
        cfg.loss.repa_weight < 0 or cfg.loss.colorfulness_weight < 0 or cfg.loss.repa_stop_step < 0,
        "loss.repa_weight, loss.colorfulness_weight and loss.repa_stop_step must be >= 0",
    )
    yield (
        cfg.loss.colorfulness_mode not in ("deficit", "absolute"),
        "loss.colorfulness_mode must be 'deficit' or 'absolute'",
    )
    yield (
        cfg.flow.num_samples < 1 or min(cfg.flow.sample_steps, cfg.flow.val_sample_steps) < 1,
        "flow.num_samples, flow.sample_steps and flow.val_sample_steps must be >= 1",
    )


def validate(cfg: ColorizationConfigV3):
    for violated, message in _rules(cfg):
        if violated:
            raise ValueError(message)


save_config = dump_yaml  # creates the parent directory
