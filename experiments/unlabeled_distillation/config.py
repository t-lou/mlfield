import warnings
from dataclasses import dataclass, fields
from pathlib import Path

import yaml
from components.utils.config import dump_yaml, normalize_config

TARGET_NORMS = {"none", "layernorm"}
AUGMENTATIONS = {"crop", "deit"}
LOSSES = {"mse", "cosine", "smooth_l1"}
PATCH_LOSS_ON = {"masked", "all"}


@dataclass
class TrainConfig:
    """Settings shared by the ViT (``distill.py``) and the CNN (``distill_yolo.py``) student."""

    # --- data ---
    data_dirs: list[str] | None = None
    image_size: int = 224
    # "crop": RandomResizedCrop + flip. "deit": additionally RandAugment and RandomErasing (DeiT recipe, which
    # Proteus follows with Mixup disabled).
    augmentation: str = "deit"
    # >0: JPEGs are decoded at a reduced scale as long as both sides stay >= this many pixels (faster for big
    # images, slightly blurrier small crops). 0 = full resolution decode.
    decode_min_size: int = 0
    num_workers: int = 8
    # --- teacher ---
    teacher: str = "dino-v2"
    teacher_variant: str = "l"
    teacher_input_size: int = 224
    teacher_checkpoint: str | None = None  # raw backbone state dict instead of the published weights
    teacher_registers: bool = False  # DINOv2 "*_reg" models: no high-norm artifact tokens in the targets
    # "none": regress the teacher's final-LayerNorm tokens as they are (Proteus). "layernorm": standardise every target
    # token (no affine), which equalises the scale of the targets.
    target_norm: str = "none"
    # --- optimisation ---
    batch_size: int = 128  # per GPU
    grad_accum_steps: int = 1
    num_epochs: int = 100
    # peak learning rate = base_lr * global_batch / 512 (DeiT rule) unless ``lr`` is given (absolute peak value)
    base_lr: float = 5e-4
    lr: float | None = None
    min_lr: float = 1e-6
    weight_decay: float = 0.05
    warmup_epochs: int = 5
    clip_grad: float = 3.0  # 0 disables
    amp: str = "bf16"
    seed: int = 42
    # --- validation / checkpoints ---
    val_images: int = 2000  # label-free held-out images for teacher-agreement metrics (0 disables)
    val_every: int = 1
    log_every: int = 50
    save_every: int = 10  # epoch_XXX.pt every n epochs; last.pt and student.pt after every epoch
    output_dir: str = "experiments/unlabeled_distillation/runs"
    resume: str | None = None

    def validate(self) -> None:
        if not self.data_dirs:
            raise ValueError("data_dirs must contain at least one folder, ZIP, or TAR image source")
        if self.teacher not in {"dino-v1", "dino-v2"}:
            raise ValueError("teacher must be 'dino-v1' or 'dino-v2'")
        teacher_patch = 14 if self.teacher == "dino-v2" else 16
        if self.teacher_input_size % teacher_patch != 0:
            raise ValueError(f"{self.teacher} teacher_input_size must be divisible by {teacher_patch}")
        if self.teacher_registers and self.teacher != "dino-v2":
            raise ValueError("teacher_registers is only available for dino-v2")
        if self.amp not in {"bf16", "fp16", "off"}:
            raise ValueError("amp must be 'bf16', 'fp16', or 'off'")
        if self.target_norm not in TARGET_NORMS:
            raise ValueError(f"target_norm must be one of {sorted(TARGET_NORMS)}")
        if self.augmentation not in AUGMENTATIONS:
            raise ValueError(f"augmentation must be one of {sorted(AUGMENTATIONS)}")
        if self.batch_size < 1 or self.grad_accum_steps < 1:
            raise ValueError("batch_size and grad_accum_steps must be >= 1")
        if self.warmup_epochs < 0 or self.warmup_epochs >= self.num_epochs:
            raise ValueError("warmup_epochs must be in [0, num_epochs)")

    def peak_lr(self, world_size: int) -> float:
        """Peak learning rate for the effective global batch."""
        if self.lr is not None:
            return self.lr
        return self.base_lr * self.batch_size * self.grad_accum_steps * world_size / 512


@dataclass
class DistillationConfig(TrainConfig):
    """Proteus-style (arXiv:2407.10366) distillation into a plain ViT."""

    student_variant: str = "S"
    student_patch_size: int = 14  # Proteus: must equal the teacher's patch size (else the teacher map is resampled)
    drop_path_rate: float = 0.1
    # Proteus: token (CLS), feature (all patch tokens of the clean view) and patch (masked view) objectives, all 1
    token_weight: float = 1.0
    feature_weight: float = 1.0
    patch_weight: float = 1.0
    loss: str = "mse"
    # "masked": the patch loss covers the masked positions only (iBOT / "recover the masked regions"); "all": every token
    patch_loss_on: str = "masked"
    # block-wise masking (iBOT): per image a ratio ~ U(min, max) of the patches is masked
    mask_ratio_min: float = 0.1
    mask_ratio_max: float = 0.5
    mask_min_block: int = 4

    def validate(self) -> None:
        super().validate()
        if self.student_variant not in {"T", "S", "B"}:
            raise ValueError("student_variant must be T, S, or B")
        if self.image_size % self.student_patch_size != 0:
            raise ValueError("image_size must be divisible by student_patch_size")
        if self.loss not in LOSSES:
            raise ValueError(f"loss must be one of {sorted(LOSSES)}")
        if self.patch_loss_on not in PATCH_LOSS_ON:
            raise ValueError(f"patch_loss_on must be one of {sorted(PATCH_LOSS_ON)}")
        if min(self.token_weight, self.feature_weight, self.patch_weight) < 0:
            raise ValueError("loss weights must be >= 0")
        if self.token_weight + self.feature_weight + self.patch_weight <= 0:
            raise ValueError("at least one loss weight must be > 0")
        if not 0.0 < self.mask_ratio_min <= self.mask_ratio_max < 1.0:
            raise ValueError("need 0 < mask_ratio_min <= mask_ratio_max < 1")


# keys of the first version of this experiment
_LEGACY_KEYS = {"global_weight": "token_weight"}


def _cfg_from_values(cls, values: dict):
    values = dict(values)
    for old, new in _LEGACY_KEYS.items():
        if old in values and new in {f.name for f in fields(cls)}:
            warnings.warn(f"config key '{old}' is deprecated, use '{new}'", stacklevel=3)
            values.setdefault(new, values.pop(old))
            values.pop(old, None)
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(values) - known)
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {unknown}")
    cfg = normalize_config(cls(**values))  # YAML reads 5e-4 as a string
    cfg.validate()
    return cfg


def load_config(path: str | Path | None = None, data_dirs: list[str] | None = None, cls=None):
    """YAML (or JSON, which is YAML) file; a missing file is created with the defaults of ``cls``."""
    cls = cls or DistillationConfig
    values = {}
    if path:
        path = Path(path)
        if not path.exists():
            dump_yaml(cls(), path)
        values = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if data_dirs:
        values["data_dirs"] = data_dirs
    return _cfg_from_values(cls, values)
