import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class DistillationConfig:
    teacher: str = "dino-v2"
    teacher_variant: str = "l"
    teacher_input_size: int = 224
    student_variant: str = "S"
    student_patch_size: int = 14
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 8
    num_epochs: int = 100
    lr: float = 1e-4
    weight_decay: float = 0.04
    warmup_epochs: int = 5
    patch_weight: float = 1.0
    global_weight: float = 0.5
    amp: str = "bf16"
    output_dir: str = "experiments/unlabeled_distillation/runs"
    seed: int = 42
    data_dirs: list[str] | None = None
    resume: str | None = None

    def validate(self) -> None:
        if not self.data_dirs:
            raise ValueError("data_dirs must contain at least one folder, ZIP, or TAR image source")
        if self.teacher not in {"dino-v1", "dino-v2"}:
            raise ValueError("teacher must be 'dino-v1' or 'dino-v2'")
        if self.student_variant not in {"T", "S", "B"}:
            raise ValueError("student_variant must be T, S, or B")
        if self.teacher_input_size % 14 != 0 and self.teacher == "dino-v2":
            raise ValueError("DINOv2 teacher_input_size must be divisible by 14")
        if self.teacher_input_size % 16 != 0 and self.teacher == "dino-v1":
            raise ValueError("DINOv1 teacher_input_size must be divisible by 16")
        if self.amp not in {"bf16", "fp16", "off"}:
            raise ValueError("amp must be 'bf16', 'fp16', or 'off'")


def load_config(path: str | None = None, data_dirs: list[str] | None = None) -> DistillationConfig:
    values = json.loads(Path(path).read_text()) if path else {}
    if data_dirs:
        values["data_dirs"] = data_dirs
    cfg = DistillationConfig(**values)
    cfg.validate()
    return cfg
