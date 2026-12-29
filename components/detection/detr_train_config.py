"""Configs of the supervised DETR trainers in ``experiments/supervised_baselines/detr`` and ``detr_v2``.

Each field is a command line flag (``--field-name``; booleans also ``--no-field-name``) and a key of the YAML file
named by ``--path-config``.
"""

from dataclasses import dataclass, field


def _check(name: str, value, allowed: tuple) -> None:
    if value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")


@dataclass
class DetrTrainConfig:
    """``experiments/supervised_baselines/detr/detr.py``"""

    data_root: str = "./data/kaggle/coco/coco2017"
    output_dir: str = "runs/detr"  # checkpoints, report, log and config snapshot
    variant: str = "s"  # s / m / l / xl
    epochs: int = 100
    start_epoch: int = 0  # to resume: the last finished epoch of output_dir
    batch_size: int = 32
    image_size: int = 640  # square, divisible by 16
    learning_rate: float | None = None  # None: depends on the recipe
    recipe: str | None = None  # legacy / improved; None: improved for new runs, the saved recipe when resuming
    augment: bool = False  # joint random crop, affine, flip, color jitter and noise (as in YOLO), training only
    gradient_checkpointing: bool = False
    eval_map_every: int = 1  # COCO AP every N epochs, 0 disables
    num_workers: int | None = None  # None: chosen from the CPU count
    # distillation teacher
    teacher: str = "none"  # none / mae / dino / dino-v1 / dino-v2 / ijepa
    teacher_checkpoint: str | None = None
    teacher_variant: str = "auto"
    teacher_input_size: int | None = None
    teacher_input_norm: str | None = None  # none / imagenet / denormalize
    teacher_random_init: bool = False  # random teacher weights as a control
    eval_teacher: bool = True  # False skips the teacher in validation
    distill_weight: float = 0.1
    # attention: "deformable" is Deformable DETR (components.vit.deformable_*), much faster to converge
    attention: str = "standard"
    deformable_levels: int = 2  # 1-4 feature pyramid levels
    deformable_points: int = 4  # sampled points per head and level
    deformable_low_memory: bool = False  # recompute the sampling in backward (torch impl only)
    deformable_impl: str = "kernels"  # kernels (prebuilt CUDA kernel, needs `pip install kernels`) / torch
    box_refine: bool = True
    aux_loss: bool = True

    def __post_init__(self):
        _check("variant", self.variant, ("s", "m", "l", "xl"))
        _check("teacher", self.teacher, ("none", "mae", "dino", "dino-v1", "dino-v2", "ijepa"))
        _check("recipe", self.recipe, (None, "legacy", "improved"))
        _check("teacher_input_norm", self.teacher_input_norm, (None, "none", "imagenet", "denormalize"))
        _check("attention", self.attention, ("standard", "deformable"))
        _check("deformable_levels", self.deformable_levels, (1, 2, 3, 4))
        _check("deformable_impl", self.deformable_impl, ("kernels", "torch"))


@dataclass
class DetrDinoTrainConfig:
    """``experiments/supervised_baselines/detr/detr_dino.py``: DETR on a frozen DINO backbone."""

    data_root: str = "./data/kaggle/coco/coco2017"
    output_dir: str = "runs/detr_dino"
    variant: str = "s"  # trainable DETR variant: s / m / l / xl
    backbone: str = "dino-v2"  # dino (in-house checkpoint) / dino-v1 / dino-v2
    backbone_checkpoint: str | None = None  # in-house checkpoint or official raw weights
    backbone_variant: str = "auto"  # official: small / base (v2 also large / giant)
    backbone_input_size: int | None = None
    backbone_input_norm: str | None = None  # none / imagenet / denormalize
    image_size: int = 640
    augment: bool = False
    num_classes: int = 80
    batch_size: int = 2
    epochs: int = 100  # additional epochs within the saved schedule horizon
    start_epoch: int = 0
    learning_rate: float | None = None  # None: 2e-4 improved, 1e-3 legacy
    recipe: str | None = None
    num_workers: int | None = None
    seed: int = 42
    amp: bool = True
    eval_map_every: int = 1
    gradient_checkpointing: bool = False  # trainable DETR layers only

    def __post_init__(self):
        _check("variant", self.variant, ("s", "m", "l", "xl"))
        _check("backbone", self.backbone, ("dino", "dino-v1", "dino-v2"))
        _check("recipe", self.recipe, (None, "legacy", "improved"))
        _check("backbone_input_norm", self.backbone_input_norm, (None, "none", "imagenet", "denormalize"))


@dataclass
class DetrV2TrainConfig:
    """``experiments/supervised_baselines/detr_v2/detr_v2.py``: Deformable DETR with the recipe of the paper."""

    data_root: str = "./data/kaggle/coco/coco2017/"
    output_dir: str = "runs/detr_v2"
    backbone: str = "resnet50"  # resnet18 / resnet34 / resnet50 / resnet101
    backbone_weights: str = "imagenet"  # imagenet / none
    box_refine: bool = True
    two_stage: bool = True
    num_queries: int = 300
    encoder_layers: int = 6
    decoder_layers: int = 6
    num_classes: int = 80
    batch_size: int = 2
    epochs: int = 50  # total epochs of the run
    lr_drop: int = 40  # epoch after which the rates drop tenfold
    learning_rate: float = 2e-4
    backbone_lr: float | None = None  # None: a tenth of learning_rate with ImageNet weights
    weight_decay: float = 1e-4
    warmup_steps: int = 0
    grad_clip: float = 0.1
    augment: bool = True
    scales: list[int] = field(  # short sides of the multi-scale training (PAPER_SCALES in detr_v2/data.py); YAML only
        default_factory=lambda: [480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800]
    )
    max_size: int = 1333  # long side limit
    deformable_impl: str = "kernels"  # kernels / torch
    amp: bool = True
    grad_checkpoint: bool = False  # recompute layers to save memory
    eval_interval: int = 1
    num_workers: int | None = None
    seed: int = 42
    max_steps: int = -1  # limit of steps per epoch (smoke tests)
    accumulate: int = 1  # batches per optimizer step
    log_interval: int = 50  # batches between progress lines, 0 = off
    group_aspect: bool = True  # less padding
    save_interval: int = 1000  # optimizer steps between saves, 0 = off
    tasks: str = "det"  # space or comma separated subset of det / seg / pose
    pose_head: str = "decoder"  # decoder / query, see the README
    mask_weight: float = 1.0  # factor on the mask losses
    keypoint_weight: float = 1.0  # factor on the keypoint losses
    resume: str | None = None  # last.pth / epoch_*.pth of a V2 run
    eval_only: bool = False  # evaluate the --resume checkpoint

    def __post_init__(self):
        _check("backbone", self.backbone, ("resnet18", "resnet34", "resnet50", "resnet101"))
        _check("backbone_weights", self.backbone_weights, ("imagenet", "none"))
        _check("deformable_impl", self.deformable_impl, ("kernels", "torch"))
        _check("pose_head", self.pose_head, ("decoder", "query"))
        _check("tasks", set(self.tasks.replace(",", " ").split()) <= {"det", "seg", "pose"}, (True,))
