"""Configs of the supervised baselines in ``experiments/supervised_baselines`` (``yolo``, ``fast_rcnn``, ``classifier``) and of
``experiments/fixmatch``.

Each field is a command line flag (``--field-name``; booleans also ``--no-field-name``) and a key of the YAML file
named by ``--path-config``.
"""

from dataclasses import dataclass


def _check(name: str, value, allowed: tuple) -> None:
    if value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")


@dataclass
class YoloTrainConfig:
    """``experiments/supervised_baselines/yolo/yolo.py``"""

    data_root: str = "./data/kaggle/coco/coco2017"
    output_dir: str = "runs/yolo"  # checkpoints, report, log and config snapshot
    variant: str = "s"  # s / m / l / xl
    epochs: int = 100
    start_epoch: int = 0  # to resume: the last finished epoch of output_dir
    batch_size: int = 32  # GPU memory: 30GB 32-64, 4GB 4-8
    learning_rate: float = 1e-2  # SGD peak lr
    num_workers: int | None = None  # None: one per usable CPU minus one (max 16)
    max_steps: int = -1  # steps per epoch, -1 = all
    loss: str = "v2"  # v2 (anchor free, CIoU, AP evaluation) / legacy (loss up to version 1)
    amp: bool = True
    amp_dtype: str = "bfloat16"  # bfloat16 / float16
    ema_decay: float = 0.9999  # EMA weights used for validation, 0 = off
    grad_clip: float = 10.0  # 0 = no clipping
    augment: bool = False  # random crop, affine, flip, color jitter and noise, training only
    eval_ap: bool = True  # False skips the AP computation
    eval_ap_interval: int = 1
    nms_on_cpu: bool = False  # validation NMS on CPU (torchvision CUDA kernel without support for the GPU)
    report_path: str | None = None  # None: <output_dir>/training_report.json
    # distillation teacher
    teacher: str = "none"  # none / mae / dino / dino-v1 / dino-v2 / ijepa
    teacher_checkpoint: str | None = None
    teacher_variant: str = "auto"
    teacher_input_size: int | None = None
    teacher_input_norm: str | None = None  # none / imagenet / denormalize
    teacher_random_init: bool = False  # control: the checkpoint's architecture with random weights
    eval_teacher: bool = True  # False skips the teacher in validation (faster)
    distill_weight: float = 0.1  # start value
    distill_loss: str = "cosine_mse"  # mse / cosine / cosine_mse
    distill_schedule: str = "cosine"  # constant / linear / cosine
    distill_final_fraction: float = 0.0  # weight at the end as a fraction of distill_weight
    distill_fg_floor: float = 1.0  # weight of background cells, 1.0 = no foreground weighting
    distill_batch_fraction: str = "auto"  # 'auto' (teacher at most +50% step time) or a number in (0, 1]

    def __post_init__(self):
        _check("variant", self.variant, ("s", "m", "l", "xl"))
        _check("teacher", self.teacher, ("none", "mae", "dino", "dino-v1", "dino-v2", "ijepa"))
        _check("teacher_input_norm", self.teacher_input_norm, (None, "none", "imagenet", "denormalize"))
        _check("loss", self.loss, ("v2", "legacy"))
        _check("amp_dtype", self.amp_dtype, ("bfloat16", "float16"))
        _check("distill_loss", self.distill_loss, ("mse", "cosine", "cosine_mse"))
        _check("distill_schedule", self.distill_schedule, ("constant", "linear", "cosine"))


@dataclass
class FastRCNNTrainConfig:
    """``experiments/supervised_baselines/fast_rcnn/fast_rcnn.py``"""

    data_root: str = "./data/kaggle/coco/coco2017"
    output_dir: str = "runs/fast_rcnn"
    backbone: str = "resnet50"
    pretrained_backbone: bool = False  # ImageNet weights for the backbone
    backbone_checkpoint: str = ""  # classifier.py checkpoint of the same ResNet (instead of pretrained_backbone)
    trainable_layers: int = 5  # ResNet stages to train, 5 = all
    num_classes: int = 80
    image_size: int = 640
    epochs: int = 12
    batch_size: int = 8
    learning_rate: float = 0.01  # SGD peak lr
    weight_decay: float = 1e-4
    warmup_iters: int = 500
    grad_clip: float = 10.0  # 0 = no clipping
    amp: bool = True
    amp_dtype: str = "bfloat16"
    augment: bool = False  # shared detection augmentation (as yolo / detr)
    max_steps: int = -1  # steps (and val batches) per epoch, -1 = all
    eval_ap_interval: int = 1  # AP every N epochs, 0 = never
    num_workers: int | None = None
    seed: int = 42
    resume: bool = False  # continue from the newest epoch checkpoint in output_dir

    def __post_init__(self):
        _check("amp_dtype", self.amp_dtype, ("bfloat16", "float16"))


@dataclass
class ClassifierTrainConfig:
    """``experiments/supervised_baselines/classifier/classifier.py``"""

    data_root: str = "./data/imagenet"  # train/ and val/ (or test/) class folders, may be nested
    output_dir: str = "runs/classifier"
    arch: str = "resnet50"  # torchvision model, deit_tiny/small/base or convnet_tiny/small/base
    patch_size: int = 0  # stem / patch size of deit_* and convnet_*, 0 = default
    width_mult: float = 1.0  # channel multiplier of convnet_*
    match_capacity_of: str = ""  # size a convnet_* arch like this model (e.g. deit_small), see capacity.py
    match_metric: str = "params"  # params / flops
    reference_patch_size: int = 0  # patch size of the match_capacity_of model, 0 = default
    pretrained: bool = False  # torchvision ImageNet weights (not for DeiT)
    image_size: int = 224
    epochs: int = 100
    batch_size: int = 128
    optimizer: str = "adamw"  # adamw / sgd
    learning_rate: float | None = None  # peak lr; None: AdamW 1e-3 / SGD 0.1 per 1024 / 256 images
    weight_decay: float | None = None  # None: AdamW 0.05, SGD 5e-5
    warmup_epochs: int = 5
    label_smoothing: float = 0.1
    mixup_cutmix: bool = False  # DeiT-style Mixup / CutMix with soft targets
    ema_decay: float = 0.0  # EMA weights used for validation, 0 = off
    grad_clip: float = 0.0  # 0 = no clipping
    amp: bool = True
    amp_dtype: str = "bfloat16"
    max_steps: int = -1  # steps (and val batches) per epoch, -1 = all
    num_workers: int | None = None
    seed: int = 42
    cache: str = "auto"  # auto / on / off: decode small equal-size datasets once and augment on the device
    cache_max_mb: int = 4096  # pixel budget of the cache (train + val)
    resume: bool = False  # continue from the newest epoch checkpoint in output_dir

    def __post_init__(self):
        _check("match_metric", self.match_metric, ("params", "flops"))
        _check("optimizer", self.optimizer, ("adamw", "sgd"))
        _check("amp_dtype", self.amp_dtype, ("bfloat16", "float16"))
        _check("cache", self.cache, ("auto", "on", "off"))


@dataclass
class FixMatchTrainConfig:
    """``experiments/fixmatch/fixmatch.py``; the defaults are the CIFAR-10 setting of arXiv:2001.07685."""

    data_root: str = "./data/cifar10"  # train/ and val/ (or test/) class folders, as for classifier.py
    unlabeled_root: str = ""  # extra unlabeled images (any folder), e.g. STL-10 ``unlabeled``
    output_dir: str = "runs/fixmatch"
    arch: str = "wrn_28_2"  # CIFAR-100: wrn_28_8, STL-10: wrn_37_2; or any classifier.py arch
    image_size: int = 32
    num_labels: int = 250  # total labeled images, the same number per class
    label_seed: int = 0  # which images are labeled (the paper reports 5 such folds)
    batch_size: int = 64  # labeled images per step (B)
    mu: int = 7  # unlabeled images per labeled one; 0 = supervised baseline on the labeled images
    steps: int = 2**20  # training steps (K)
    eval_interval: int = 1024  # steps between evaluations and checkpoints
    learning_rate: float = 0.03  # decays as cos(7 pi k / 16 K)
    weight_decay: float = 5e-4  # CIFAR-100: 1e-3
    momentum: float = 0.9
    nesterov: bool = True
    threshold: float = 0.95  # confidence a pseudo label needs (tau)
    lambda_u: float = 1.0  # weight of the unlabeled loss
    ema_decay: float = 0.999
    strong_augment: str = "ra"  # ra (RandAugment) / cta (CTAugment)
    flip: bool = True  # --no-flip for digits (SVHN)
    translate: float = 0.125  # largest shift of the weak augmentation
    amp: bool = True
    amp_dtype: str = "bfloat16"
    num_workers: int | None = None
    cache_max_mb: int = 4096  # decoded images of the native size kept in memory, 0 = off
    keep_checkpoints: int = 1  # newest epoch_<n>.pth files to keep
    seed: int = 42
    resume: bool = False  # continue from the newest checkpoint in output_dir

    def __post_init__(self):
        _check("strong_augment", self.strong_augment, ("ra", "cta"))
        _check("amp_dtype", self.amp_dtype, ("bfloat16", "float16"))
        for name in ("num_labels", "batch_size", "steps", "eval_interval", "keep_checkpoints", "image_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if self.mu < 0 or not 0 <= self.threshold <= 1 or not 0 <= self.ema_decay < 1 or not 0 <= self.translate < 1:
            raise ValueError("need mu >= 0, threshold in [0, 1], ema_decay and translate in [0, 1)")
