"""Config and shared types of Efficient Teacher (https://arxiv.org/abs/2302.07577) on the in-house YOLO.

Pseudo boxes are one flat (N, 8) tensor ``[batch_index, cx, cy, w, h, class, score, objectness]``, boxes
normalized to [0, 1]. ``score`` is objectness times the best class probability.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


@dataclass
class EfficientTeacherConfig:
    # --- detector ---
    variant: str = "s"  # components.cnn.yolo.YOLOVariant: s / m / l / xl
    num_classes: int = 80
    # supervised experiments/supervised_baselines/yolo/yolo.py checkpoint to start from
    init_checkpoint: str | None = None

    # --- data / loading ---
    data_root: str = "./data/kaggle/coco/coco2017"
    unlabeled_root: str | None = None
    labeled_ratio: float = 0.1  # fraction labeled without unlabeled_root; 1.0 selects supervised-only training
    split_seed: int = 42  # same split as experiments/semi_detr for the same ratio and seed
    image_size: int = 640
    batch_labeled: int = 16
    batch_unlabeled: int = 16
    num_workers: int = -1  # total for both train loaders; -1: usable CPUs (cgroup aware) minus one, max 16
    prefetch_factor: int = 4
    pin_memory: bool = True
    persistent_workers: bool = True

    # --- schedule ---
    burn_in_iters: int = 30_000  # set equal to total_iters for the supervised baseline
    total_iters: int = 120_000
    warmup_iters: int = 1_000
    learning_rate: float = 1e-2  # SGD, as in experiments/supervised_baselines/yolo/yolo.py
    final_lr_fraction: float = 0.01
    weight_decay: float = 5e-4
    grad_clip: float = 10.0
    amp: bool = True  # bf16 autocast
    seed: int = 42

    # --- teacher / Pseudo Label Assigner ---
    ema_decay: float = 0.999
    ema_tau: float = 2000.0  # decay ramp: ema_decay * (1 - exp(-updates / ema_tau))
    nms_iou_threshold: float = 0.65
    max_det: int = 100
    nms_on_cpu: bool = False  # if the torchvision CUDA NMS kernel does not support the GPU (also used by eval)
    tau_low: float = 0.1  # score <= tau_low: background
    tau_high: float = 0.6  # score >= tau_high: reliable; in between: uncertain
    obj_box_threshold: float = 0.99  # uncertain boxes with a higher objectness still train the box regression
    unsup_weight: float = 3.0

    # --- Epoch Adaptor (not implemented yet) ---
    domain_adaptation: bool = False
    adaptive_thresholds: bool = False

    # --- bookkeeping ---
    log_interval: int = 50
    ckpt_interval: int = 5_000
    eval_interval: int = 5_000
    eval_batch_size: int = 16
    output_dir: str = "runs/efficient_teacher"
    resume: str | None = None


class Stage(StrEnum):
    BURN_IN = "burn_in"  # supervised only, no teacher
    SSOD = "ssod"  # + unlabeled images with pseudo labels of the EMA teacher
