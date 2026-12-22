"""Config and shared types of Efficient Teacher (https://arxiv.org/abs/2302.07577) with two detectors.

* ``model="fast_rcnn"`` (default): the two-stage Faster R-CNN of ``experiments/supervised_baselines/fast_rcnn``.
* ``model="yolo"``: the in-house YOLOv8, the one-stage setting of the paper.

Pseudo boxes are one flat (N, 8) tensor ``[batch_index, cx, cy, w, h, class, score, objectness]``, boxes
normalized to [0, 1]. ``score`` is objectness times the best class probability for YOLO and the class probability
for Faster R-CNN (``objectness`` is 1 there).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum

MODELS = ("fast_rcnn", "yolo")
# values that depend on the detector; a config field left at None takes the entry of its model
MODEL_DEFAULTS = {
    "fast_rcnn": {"weight_decay": 1e-4, "nms_iou_threshold": 0.5, "batch_labeled": 8, "batch_unlabeled": 8},
    "yolo": {"weight_decay": 5e-4, "nms_iou_threshold": 0.65, "batch_labeled": 16, "batch_unlabeled": 16},
}


@dataclass
class EfficientTeacherConfig:
    # --- detector ---
    model: str = "fast_rcnn"  # one of MODELS
    num_classes: int = 80
    # supervised checkpoint of the chosen model (fast_rcnn/fast_rcnn.py or yolo/yolo.py) to start from
    init_checkpoint: str | None = None
    variant: str = "s"  # yolo: components.cnn.yolo.YOLOVariant: s / m / l / xl
    # fast_rcnn: ResNet-FPN Faster R-CNN, see experiments/supervised_baselines/fast_rcnn/fast_rcnn_model.py
    backbone: str = "resnet50"
    pretrained_backbone: bool = True  # ImageNet weights (downloaded by torchvision); ignored by init_checkpoint
    backbone_checkpoint: str = ""  # alternatively a classifier.py checkpoint of the same ResNet
    trainable_layers: int = 3  # ResNet stages to train; 5 when the backbone starts from scratch

    # --- data / loading ---
    data_root: str = "./data/kaggle/coco/coco2017"
    unlabeled_root: str | None = None
    labeled_ratio: float = 0.1  # fraction labeled without unlabeled_root; 1.0 selects supervised-only training
    split_seed: int = 42  # same split as experiments/semi_detr for the same ratio and seed
    image_size: int = 640
    batch_labeled: int | None = None  # None: 8 (fast_rcnn) / 16 (yolo)
    batch_unlabeled: int | None = None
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
    weight_decay: float | None = None  # None: 1e-4 (fast_rcnn) / 5e-4 (yolo)
    grad_clip: float = 10.0
    amp: bool = True  # bf16 autocast
    seed: int = 42

    # --- teacher / Pseudo Label Assigner ---
    ema_decay: float = 0.999
    ema_tau: float = 2000.0  # decay ramp: ema_decay * (1 - exp(-updates / ema_tau))
    nms_iou_threshold: float | None = None  # None: 0.5 (fast_rcnn) / 0.65 (yolo)
    max_det: int = 100
    nms_on_cpu: bool = False  # if the torchvision CUDA NMS kernel does not support the GPU (also used by eval)
    tau_low: float = 0.1  # score <= tau_low: background
    tau_high: float = 0.6  # score >= tau_high: reliable; in between: uncertain
    obj_box_threshold: float = 0.99  # uncertain boxes with a higher objectness still train the box regression
    unsup_weight: float = 3.0
    # fast_rcnn only: Faster R-CNN also regresses boxes on pseudo boxes (the YOLO path always does for reliable ones).
    # Off by default as in Unbiased Teacher: box regression on noisy boxes of a two-stage head hurts more than it helps.
    unsup_box_loss: bool = False
    ignore_iou: float = 0.5  # fast_rcnn: proposals overlapping an uncertain box this much are not trained as background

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

    def __post_init__(self):
        if self.model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}, got {self.model!r}")

    def resolved(self) -> EfficientTeacherConfig:
        """Copy with the detector-dependent fields that are None replaced by the defaults of ``model``."""
        defaults = MODEL_DEFAULTS[self.model]
        return replace(self, **{k: v for k, v in defaults.items() if getattr(self, k) is None})


class Stage(StrEnum):
    BURN_IN = "burn_in"  # supervised only, no teacher
    SSOD = "ssod"  # + unlabeled images with pseudo labels of the EMA teacher
