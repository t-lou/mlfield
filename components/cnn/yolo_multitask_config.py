"""Config of the multi-task YOLO training (``experiments/supervised_baselines/yolo_multitask/train.py``)."""

from dataclasses import dataclass


@dataclass
class YOLOMultiTaskConfig:
    data_root: str = "./data/kaggle/coco/coco2017"
    tasks: str = "det"  # space or comma separated subset of det / seg / pose, "det" is required, e.g. "det seg pose"
    variant: str = "s"  # s / m / l / xl
    image_size: int = 640  # multiple of 32
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 1e-2
    warmup_epochs: int = 5
    # loss weights (YOLOv8 gains for seg / pose); the detection weight is 1
    mask_weight: float = 7.5
    kpt_weight: float = 12.0
    kpt_vis_weight: float = 1.0
    grad_clip: float = 10.0  # per head, 0 disables
    ema_decay: float = 0.9999  # 0 disables the EMA
    amp: bool = True
    nms_on_cpu: bool = False
    seed: int = 42
    num_workers: int | None = None  # None: chosen from the CPU count
    max_steps: int = -1  # training steps per epoch, -1: all
    max_val_images: int = -1  # validate on the first N images, -1: all
    eval_ap_interval: int = 5  # COCO AP every N epochs and after the last
    save_interval: int = 10
    output_dir: str = "runs/yolo_multitask"
    resume: bool = False  # continue from the latest epoch checkpoint in output_dir
