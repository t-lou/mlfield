"""Efficient Teacher (https://arxiv.org/abs/2302.07577) on the in-house YOLOv8 detector.

Data splitting matches experiments/semi_detr: without --unlabeled-root the COCO train split is divided once by
--labeled-ratio and --split-seed. For the supervised baseline set --burn-in-iters equal to --total-iters.

--init-checkpoint starts from a checkpoint of experiments/image_mae/yolo.py. Such a checkpoint must have been
trained on the labeled subset only; one trained on all of COCO train has already seen the "unlabeled" labels.

python experiments/efficient_teacher/train.py --labeled-ratio 0.1
python experiments/efficient_teacher/train.py --labeled-ratio 0.1 --burn-in-iters 120000
python experiments/efficient_teacher/train.py --labeled-ratio 1.0 --unlabeled-root ./data/unlabeled
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root -> `components`

import argparse
from dataclasses import fields

import torch
from components.cnn.yolo import YOLOv8, YOLOVariant
from components.dataset.coco_like_detection_dataset import COCOLikeDetectionDataset
from components.dataset.image_only_dataset import ImageOnlyFolderDataset
from components.efficient_teacher.efficient_teacher import EfficientTeacher
from components.efficient_teacher.efficient_teacher_defs import EfficientTeacherConfig
from components.efficient_teacher.epoch_adaptor import check_supported
from components.semi_detr.split import split_indices
from components.utils.config import dump_yaml, load_yaml
from components.utils.logger import configure_logger, logger
from torch.utils.data import Dataset, Subset
from torchvision.transforms import Compose, PILToTensor, Resize

from experiments.efficient_teacher.efficient_teacher_trainer import EfficientTeacherTrainer
from experiments.efficient_teacher.evaluation import APEvaluator
from experiments.image_mae.yolo import (
    YOLOTrainingAugmentation,
    _assign_cells,
    _effective_cpu_count,
    compute_yolo_loss,
)


class _COCOImages(Dataset):
    def __init__(self, dataset: COCOLikeDetectionDataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset.load_image(index)[0]


def build_datasets(cfg: EfficientTeacherConfig) -> tuple[Dataset, Dataset | None]:
    labeled = COCOLikeDetectionDataset(
        cfg.data_root,
        split="train",
        image_size=cfg.image_size,
        # geometry only; color jitter and noise run on the device (trainer)
        yolo_transform=YOLOTrainingAugmentation(cfg.image_size, photometric=False),
        return_uint8=True,
    )
    unlabeled = None
    if cfg.unlabeled_root:
        transform = Compose([Resize((cfg.image_size, cfg.image_size)), PILToTensor()])
        transform.min_decode_size = cfg.image_size  # JPEG draft decoding (image_only_dataset)
        unlabeled = ImageOnlyFolderDataset([cfg.unlabeled_root], transform=transform)
    if cfg.labeled_ratio == 1:
        return labeled, unlabeled
    labeled_indices, rest = split_indices(len(labeled), cfg.labeled_ratio, cfg.split_seed)
    if unlabeled is None:
        unlabeled = Subset(_COCOImages(labeled), rest)
    else:
        labeled_indices = range(len(labeled))  # external folder: use the whole labeled split, as semi_detr does
    return Subset(labeled, labeled_indices), unlabeled


def load_initial_weights(student: YOLOv8, path: str) -> None:
    """EMA weights of a yolo.py checkpoint if present; distillation adapter weights are ignored."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("ema_state_dict") or checkpoint.get("model_state_dict", checkpoint)
    state = {k: v for k, v in state.items() if not k.startswith("backbone.teacher_adapter.")}
    student.load_state_dict(state)


def parse_args() -> EfficientTeacherConfig:
    parser = argparse.ArgumentParser(description="Train YOLO with Efficient Teacher.")
    parser.add_argument(
        "--path-config",
        type=Path,
        default=Path("experiments/efficient_teacher/default_efficient_teacher.yaml"),
        help="Path to YAML configuration (missing files are created with defaults).",
    )
    for f in fields(EfficientTeacherConfig):
        flag = "--" + f.name.replace("_", "-")
        kind = str(f.type).split(" | ")[0]
        if kind == "bool":
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
        else:
            parser.add_argument(flag, type={"int": int, "float": float}.get(kind, str), default=None)
    args = vars(parser.parse_args())
    config_path = args.pop("path_config")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = load_yaml(config_path, EfficientTeacherConfig)
    for name, value in args.items():
        if value is not None:
            setattr(cfg, name, value)
    return cfg


def main() -> None:
    cfg = parse_args()
    check_supported(cfg)
    if not 0 < cfg.labeled_ratio <= 1:
        raise ValueError("labeled_ratio must be greater than 0 and at most 1")
    if not 0 < cfg.tau_low <= cfg.tau_high <= 1:
        raise ValueError("thresholds must satisfy 0 < tau_low <= tau_high <= 1")
    configure_logger("efficient_teacher", log_dir=cfg.output_dir)
    torch.manual_seed(cfg.seed)
    cpu_count = _effective_cpu_count()
    if cfg.num_workers < 0:
        cfg.num_workers = max(1, min(cpu_count - 1, 16))
    # PyTorch sizes its thread pool by the host's cores, which oversubscribes a container's CPU quota
    torch.set_num_threads(max(1, min(8, cpu_count - cfg.num_workers)))
    dump_yaml(cfg, Path(cfg.output_dir) / "config.yaml")
    logger.info("Config: %s", cfg)

    labeled, unlabeled = build_datasets(cfg)
    logger.info("Dataset: labeled=%d unlabeled=%d", len(labeled), 0 if unlabeled is None else len(unlabeled))
    if unlabeled is None and cfg.burn_in_iters < cfg.total_iters:
        logger.warning("No unlabeled images (labeled_ratio=1 without unlabeled_root): supervised-only training")

    student = YOLOv8.from_variant(YOLOVariant[cfg.variant.upper()], num_classes=cfg.num_classes)
    if cfg.init_checkpoint:
        load_initial_weights(student, cfg.init_checkpoint)
    model = EfficientTeacher(student, cfg, compute_yolo_loss, _assign_cells)
    if cfg.init_checkpoint:
        model.ema_updates = int(10 * cfg.ema_tau)  # pretrained weights: no decay ramp
    EfficientTeacherTrainer(model, cfg, labeled, unlabeled, evaluator=APEvaluator(cfg)).train()


if __name__ == "__main__":
    main()
