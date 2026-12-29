"""Efficient Teacher (https://arxiv.org/abs/2302.07577) with Faster R-CNN (default) or the in-house YOLOv8.

The paper itself is built on the one-stage YOLOv5. ``--model yolo`` is that setting; ``--model fast_rcnn`` (default)
transfers the Pseudo Label Assigner (reliable / uncertain / background by two score thresholds) to the two-stage
detector of experiments/supervised_baselines/fast_rcnn, see components/efficient_teacher/two_stage.py.

Data splitting matches experiments/semi_detr: without --unlabeled-root the COCO train split is divided once by
--labeled-ratio and --split-seed. For the supervised baseline set --burn-in-iters equal to --total-iters.

--init-checkpoint starts from a checkpoint of the matching supervised script (fast_rcnn/fast_rcnn.py or
yolo/yolo.py). Such a checkpoint must
have been trained on the labeled subset only; one trained on all of COCO train has already seen the "unlabeled" labels.

python experiments/efficient_teacher/train.py --labeled-ratio 0.1
python experiments/efficient_teacher/train.py --labeled-ratio 0.1 --model yolo
python experiments/efficient_teacher/train.py --labeled-ratio 0.1 --burn-in-iters 120000
python experiments/efficient_teacher/train.py --labeled-ratio 1.0 --unlabeled-root ./data/unlabeled
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root -> `components`

import argparse

import torch
from components.augmentation.detr import DETRTrainingAugmentation
from components.dataset.coco_like_detection_dataset import COCOLikeDetectionDataset, Mode
from components.dataset.image_only_dataset import ImageOnlyFolderDataset
from components.detection.fast_rcnn import (
    FastRCNNConfig,
    build_fast_rcnn,
    to_torchvision_targets,
)
from components.detection.fast_rcnn_training import build_sgd_optimizer, collate_detection_batch, images_to_float
from components.detection.yolo import YOLOv8, YOLOVariant
from components.detection.yolo_loss import assign_cells, compute_yolo_loss
from components.efficient_teacher.efficient_teacher import EfficientTeacher
from components.efficient_teacher.efficient_teacher_defs import EfficientTeacherConfig
from components.efficient_teacher.epoch_adaptor import check_supported
from components.efficient_teacher.teacher_student import TeacherStudent
from components.efficient_teacher.two_stage import EfficientTeacherRCNN
from components.semi_detr.split import split_indices
from components.utils.checkpoint_io import load_checkpoint
from components.utils.config import parse_config_args
from components.utils.cpu import effective_cpu_count
from components.utils.logger import logger
from components.utils.run import setup_run
from torch import nn
from torch.utils.data import Dataset, Subset
from torchvision.transforms import Compose, PILToTensor, Resize

from experiments.efficient_teacher.efficient_teacher_trainer import EfficientTeacherTrainer
from experiments.efficient_teacher.evaluation import APEvaluator, RCNNEvaluator
from experiments.supervised_baselines.yolo.yolo import YOLOTrainingAugmentation


class _COCOImages(Dataset):
    def __init__(self, dataset: COCOLikeDetectionDataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset.load_image(index)[0]


def build_datasets(cfg: EfficientTeacherConfig) -> tuple[Dataset, Dataset | None]:
    # geometry only; color jitter and noise run on the device (trainer)
    if cfg.model == "yolo":
        labeled = COCOLikeDetectionDataset(
            cfg.data_root,
            split="train",
            image_size=cfg.image_size,
            yolo_transform=YOLOTrainingAugmentation(cfg.image_size, photometric=False),
            return_uint8=True,
        )
    else:
        labeled = COCOLikeDetectionDataset(
            cfg.data_root,
            split="train",
            image_size=cfg.image_size,
            mode=Mode.DETR,
            detr_transform=DETRTrainingAugmentation(cfg.image_size, photometric=False),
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


def frcnn_config(cfg: EfficientTeacherConfig) -> FastRCNNConfig:
    """Detector config of the Faster R-CNN student. Without any pretrained weights all stages are trained."""
    pretrained = cfg.pretrained_backbone and not cfg.init_checkpoint and not cfg.backbone_checkpoint
    from_classifier = bool(cfg.backbone_checkpoint) and not cfg.init_checkpoint
    return FastRCNNConfig(
        num_classes=cfg.num_classes,
        backbone=cfg.backbone,
        pretrained_backbone=pretrained,
        backbone_checkpoint=cfg.backbone_checkpoint if from_classifier else "",
        trainable_layers=cfg.trainable_layers if pretrained or from_classifier or cfg.init_checkpoint else 5,
        image_size=cfg.image_size,
        box_nms_thresh=cfg.nms_iou_threshold,
        box_detections_per_img=cfg.max_det,
    )


def load_initial_rcnn_weights(student: nn.Module, path: str, cfg: FastRCNNConfig) -> None:
    """Weights of a ``fast_rcnn.py`` checkpoint; its architecture must match."""
    checkpoint = load_checkpoint(path)
    saved = checkpoint["config"]
    for key in ("backbone", "num_classes"):
        if saved[key] != getattr(cfg, key):
            raise ValueError(f"{path} has {key}={saved[key]!r}, the config asks for {getattr(cfg, key)!r}")
    student.load_state_dict(checkpoint["model"])


def build_model(cfg: EfficientTeacherConfig) -> TeacherStudent:
    if cfg.model == "yolo":
        student = YOLOv8.from_variant(YOLOVariant[cfg.variant.upper()], num_classes=cfg.num_classes)
        if cfg.init_checkpoint:
            load_initial_weights(student, cfg.init_checkpoint)
        return EfficientTeacher(student, cfg, compute_yolo_loss, assign_cells)
    rcnn_cfg = frcnn_config(cfg)
    student = build_fast_rcnn(rcnn_cfg, load_pretrained=not cfg.init_checkpoint)
    if cfg.init_checkpoint:
        load_initial_rcnn_weights(student, cfg.init_checkpoint, rcnn_cfg)
    return EfficientTeacherRCNN(student, cfg)


def build_trainer(
    cfg: EfficientTeacherConfig, model: TeacherStudent, labeled: Dataset, unlabeled: Dataset | None
) -> EfficientTeacherTrainer:
    if cfg.model == "yolo":
        return EfficientTeacherTrainer(model, cfg, labeled, unlabeled, evaluator=APEvaluator(cfg))

    def prepare(images, targets):
        device = next(model.student.parameters()).device
        return images_to_float(images, device, color_jitter=True), to_torchvision_targets(targets, device)

    return EfficientTeacherTrainer(
        model,
        cfg,
        labeled,
        unlabeled,
        evaluator=RCNNEvaluator(cfg),
        collate_fn=collate_detection_batch,
        prepare=prepare,
        build_optimizer=lambda student, c: build_sgd_optimizer(student, c.learning_rate, 0.9, c.weight_decay),
        channels_last=False,
    )


def parse_args() -> EfficientTeacherConfig:
    parser = argparse.ArgumentParser(description="Train a detector with Efficient Teacher.")
    return parse_config_args(
        parser, EfficientTeacherConfig, "experiments/efficient_teacher/default_efficient_teacher.yaml"
    )


def main() -> None:
    cfg = parse_args().resolved()
    check_supported(cfg)
    if not 0 < cfg.labeled_ratio <= 1:
        raise ValueError("labeled_ratio must be greater than 0 and at most 1")
    if not 0 < cfg.tau_low <= cfg.tau_high <= 1:
        raise ValueError("thresholds must satisfy 0 < tau_low <= tau_high <= 1")
    torch.manual_seed(cfg.seed)
    cpu_count = effective_cpu_count()
    if cfg.num_workers < 0:
        cfg.num_workers = max(1, min(cpu_count - 1, 16))
    # PyTorch sizes its thread pool by the host's cores, which oversubscribes a container's CPU quota
    torch.set_num_threads(max(1, min(8, cpu_count - cfg.num_workers)))
    setup_run("efficient_teacher", cfg.output_dir, cfg)  # after the worker count above is resolved

    labeled, unlabeled = build_datasets(cfg)
    logger.info("Dataset: labeled=%d unlabeled=%d", len(labeled), 0 if unlabeled is None else len(unlabeled))
    if unlabeled is None and cfg.burn_in_iters < cfg.total_iters:
        logger.warning("No unlabeled images (labeled_ratio=1 without unlabeled_root): supervised-only training")

    model = build_model(cfg)
    if cfg.init_checkpoint:
        model.ema_updates = int(10 * cfg.ema_tau)  # pretrained weights: no decay ramp
    build_trainer(cfg, model, labeled, unlabeled).train()


if __name__ == "__main__":
    main()
