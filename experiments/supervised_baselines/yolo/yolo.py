"""
YOLOv8-s Object Detection with Optional Knowledge Distillation

This module implements YOLOv8-s (small variant) for COCO object detection.
It includes an optional knowledge distillation feature using pretrained models
(MAE, DINO, I-JEPA, or others) as teacher models to accelerate training.
The reusable detector and inference decoder live in ``components.detection.yolo``.

Knowledge Distillation Overview:
- Teacher model (frozen) provides rich self-supervised visual features learned from ImageNet
- These features guide YOLO's backbone to learn better representations
- Benefit: Faster convergence, fewer epochs needed, better generalization
- The distillation is OPTIONAL - switch between different teachers by changing teacher_model parameter

Supported Teacher Models:
1. MAE (Masked Autoencoder): Learns by reconstructing masked patches
2. DINO: Vision Transformer with knowledge distillation
3. I-JEPA: Predicts features of masked regions from visible regions
4. None: Train without distillation for comparison

Why Teacher Models Help:
1. Learned from massive unlabeled data (ImageNet) → generic visual knowledge
2. Features act as regularization signal, smoothing YOLO's loss landscape
3. Student (YOLO) doesn't need to learn everything from scratch on COCO

    python experiments/supervised_baselines/yolo/yolo.py --data-root data/coco2017 --output-dir runs/yolo
    python experiments/supervised_baselines/yolo/yolo.py --path-config my_run.yaml --teacher dino-v2
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # project root -> `components`

import argparse
import json
import math
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass

import torch
from components.augmentation.cnn_augmentations import xywh_to_xyxy
from components.augmentation.yolo import YOLOTrainingAugmentation
from components.dataset.coco_like_detection_dataset import COCOLikeDetectionDataset
from components.definitions.baseline_train_config import YoloTrainConfig
from components.detection.coco_batches import collate_coco_detection, split_flat_targets
from components.detection.metrics import average_precision, pairwise_iou
from components.detection.yolo import (
    YOLOArchConfig,
    YOLOv8,
    YOLOVariant,
    _reshape_yolo_prediction,
    decode_predictions,
)
from components.detection.yolo_loss import _build_dense_targets, _flatten_targets, compute_yolo_loss
from components.detection.yolo_training import (
    ImagePreprocessor,
    ModelEMA,
    YOLOConfig,
    build_yolo_optimizer,
    write_training_report,
)
from components.distillation.teacher_models import create_teacher_model
from components.utils.config import parse_config_args
from components.utils.cpu import effective_cpu_count
from components.utils.device import get_device, resolve_num_workers
from components.utils.logger import logger
from components.utils.run import setup_run
from components.utils.sampler import EPOCH_SEED_STEP, EpochSampler
from components.utils.train_utils import backward_step
from torch.utils.data import DataLoader


def _should_save_checkpoint(epoch: int, final_epoch: int) -> bool:
    return epoch % 10 == 0 or epoch == final_epoch


# ---- v2 loss: anchor free, cell-relative boxes, CIoU, three positive cells per object -------------------


# ============================================================================
# Training Script
# ============================================================================


def _auto_num_workers(cpu_count: int, max_workers: int = 16) -> int:
    """One worker per usable CPU, one CPU left for the main process (CUDA launches, pinning, logging)."""
    return max(1, min(cpu_count - 1, max_workers)) if cpu_count > 1 else 0


def _evaluate_validation_proxy(model, data_loader, device, distill_weight):
    """Return a lightweight validation proxy based on loss and assigned box matches."""
    model.eval()
    total_loss = torch.zeros((), device=device)
    total_detection_loss = torch.zeros((), device=device)
    total_distill_loss = torch.zeros((), device=device)
    total_matches = torch.zeros((), device=device)
    total_targets = torch.zeros((), device=device)

    with torch.no_grad():
        preprocess = ImagePreprocessor(device)
        for images, targets, _ in data_loader:
            images = preprocess(images)
            predictions, distill_loss = model(images)
            detection_loss = compute_yolo_loss(predictions, targets, num_classes=model.num_classes, device=device)
            total_loss += (detection_loss + distill_weight * distill_loss).detach()
            total_detection_loss += detection_loss.detach()
            total_distill_loss += distill_loss.detach()

            target_maps = _build_dense_targets(predictions, targets, model.num_classes, device)
            for prediction, (_, box_target, class_target, positive_mask) in zip(predictions, target_maps):
                prediction = _reshape_yolo_prediction(prediction, model.num_classes)
                predicted_boxes = torch.sigmoid(prediction[..., :4])[positive_mask]
                target_boxes = box_target[positive_mask]
                predicted_classes = prediction[..., 5:][positive_mask].argmax(dim=-1)
                target_classes = class_target[positive_mask].argmax(dim=-1)

                total_targets += positive_mask.sum()
                if predicted_boxes.numel() == 0:
                    continue

                iou = pairwise_iou(xywh_to_xyxy(predicted_boxes), xywh_to_xyxy(target_boxes))
                total_matches += ((iou > 0.5) & (predicted_classes == target_classes)).sum()

    model.train()
    num_batches = max(len(data_loader), 1)
    match_rate = float(total_matches / total_targets.clamp(min=1.0))
    return (
        float(total_loss / num_batches),
        match_rate,
        float(total_detection_loss / num_batches),
        float(total_distill_loss / num_batches),
    )


@torch.no_grad()
def _evaluate(
    model,
    data_loader,
    device,
    distill_weight,
    num_classes,
    loss_type="v2",
    amp_context=None,
    compute_ap=True,
    with_teacher=True,
    nms_on_cpu=False,
    preprocess=None,
):
    """Validation loss and (optionally) AP50 / AP of the model on a detection loader.

    Returns a dict with "loss", "detection_loss", "distill_loss" and, with ``compute_ap``, "ap50" and "ap".
    AP needs the v2 box parametrization, so it is only available for ``loss_type="v2"``.
    """
    amp_context = amp_context if amp_context is not None else nullcontext()
    compute_ap = compute_ap and loss_type == "v2"
    model.eval()
    total_detection = torch.zeros((), device=device)
    total_distill = torch.zeros((), device=device)
    detections, ground_truths = [], []
    preprocess = preprocess if preprocess is not None else ImagePreprocessor(device)

    for images, targets, _ in data_loader:
        batch_size = images.shape[0]
        images = preprocess(images)
        with amp_context:
            predictions, distill_loss = model(images, with_teacher=with_teacher)
        predictions = [p.float() for p in predictions]
        total_detection += compute_yolo_loss(
            predictions, targets, num_classes=num_classes, device=device, loss_type=loss_type
        ).detach()
        total_distill += distill_loss.detach().float()

        if compute_ap:
            detections.extend(decode_predictions(predictions, num_classes=num_classes, nms_on_cpu=nms_on_cpu))
            per_image = split_flat_targets(targets, batch_size) if isinstance(targets, torch.Tensor) else targets
            for image_targets in per_image:
                image_targets = image_targets.reshape(-1, 5).float().cpu()
                ground_truths.append((xywh_to_xyxy(image_targets[:, :4]), image_targets[:, 4].long()))

    model.train()
    num_batches = max(len(data_loader), 1)
    detection_loss = float(total_detection) / num_batches
    distill = float(total_distill) / num_batches
    result = {
        "loss": detection_loss + distill_weight * distill,
        "detection_loss": detection_loss,
        "distill_loss": distill,
    }
    if compute_ap:
        result.update(average_precision(detections, ground_truths, num_classes))
    return result


def _student_gflops(arch: YOLOArchConfig, num_classes: int, image_size: int) -> float:
    """Forward GFLOPs per image of the detector (counted on the meta device, takes about a second)."""
    from torch.utils.flop_counter import FlopCounterMode

    student = YOLOv8(num_classes=num_classes, arch=arch).eval().to("meta")
    images = torch.empty(1, 3, image_size, image_size, device="meta")
    with FlopCounterMode(display=False) as counter:
        student(images)
    return counter.get_total_flops() / 1e9


def _foreground_mask(targets, batch_size, height, width, device):
    """(B, 1, height, width) float mask, 1 inside any ground-truth box.

    ``targets``: per image (n, 5) normalized xywh+class tensors, or the flat (N, 6) collate output.
    """
    mask = torch.zeros(batch_size, 1, height, width, device=device)
    flat = _flatten_targets(targets, device)
    if flat is None:
        return mask
    boxes, batch_ids = flat
    xs = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) / width
    ys = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) / height
    half_w, half_h = boxes[:, 2] / 2, boxes[:, 3] / 2
    in_x = (xs[None] >= (boxes[:, 0] - half_w)[:, None]) & (xs[None] <= (boxes[:, 0] + half_w)[:, None])  # (N, W)
    in_y = (ys[None] >= (boxes[:, 1] - half_h)[:, None]) & (ys[None] <= (boxes[:, 1] + half_h)[:, None])  # (N, H)
    inside = (in_y[:, :, None] & in_x[:, None, :]).float()  # (N, H, W)
    mask[:, 0].index_add_(0, batch_ids, inside)
    return mask.clamp_(max=1.0)


def _distill_weight_at(base_weight, schedule, progress, final_fraction):
    """Distillation weight at ``progress`` in [0, 1] of training: "constant", "linear" or "cosine" decay to
    ``final_fraction * base_weight``."""
    if schedule == "constant":
        return base_weight
    progress = min(max(progress, 0.0), 1.0)
    if schedule == "linear":
        factor = 1.0 - progress
    elif schedule == "cosine":
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    else:
        raise ValueError(f"distill_schedule must be 'constant', 'linear' or 'cosine', got {schedule!r}")
    return base_weight * (final_fraction + (1.0 - final_fraction) * factor)


def _auto_distill_fraction(teacher_gflops: float, student_gflops: float, max_overhead: float = 0.5) -> float:
    """Largest batch fraction for which the teacher adds at most ``max_overhead`` to a training step.

    A training step costs about 3x the forward FLOPs of the detector (forward + backward), the teacher only
    runs forward. Cheap teachers (ViT-T/S/M) keep the whole batch; ViT-L sees roughly a fifth of it.
    """
    teacher_cost_per_image = teacher_gflops
    budget_per_image = max_overhead * 3.0 * student_gflops
    return float(min(1.0, max(budget_per_image / max(teacher_cost_per_image, 1e-9), 1.0 / 64)))


def _load_teacher_model(teacher_model_name, teacher_checkpoint_path, teacher_variant, device, **teacher_kwargs):
    if teacher_model_name.lower() == "none":
        return None

    if teacher_kwargs.get("input_norm") is None:
        # Detection data is ImageNet-normalized; in-house DINO was trained on [0, 1].
        teacher_kwargs["input_norm"] = "denormalize" if teacher_model_name.lower() == "dino" else "none"
    logger.info(f"Creating {teacher_model_name} teacher model...")
    logger.info(f"Teacher input normalization: {teacher_kwargs['input_norm']}")
    # Errors (missing / incompatible checkpoint) are raised on purpose: continuing would silently train
    # without a teacher, or worse against a randomly initialized one.
    teacher_model = create_teacher_model(
        teacher_name=teacher_model_name,
        checkpoint_path=teacher_checkpoint_path,
        variant=teacher_variant,
        **teacher_kwargs,
    )
    if teacher_model is None:
        raise RuntimeError(f"Could not create the {teacher_model_name} teacher")

    teacher_model = teacher_model.to(device)
    logger.info(f"✓ {teacher_model.model_name} teacher loaded (feature_dim={teacher_model.feature_dim})")
    return teacher_model


def _teacher_report_metadata(teacher_model_name, teacher_model):
    if teacher_model is None:
        return None

    checkpoint_path = getattr(teacher_model, "checkpoint_path", None)
    return {
        "type": teacher_model_name.lower(),
        "model_name": teacher_model.model_name,
        "source": "local_checkpoint" if checkpoint_path is not None else "downloaded",
        "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
        "random_init": bool(getattr(teacher_model, "random_init", False)),
    }


def _create_detection_loaders(data_root, config, num_workers, seed, augment=False, start_epoch=0):
    """Train / val loaders that return uint8 images (normalized on the GPU) and flat (N, 6) targets."""
    train_dataset = COCOLikeDetectionDataset(
        data_root,
        split="train",
        image_size=config.image_size,
        # geometric augmentation in the workers; color jitter and noise on the GPU (``ImagePreprocessor``)
        yolo_transform=YOLOTrainingAugmentation(config.image_size, photometric=False) if augment else None,
        return_uint8=True,
    )
    val_dataset = COCOLikeDetectionDataset(data_root, split="val", image_size=config.image_size, return_uint8=True)
    common = {
        "batch_size": config.batch_size,
        "pin_memory": torch.cuda.is_available(),
        "collate_fn": collate_coco_detection,
        "num_workers": num_workers,
    }
    train_loader_kwargs = {
        **common,
        "sampler": EpochSampler(len(train_dataset), seed),
        # a constant batch shape: no extra cudnn benchmark run for the last batch, no tiny BatchNorm batch
        "drop_last": True,
        # seeds the workers (augmentation): a resumed run gets new randomness instead of the first epoch's
        "generator": torch.Generator().manual_seed(seed + EPOCH_SEED_STEP * start_epoch),
    }
    val_loader_kwargs = {**common, "shuffle": False}
    if num_workers > 0:
        # batches are uint8 (about 1.2 MB per 640px image), so a deeper prefetch queue is cheap and absorbs
        # slow images / jitter of the shared CPU
        train_loader_kwargs.update({"prefetch_factor": 4, "persistent_workers": True})
        val_loader_kwargs.update({"prefetch_factor": 2, "persistent_workers": True})

    return DataLoader(train_dataset, **train_loader_kwargs), DataLoader(val_dataset, **val_loader_kwargs)


def _restore_training_state(model, optimizer, save_dir, start_epoch, device, ema=None, scaler=None):
    if start_epoch <= 0:
        return

    checkpoint_path = Path(save_dir) / f"epoch_{start_epoch:03d}.pth"
    assert checkpoint_path.exists(), f"Checkpoint for start_epoch={start_epoch} not found: {checkpoint_path}"
    checkpoint = torch.load(str(checkpoint_path), map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    if "optimizer_state_dict" in checkpoint:
        try:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        except ValueError:
            # e.g. checkpoints from before the optimizer used separate weight-decay groups
            logger.warning("Optimizer state does not match the current optimizer - starting it from scratch")
    else:
        logger.warning("Checkpoint has no optimizer_state_dict - resuming with fresh optimizer state")
    if ema is not None:
        if "ema_state_dict" in checkpoint:
            ema.load_state_dict(checkpoint["ema_state_dict"])
            ema.updates = int(checkpoint.get("ema_updates", 0))
        else:
            logger.warning("Checkpoint has no EMA weights - the EMA starts from the current weights")
    if scaler is not None and "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    logger.info(f"Resuming training from epoch {start_epoch} using checkpoint: {checkpoint_path}")


def _setup_amp(enabled: bool, amp_dtype: str):
    """(grad scaler or None, autocast context). bfloat16 needs no loss scaling; float16 does."""
    if not enabled:
        return None, nullcontext()
    if amp_dtype == "bfloat16" and torch.cuda.is_bf16_supported():
        return None, torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.amp.GradScaler("cuda"), torch.autocast(device_type="cuda", dtype=torch.float16)


def _configure_distillation(
    model, teacher_model, config, *, distill_batch_fraction, distill_loss_type: str, distill_fg_floor: float
) -> None:
    """Resolve and validate the distillation settings and store them on the model."""
    teacher_gflops = getattr(teacher_model, "gflops", None)
    if distill_batch_fraction == "auto":
        fraction = 1.0
        if teacher_gflops is not None:
            student_gflops = _student_gflops(config.arch, config.num_classes, config.image_size)
            fraction = _auto_distill_fraction(teacher_gflops, student_gflops)
            logger.info(
                f"Teacher {teacher_gflops:.1f} GFLOPs/image vs detector {student_gflops:.1f} (forward) -> "
                f"the teacher sees {fraction:.0%} of every batch"
            )
    else:
        fraction = float(distill_batch_fraction)
        if not 0.0 < fraction <= 1.0:
            raise ValueError(f"distill_batch_fraction must be in (0, 1] or 'auto', got {distill_batch_fraction!r}")
    model.distill_fraction = fraction
    if distill_loss_type not in ("mse", "cosine", "cosine_mse"):
        raise ValueError(f"distill_loss_type must be 'mse', 'cosine' or 'cosine_mse', got {distill_loss_type!r}")
    model.distill_loss_type = distill_loss_type
    model.distill_fg_floor = float(distill_fg_floor)
    if not 0.0 < model.distill_fg_floor <= 1.0:
        raise ValueError(f"distill_fg_floor must be in (0, 1], got {distill_fg_floor!r}")


@dataclass
class _EpochStats:
    steps: int
    num_samples: int
    loss: float
    detection_loss: float
    distill_loss: float
    seconds: float
    images_per_second: float
    data_wait_fraction: float


def _train_epoch(
    model,
    train_loader,
    optimizer,
    scaler,
    ema,
    preprocess,
    amp_context,
    device,
    *,
    epoch: int,
    total_epochs: int,
    steps_per_epoch: int,
    max_steps: int,
    learning_rate_at,
    teacher_model,
    augment: bool,
    num_classes: int,
    loss_type: str,
    grad_clip: float,
    distill_weight: float,
    distill_schedule: str,
    distill_final_fraction: float,
    distill_fg_floor: float,
) -> _EpochStats:
    model.train()
    running_loss = torch.zeros((), device=device)
    running_detection_loss = torch.zeros((), device=device)
    running_distill_loss = torch.zeros((), device=device)
    num_steps = 0
    num_samples = 0
    # time the main process spends waiting for the next batch: high = input pipeline bound
    epoch_start = time.perf_counter()
    data_wait = 0.0
    step_end = epoch_start

    for i_step, (images, targets, _) in enumerate(train_loader, start=1):
        data_wait += time.perf_counter() - step_end
        batch_size = images.shape[0]
        num_samples += batch_size
        images = preprocess(images, augment=augment)
        targets = targets.to(device, non_blocking=True)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate_at(epoch, i_step - 1)
        optimizer.zero_grad(set_to_none=True)

        progress = (epoch * steps_per_epoch + i_step - 1) / max(total_epochs * steps_per_epoch, 1)
        current_distill_weight = _distill_weight_at(distill_weight, distill_schedule, progress, distill_final_fraction)
        # a (nearly) zero weight, e.g. at the end of the decay, does not need the teacher forward at all
        use_teacher = teacher_model is not None and current_distill_weight > 1e-8
        fg_mask = None
        if use_teacher and distill_fg_floor < 1.0:
            fg_mask = _foreground_mask(targets, batch_size, images.shape[-2] // 16, images.shape[-1] // 16, device)
        with amp_context:
            predictions, distill_loss = model(images, with_teacher=use_teacher, fg_mask=fg_mask)
        # the loss is computed in float32
        predictions = [p.float() for p in predictions]
        detection_loss = compute_yolo_loss(
            predictions, targets, num_classes=num_classes, device=device, loss_type=loss_type
        )
        loss = detection_loss + current_distill_weight * distill_loss.float()

        backward_step(loss, optimizer, scaler, model.parameters(), grad_clip)
        if ema is not None:
            ema.update(model)

        # accumulate on the device, no host sync per step
        running_loss += loss.detach()
        running_detection_loss += detection_loss.detach()
        running_distill_loss += distill_loss.detach().float()
        num_steps += 1

        if max_steps > 0 and i_step >= max_steps:
            logger.info(f"Reached max_steps={max_steps} for epoch {epoch + 1}, stopping early.")
            break
        step_end = time.perf_counter()

    train_loss = float(running_loss) / max(num_steps, 1)  # synchronizes, so the epoch time below is real
    epoch_time = time.perf_counter() - epoch_start
    return _EpochStats(
        steps=num_steps,
        num_samples=num_samples,
        loss=train_loss,
        detection_loss=float(running_detection_loss) / max(num_steps, 1),
        distill_loss=float(running_distill_loss) / max(num_steps, 1),
        seconds=epoch_time,
        images_per_second=num_samples / max(epoch_time, 1e-9),
        data_wait_fraction=data_wait / max(epoch_time, 1e-9),
    )


def _log_epoch(stats: _EpochStats, metrics: dict, epoch_number: int, total_epochs: int, eval_time, num_workers) -> None:
    ap_text = f" | AP50={metrics['ap50']:.4f} AP={metrics['ap']:.4f}" if "ap" in metrics else ""
    logger.info(
        f"Epoch {epoch_number}/{total_epochs} | "
        f"train_loss={stats.loss:.4f} (det={stats.detection_loss:.4f}, dist={stats.distill_loss:.4f}) | "
        f"val_loss={metrics['loss']:.4f} (det={metrics['detection_loss']:.4f}, dist={metrics['distill_loss']:.4f})"
        f"{ap_text}"
    )
    logger.info(
        f"  train {stats.seconds:.0f}s, {stats.images_per_second:.1f} img/s, "
        f"waiting for data {stats.data_wait_fraction:.0%} | validation {eval_time:.0f}s"
    )
    if stats.data_wait_fraction > 0.3:
        logger.info(
            f"  The input pipeline limits training ({num_workers} workers): try more --num-workers if CPUs "
            "are idle, or fewer / no --augment"
        )


def _save_checkpoint(checkpoint: dict, metrics: dict, ema, scaler, path: Path) -> None:
    """Add the optional entries and write the checkpoint atomically."""
    if "ap" in metrics:
        checkpoint.update({"val_ap50": metrics["ap50"], "val_ap": metrics["ap"]})
    if ema is not None:
        checkpoint.update({"ema_state_dict": ema.state_dict(), "ema_updates": ema.updates})
    if scaler is not None:
        checkpoint["scaler_state_dict"] = scaler.state_dict()
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, tmp_path)
    tmp_path.replace(path)
    logger.info(f"Saved checkpoint: {path}")


def _epoch_record(epoch_number: int, stats: _EpochStats, metrics: dict, eval_time: float) -> dict:
    """One entry of the JSON training report."""
    validation_metrics = {key: metrics[key] for key in ("loss", "detection_loss", "distill_loss")}
    if "ap" in metrics:
        validation_metrics.update({"ap50": metrics["ap50"], "map": metrics["ap"]})
    return {
        "epoch": epoch_number,
        "steps": stats.steps,
        "samples": stats.num_samples,
        "timing": {
            "train_seconds": stats.seconds,
            "images_per_second": stats.images_per_second,
            "data_wait_fraction": stats.data_wait_fraction,
            "validation_seconds": eval_time,
        },
        "train": {
            "loss": stats.loss,
            "detection_loss": stats.detection_loss,
            "distill_loss": stats.distill_loss,
        },
        "validation": validation_metrics,
    }


def _parse_variant(variant: str, loss_type: str) -> YOLOVariant:
    variant_map = {"s": YOLOVariant.S, "m": YOLOVariant.M, "l": YOLOVariant.L, "xl": YOLOVariant.XL}
    if variant.lower() not in variant_map:
        raise ValueError(f"Invalid variant '{variant}'. Choices: {list(variant_map.keys())}")
    if loss_type not in ("v2", "legacy"):
        raise ValueError(f"loss_type must be 'v2' or 'legacy', got {loss_type!r}")
    return variant_map[variant.lower()]


def _log_teacher(teacher_model) -> None:
    if teacher_model is None:
        logger.info("No teacher model - training baseline YOLO")
    else:
        logger.info(f"✓ Using {teacher_model.model_name} teacher - training WITH knowledge distillation")
        logger.info("  Whether this helps must be measured (baseline run, optionally --teacher-random-init control)")


def _previous_epochs(report_path: Path, start_epoch: int) -> list:
    """Records of the epochs up to ``start_epoch`` from an existing report."""
    if not report_path.is_file():
        return []
    history = json.loads(report_path.read_text(encoding="utf-8")).get("epochs", [])
    return [record for record in history if record["epoch"] <= start_epoch]


def train(
    data_root: str = "./data/kaggle/coco/coco2017/",
    variant: str = "s",
    teacher_model_name: str = "none",
    teacher_checkpoint_path: str | None = None,
    teacher_variant: str = "auto",
    epochs: int = 100,
    start_epoch: int = 0,
    batch_size: int = 32,
    learning_rate: float = 1e-2,
    save_dir: str = "runs/yolo",
    distill_weight: float = 0.1,
    max_steps: int = -1,
    num_workers: int | None = None,
    seed: int = 42,
    teacher_input_size: int | None = None,
    teacher_input_norm: str | None = None,
    loss_type: str = "v2",
    use_amp: bool = True,
    amp_dtype: str = "bfloat16",
    ema_decay: float = 0.9999,
    grad_clip: float = 10.0,
    eval_ap: bool = True,
    eval_ap_interval: int = 1,
    distill_batch_fraction: float | str = "auto",
    distill_loss_type: str = "cosine_mse",
    distill_schedule: str = "cosine",
    distill_final_fraction: float = 0.0,
    distill_fg_floor: float = 1.0,
    teacher_random_init: bool = False,
    eval_with_teacher: bool = True,
    nms_on_cpu: bool = False,
    augment: bool = False,
    report_path: str | None = None,
):
    """Train YOLO with flexible architecture and optional knowledge distillation.

    This implements a simplified but functional training loop that:
    - loads COCO train/val splits
    - optimizes detection loss plus optional distillation loss
    - runs validation (loss, AP50 and AP) and saves checkpoints

    Args:
        data_root: Root directory for COCO dataset
        variant: YOLO variant to train ('s', 'm', 'l', 'xl')
        teacher_model_name: 'none', 'mae', 'dino' (in-house), 'dino-v1'/'dino-v2' (official), or 'ijepa'
        teacher_checkpoint_path: Path to teacher checkpoint (if None, uses default)
        teacher_variant: 'auto' (taken from the checkpoint) or e.g. 'small', 'base'; checked only
        epochs: Number of training epochs
        start_epoch: Starting epoch for training (useful for resuming)
        batch_size: Batch size (32-64 for 30GB GPU, 4-8 for 4GB testing)
        learning_rate: Peak learning rate for the SGD optimizer
        save_dir: Directory to save model checkpoints
        distill_weight: Weight for the distillation loss term (the value at the start of training)
        distill_loss_type: "mse", "cosine" or "cosine_mse" (sum) between adapter(P4) and the layer-normed teacher tokens
        distill_schedule: "constant", "linear" or "cosine": how the distillation weight decays over the whole run
            (the detection loss should dominate at the end, the teacher is a prior and not the target)
        distill_final_fraction: Weight at the end of training as a fraction of ``distill_weight``
        distill_fg_floor: 1.0 = every cell counts equally; < 1 weights cells inside ground-truth boxes
            with 1 and background cells with this value (the mean weight is normalized to 1)
        eval_with_teacher: Run the teacher during validation to log the distillation loss (costs one teacher pass over
            the validation set per epoch). False: validation loss = detection loss, no teacher forward.
        teacher_random_init: Control experiment, the teacher has the checkpoint's architecture but random weights
        max_steps: Maximum number of training steps (default: -1, meaning no limit)
        num_workers: Number of DataLoader workers (None: one per CPU usable by this container, minus one, max 16)
        seed: Random seed for model init and data shuffling
        teacher_input_size: Resolution the teacher sees (default: the resolution it was trained at)
        teacher_input_norm: 'imagenet' normalizes [0, 1], 'none' leaves inputs unchanged,
            'denormalize' undoes ImageNet normalization. None selects 'denormalize' for in-house DINO
            and 'none' for MAE, I-JEPA and official DINO, as the detection dataset is already normalized.
        loss_type: "v2" (anchor free, CIoU, default) or "legacy" (the loss up to version 1; the head output is
            then interpreted with absolute coordinates, no AP is computed)
        use_amp: Mixed precision on CUDA (bfloat16 if supported, else float16 with loss scaling)
        amp_dtype: "bfloat16" or "float16"
        ema_decay: Decay of the weight EMA used for validation and saved with every checkpoint (0 = no EMA)
        grad_clip: Max gradient norm (0 = no clipping)
        eval_ap: Compute AP50 / AP on the validation set (costs CPU time while the GPU waits)
        eval_ap_interval: Compute AP only every N epochs (and always after the last one); the validation loss
            is still computed every epoch
        nms_on_cpu: Run validation NMS on CPU instead of the prediction device
        augment: Apply random crop, affine, horizontal flip, color jitter and noise to training images and boxes
        report_path: JSON training report path (default: ``<save_dir>/training_report.json``)
        distill_batch_fraction: Fraction of every training batch that goes through the teacher (0 < f <= 1).
            "auto" (default) picks the largest fraction for which the teacher adds at most 50% to the step
            time, judged by FLOPs: 1.0 for ViT-T/S/M teachers, less for B / L / XL. The distillation loss is a
            mean over images, so a random subset is an unbiased estimate with a (slightly) higher variance.

    The learning rate follows a cosine schedule over ``start_epoch + epochs`` epochs with a linear
    warmup of ``warmup_epochs`` (the config default is 5) at the start of the training.
    """

    yolo_variant = _parse_variant(variant, loss_type)

    torch.manual_seed(seed)

    config = YOLOConfig(
        arch=YOLOArchConfig(variant=yolo_variant),
        batch_size=batch_size,
        epochs=epochs,
        learning_rate=learning_rate,
    )
    device = get_device()
    on_cuda = device.type == "cuda"
    if on_cuda:
        torch.backends.cudnn.benchmark = True  # fixed input size

    Path(save_dir).mkdir(parents=True, exist_ok=True)

    # CPU budget: workers decode / augment, the main process mostly launches CUDA work. Without a limit PyTorch
    # sizes its intra-op pool by the host's core count, which oversubscribes a container's CPU quota.
    cpu_count = effective_cpu_count()
    num_workers = resolve_num_workers(num_workers)
    torch.set_num_threads(max(1, min(8, cpu_count - num_workers)))
    logger.info(
        f"CPUs usable: {cpu_count} (os.cpu_count()={os.cpu_count()}), DataLoader workers: {num_workers}, "
        f"main-process threads: {torch.get_num_threads()}"
    )

    teacher_model = _load_teacher_model(
        teacher_model_name,
        teacher_checkpoint_path,
        teacher_variant,
        device,
        input_size=teacher_input_size,
        input_norm=teacher_input_norm,
        random_init=teacher_random_init,
    )
    train_loader, val_loader = _create_detection_loaders(
        data_root, config, num_workers, seed, augment=augment, start_epoch=start_epoch
    )
    report_output_path = Path(report_path) if report_path is not None else Path(save_dir) / "training_report.json"

    model = YOLOv8(
        num_classes=config.num_classes,
        arch=config.arch,
        teacher_model=teacher_model,
    ).to(device)
    if on_cuda:
        model = model.to(memory_format=torch.channels_last)

    scaler, amp_context = _setup_amp(on_cuda and use_amp, amp_dtype)

    preprocess = ImagePreprocessor(device, channels_last=on_cuda)

    optimizer = build_yolo_optimizer(model, config)
    ema = ModelEMA(model, decay=ema_decay) if ema_decay > 0 else None

    logger.info(f"Training YOLOv8-{variant} with distillation: {teacher_model_name}")
    logger.info(f"Device: {device}, loss: {loss_type}, amp: {use_amp and on_cuda}, ema: {ema_decay}")
    logger.info(f"Config: batch_size={config.batch_size}, epochs={config.epochs}, lr={config.learning_rate}")
    logger.info(f"Training augmentation: {'enabled' if augment else 'disabled'}")

    _log_teacher(teacher_model)

    if teacher_model is not None:
        _configure_distillation(
            model,
            teacher_model,
            config,
            distill_batch_fraction=distill_batch_fraction,
            distill_loss_type=distill_loss_type,
            distill_fg_floor=distill_fg_floor,
        )
        _distill_weight_at(distill_weight, distill_schedule, 0.0, distill_final_fraction)  # validates the schedule

    _restore_training_state(model, optimizer, save_dir, start_epoch, device, ema=ema, scaler=scaler)

    # Closed-form cosine schedule (what CosineAnnealingLR computes), evaluated per step and independent of
    # any scheduler state, so a resumed run continues exactly where it stopped. It spans start_epoch + epochs
    # epochs; the learning rate therefore never rises again after the horizon.
    total_epochs = start_epoch + config.epochs
    steps_per_epoch = max(1, min(len(train_loader), max_steps) if max_steps > 0 else len(train_loader))
    warmup_steps = int(config.warmup_epochs * steps_per_epoch)
    report = {
        "metadata": {
            "teacher_name": teacher_model_name,
            "teacher": _teacher_report_metadata(teacher_model_name, teacher_model),
            "teacher_checkpoint_path": teacher_checkpoint_path,
            "teacher_variant": teacher_variant,
            "teacher_input_size": teacher_input_size,
            "teacher_input_norm": teacher_input_norm,
            "teacher_random_init": teacher_random_init,
            "augmentation": augment,
            "variant": variant,
            "data_root": data_root,
            "batch_size": config.batch_size,
            "learning_rate": config.learning_rate,
            "seed": seed,
            "loss_type": loss_type,
            "distill_weight": distill_weight,
            "distill_loss_type": distill_loss_type,
            "distill_schedule": distill_schedule,
            "distill_final_fraction": distill_final_fraction,
            "distill_batch_fraction": distill_batch_fraction,
            "resolved_distill_batch_fraction": getattr(model, "distill_fraction", None),
            "distill_fg_floor": distill_fg_floor,
            "use_amp": use_amp,
            "amp_dtype": amp_dtype,
            "ema_decay": ema_decay,
            "grad_clip": grad_clip,
            "eval_ap": eval_ap,
            "eval_ap_interval": eval_ap_interval,
            "validation_with_teacher": eval_with_teacher,
            "nms_on_cpu": nms_on_cpu,
            "ap_enabled": eval_ap and loss_type == "v2",
            "training_dataset_samples": len(train_loader.dataset),
            "validation_dataset_samples": len(val_loader.dataset),
            "steps_per_epoch": steps_per_epoch,
            "samples_per_epoch": min(len(train_loader.dataset), steps_per_epoch * config.batch_size),
            "start_epoch": start_epoch,
            "requested_epochs": config.epochs,
            "max_steps_per_epoch": max_steps if max_steps > 0 else None,
            "num_workers": num_workers,
            "cpu_count": cpu_count,
            "total_samples_processed": 0,
        },
        "epochs": [],
    }
    if start_epoch > 0:
        report["epochs"] = _previous_epochs(report_output_path, start_epoch)  # keep the history of the resumed run
        torch.manual_seed(seed + EPOCH_SEED_STEP * start_epoch)  # GPU augmentation / teacher subset
    set_epoch = getattr(getattr(train_loader, "sampler", None), "set_epoch", None)

    def learning_rate_at(epoch: int, step_in_epoch: int) -> float:
        lr = 0.5 * config.learning_rate * (1.0 + math.cos(math.pi * epoch / max(total_epochs, 1)))
        global_step = epoch * steps_per_epoch + step_in_epoch
        if global_step < warmup_steps:
            lr *= (global_step + 1) / warmup_steps
        return lr

    for epoch_rel in range(config.epochs):
        epoch = start_epoch + epoch_rel
        if set_epoch is not None:
            set_epoch(epoch)
        stats = _train_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            ema,
            preprocess,
            amp_context,
            device,
            epoch=epoch,
            total_epochs=total_epochs,
            steps_per_epoch=steps_per_epoch,
            max_steps=max_steps,
            learning_rate_at=learning_rate_at,
            teacher_model=teacher_model,
            augment=augment,
            num_classes=config.num_classes,
            loss_type=loss_type,
            grad_clip=grad_clip,
            distill_weight=distill_weight,
            distill_schedule=distill_schedule,
            distill_final_fraction=distill_final_fraction,
            distill_fg_floor=distill_fg_floor,
        )
        report["metadata"]["total_samples_processed"] += stats.num_samples

        # validate the averaged weights if there are any
        # the validation loss uses the weight the schedule has reached at the end of this epoch, so that val_loss
        # stays comparable to the training loss (and equals the detection loss once the weight has decayed to 0)
        val_distill_weight = _distill_weight_at(
            distill_weight, distill_schedule, (epoch + 1) / max(total_epochs, 1), distill_final_fraction
        )
        run_ap = eval_ap and ((epoch + 1) % max(1, eval_ap_interval) == 0 or epoch + 1 == total_epochs)
        eval_start = time.perf_counter()
        with ema.applied_to(model) if ema is not None else nullcontext():
            metrics = _evaluate(
                model,
                val_loader,
                device,
                val_distill_weight,
                config.num_classes,
                loss_type=loss_type,
                amp_context=amp_context,
                compute_ap=run_ap,
                with_teacher=eval_with_teacher,
                nms_on_cpu=nms_on_cpu,
                preprocess=preprocess,
            )
        eval_time = time.perf_counter() - eval_start
        _log_epoch(stats, metrics, epoch + 1, total_epochs, eval_time, num_workers)

        epoch_number = epoch + 1
        if _should_save_checkpoint(epoch_number, total_epochs):
            checkpoint = {
                "epoch": epoch_number,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": stats.loss,
                "val_loss": metrics["loss"],
                "loss_type": loss_type,
                "num_classes": config.num_classes,
                "augment": augment,
            }
            _save_checkpoint(checkpoint, metrics, ema, scaler, Path(save_dir) / f"epoch_{epoch_number:03d}.pth")

        report["epochs"].append(_epoch_record(epoch_number, stats, metrics, eval_time))
        write_training_report(report_output_path, report)
        logger.info(f"Updated training report: {report_output_path}")


def main():
    cfg = parse_args()
    setup_run("yolo", cfg.output_dir, cfg)
    train(
        data_root=cfg.data_root,
        variant=cfg.variant,
        teacher_model_name=cfg.teacher,
        teacher_checkpoint_path=cfg.teacher_checkpoint,
        teacher_variant=cfg.teacher_variant,
        epochs=cfg.epochs,
        start_epoch=cfg.start_epoch,
        batch_size=cfg.batch_size,
        learning_rate=cfg.learning_rate,
        save_dir=cfg.output_dir,
        distill_weight=cfg.distill_weight,
        max_steps=cfg.max_steps,
        num_workers=cfg.num_workers,
        teacher_input_size=cfg.teacher_input_size,
        teacher_input_norm=cfg.teacher_input_norm,
        loss_type=cfg.loss,
        use_amp=cfg.amp,
        amp_dtype=cfg.amp_dtype,
        ema_decay=cfg.ema_decay,
        grad_clip=cfg.grad_clip,
        eval_ap=cfg.eval_ap,
        eval_ap_interval=cfg.eval_ap_interval,
        nms_on_cpu=cfg.nms_on_cpu,
        augment=cfg.augment,
        distill_batch_fraction=cfg.distill_batch_fraction,
        distill_loss_type=cfg.distill_loss,
        distill_schedule=cfg.distill_schedule,
        distill_final_fraction=cfg.distill_final_fraction,
        distill_fg_floor=cfg.distill_fg_floor,
        teacher_random_init=cfg.teacher_random_init,
        eval_with_teacher=cfg.eval_teacher,
        report_path=cfg.report_path,
    )


def parse_args() -> YoloTrainConfig:
    parser = argparse.ArgumentParser(description="YOLO with optional knowledge distillation (COCO)")
    help_text = {
        "teacher": "dino = in-house checkpoint; dino-v1 / dino-v2 = official pretrained Hub backbone",
        "teacher_checkpoint": "In-house checkpoint (auto-detected if omitted), or official raw backbone weights (download)",
        "teacher_variant": "In-house: auto infers the architecture. Official: small (default), base; v2 also large, giant",
        "teacher_input_size": "Resolution the teacher sees (default: the resolution it was trained at)",
        "teacher_input_norm": "imagenet = normalize; none = unchanged; denormalize = undo the ImageNet norm. "
        "Default: denormalize for in-house DINO; none for MAE, I-JEPA and official DINO",
        "start_epoch": "Epoch to resume from (the last finished epoch in --output-dir)",
        "learning_rate": "Peak learning rate (SGD)",
        "amp": "Mixed precision on CUDA (--no-amp disables)",
        "eval_ap": "Compute AP after the epochs (--no-eval-ap skips it)",
        "eval_teacher": "Compute the teacher during validation (--no-eval-teacher skips it: faster, no validation "
        "distillation loss)",
        "distill_batch_fraction": "Fraction of each batch the teacher sees: 'auto' or a number in (0, 1]",
        "num_workers": "DataLoader workers (default: one per usable CPU minus one, max 16)",
    }
    cfg = parse_config_args(
        parser, YoloTrainConfig, "experiments/supervised_baselines/yolo/default_yolo.yaml", help_text=help_text
    )
    cfg.__post_init__()  # flags are set after construction: validate again
    return cfg


if __name__ == "__main__":
    main()
