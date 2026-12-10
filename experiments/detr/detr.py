import argparse
from pathlib import Path

import torch
from components.dataset.coco_like_detection_dataset import COCOLikeDetectionDataset, Mode
from components.utils.device import get_device, resolve_num_workers
from components.utils.logger import configure_logger, logger
from components.vit.detr import (
    DeTr,
    DetrArchConfig,
    DetrDecoder,
    DetrEncoder,
    DetrHead,
    DetrTrainConfig,
    DetrVariant,
    HungarianMatcher,
    SetCriterion,
    box_area,
    box_cxcywh_to_xyxy,
    generalized_box_iou,
    generalized_box_iou_loss,
)
from components.vit.teacher_models import create_teacher_model
from torch.utils.data import DataLoader

__all__ = [
    "DeTr",
    "DetrArchConfig",
    "DetrDecoder",
    "DetrEncoder",
    "DetrHead",
    "DetrTrainConfig",
    "DetrVariant",
    "HungarianMatcher",
    "SetCriterion",
    "box_area",
    "box_cxcywh_to_xyxy",
    "generalized_box_iou",
    "generalized_box_iou_loss",
]


def _collate_coco_detection(batch):
    images, targets, image_ids = zip(*batch)
    return torch.stack(images, dim=0), list(targets), list(image_ids)


def _abs_xywh_to_norm_cxcywh(boxes: torch.Tensor, image_size: int) -> torch.Tensor:
    """Convert absolute pixel (x, y, w, h) boxes (top-left) to normalized (cx, cy, w, h) in [0, 1].

    COCOLikeDetectionDataset's DETR mode returns absolute pixel-space boxes scaled to
    image_size (when image_size is set); DetrHead predicts normalized center-based boxes,
    so targets need this conversion before matching/loss. reshape(-1, 4) also normalizes
    the shape of an empty (0,) boxes tensor (no annotations) to (0, 4).
    """
    boxes = boxes.reshape(-1, 4)
    x, y, w, h = boxes.unbind(-1)
    cx = (x + w / 2) / image_size
    cy = (y + h / 2) / image_size
    w_n = w / image_size
    h_n = h / image_size
    return torch.stack([cx, cy, w_n, h_n], dim=-1)


@torch.no_grad()
def _evaluate_validation_proxy(
    model,
    val_loader,
    criterion,
    device,
    distill_weight,
    image_size,
    amp_enabled,
    amp_dtype,
    eval_with_teacher=True,
):
    model.eval()
    totals = torch.zeros(4, device=device)
    running_total_preds = 0

    for images, targets, _ in val_loader:
        images = images.to(device, non_blocking=True)
        targets = [
            {
                "boxes": _abs_xywh_to_norm_cxcywh(t["boxes"].to(device), image_size),
                "labels": t["labels"].to(device),
            }
            for t in targets
        ]

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            predictions, distill_loss = model(images, with_teacher=eval_with_teacher)
        predictions = {k: v.float() for k, v in predictions.items()}
        distill_loss = distill_loss.float()
        detection_loss = criterion(predictions, targets)["loss"]
        loss = detection_loss + distill_weight * distill_loss

        totals[:3] += torch.stack((loss.detach(), detection_loss.detach(), distill_loss.detach()))

        pred_labels = predictions["pred_logits"].argmax(-1)
        num_classes = predictions["pred_logits"].shape[-1] - 1
        totals[3] += (pred_labels != num_classes).sum()
        running_total_preds += pred_labels.numel()

    if len(val_loader) == 0:
        raise RuntimeError("Validation loader produced no batches")
    running_loss, running_detection_loss, running_distill_loss, running_matched = totals.tolist()
    n_batches = len(val_loader)
    val_loss = running_loss / n_batches
    val_detection_loss = running_detection_loss / n_batches
    val_distill_loss = running_distill_loss / n_batches
    val_match_rate = running_matched / max(running_total_preds, 1)

    model.train()
    return val_loss, val_match_rate, val_detection_loss, val_distill_loss


def _load_teacher_model(teacher_model_name, teacher_checkpoint_path, teacher_variant, device, **teacher_kwargs):
    if teacher_model_name.lower() == "none":
        return None

    logger.info(f"Creating {teacher_model_name} teacher model...")
    if teacher_kwargs.get("input_norm") is None:
        teacher_kwargs["input_norm"] = "denormalize" if teacher_model_name.lower() == "dino" else "none"
    teacher_model = create_teacher_model(
        teacher_name=teacher_model_name,
        checkpoint_path=teacher_checkpoint_path,
        variant=teacher_variant,
        **teacher_kwargs,
    )
    if teacher_model is None:
        raise RuntimeError(f"Could not create the {teacher_model_name} teacher")

    teacher_model = teacher_model.to(device)
    logger.info(f"✓ {teacher_model.model_name} teacher loaded")
    return teacher_model


def _create_detection_loaders(data_root, batch_size, num_workers, seed, image_size):
    resolved_num_workers = resolve_num_workers(num_workers)
    train_dataset = COCOLikeDetectionDataset(data_root, split="train", image_size=image_size, mode=Mode.DETR)
    val_dataset = COCOLikeDetectionDataset(data_root, split="val", image_size=image_size, mode=Mode.DETR)
    train_loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": True,
        "pin_memory": torch.cuda.is_available(),
        "collate_fn": _collate_coco_detection,
        "generator": torch.Generator().manual_seed(seed),
    }
    val_loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": False,
        "pin_memory": torch.cuda.is_available(),
        "collate_fn": _collate_coco_detection,
    }

    if resolved_num_workers > 0:
        worker_options = {
            "num_workers": resolved_num_workers,
            "prefetch_factor": 2,
            "persistent_workers": True,
        }
        train_loader_kwargs.update(worker_options)
        val_loader_kwargs.update(worker_options)
    else:
        train_loader_kwargs["num_workers"] = 0
        val_loader_kwargs["num_workers"] = 0

    return DataLoader(train_dataset, **train_loader_kwargs), DataLoader(val_dataset, **val_loader_kwargs)


def _restore_training_state(model, optimizer, scaler, save_dir, start_epoch, device, scheduler=None):
    if start_epoch <= 0:
        return

    checkpoint_path = Path(save_dir) / f"epoch_{start_epoch:03d}.pth"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint for start_epoch={start_epoch} not found: {checkpoint_path}")
    checkpoint = torch.load(str(checkpoint_path), map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    else:
        logger.warning("Checkpoint has no optimizer_state_dict - resuming with fresh optimizer state")
    if "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    if scheduler is not None:
        if "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            if start_epoch >= scheduler.T_max:
                raise ValueError(
                    f"Saved cosine schedule ended at epoch {scheduler.T_max}; "
                    "resuming beyond its horizon requires a new training schedule"
                )
        else:
            logger.warning("Checkpoint has no scheduler state; continuing cosine decay from the restored learning rate")
            scheduler.last_epoch = start_epoch
            scheduler._last_lr = [group["lr"] for group in optimizer.param_groups]
    logger.info(f"Resuming training from epoch {start_epoch} using checkpoint: {checkpoint_path}")


def train(  # noqa: C901
    data_root: str = "./data/kaggle/coco/coco2017/",
    variant: str = "s",
    teacher_model_name: str = "none",
    teacher_checkpoint_path: str | None = None,
    teacher_variant: str = "auto",
    epochs: int = 100,
    start_epoch: int = 0,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    save_dir: str = "detr_checkpoints",
    distill_weight: float = 0.1,
    num_workers: int | None = None,
    seed: int = 42,
    use_amp: bool = True,
    image_size: int = 640,
    gradient_checkpointing: bool = False,
    teacher_input_size: int | None = None,
    teacher_input_norm: str | None = None,
    teacher_random_init: bool = False,
    eval_with_teacher: bool = True,
):
    """Train flexible DETR with optional knowledge distillation.

    This implements a functional training loop that:
    - loads COCO train/val splits
    - optimizes detection loss plus optional distillation loss
    - runs validation and saves checkpoints

    Args:
        data_root: Root directory for COCO dataset
        variant: DETR variant to train ('s', 'm', 'l', 'xl')
        teacher_model_name: 'none', 'mae', 'dino' (in-house), 'dino-v1'/'dino-v2' (official), or 'ijepa'
        teacher_checkpoint_path: Path to teacher checkpoint (if None, uses default)
        teacher_variant: In-house 'auto' infers architecture; official 'auto' selects small.
        epochs: Number of training epochs
        start_epoch: Starting epoch for training (useful for resuming)
        batch_size: Batch size (32-64 for 30GB GPU, 4-8 for 4GB testing)
        learning_rate: Initial learning rate for SGD optimizer
        save_dir: Directory to save model checkpoints
        distill_weight: Weight for the distillation loss term
        num_workers: Number of DataLoader workers
        seed: Random seed for model init and data shuffling
        use_amp: Enable automatic mixed precision. Only takes effect on CUDA; on
            CPU/MPS training runs in full precision regardless.
        image_size: Square input resolution, divisible by the backbone patch size (16).
        gradient_checkpointing: Recompute transformer activations in backward to reduce memory.
        teacher_input_size: Override teacher resolution (default: its training resolution).
        teacher_input_norm: 'none' passes dataset-normalized inputs unchanged, 'denormalize'
            restores [0, 1], 'imagenet' normalizes [0, 1]. Default restores [0, 1] for in-house DINO,
            and passes ImageNet-normalized inputs unchanged for other teachers.
        teacher_random_init: Explicit random-teacher control experiment.
        eval_with_teacher: Compute distillation loss during validation (False skips the teacher).
    """

    torch.manual_seed(seed)
    if epochs < 1 or start_epoch < 0 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive; start_epoch must be non-negative")
    if not 0 <= distill_weight < float("inf"):
        raise ValueError("distill_weight must be finite and non-negative")
    if teacher_input_size is not None and teacher_input_size < 1:
        raise ValueError("teacher_input_size must be positive")

    # Map variant string to DetrVariant enum
    variant_map = {
        "s": DetrVariant.S,
        "m": DetrVariant.M,
        "l": DetrVariant.L,
        "xl": DetrVariant.XL,
    }
    if variant.lower() not in variant_map:
        raise ValueError(f"Invalid variant '{variant}'. Choices: {list(variant_map.keys())}")
    detr_variant = variant_map[variant.lower()]

    if image_size < 16 or image_size % 16:
        raise ValueError("image_size must be a positive multiple of 16")
    num_classes = 80
    weight_decay = 1e-4
    device = get_device()

    amp_enabled = use_amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported() else torch.float16
    # bf16 has fp32's exponent range so it doesn't need loss scaling; fp16 does.
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and amp_dtype == torch.float16)
    if use_amp and not amp_enabled:
        logger.info(f"AMP requested but device is {device.type}; training in full precision")
    elif amp_enabled:
        logger.info(f"AMP enabled ({amp_dtype})")

    Path(save_dir).mkdir(parents=True, exist_ok=True)

    teacher_model = _load_teacher_model(
        teacher_model_name,
        teacher_checkpoint_path,
        teacher_variant,
        device,
        input_size=teacher_input_size,
        input_norm=teacher_input_norm,
        random_init=teacher_random_init,
        use_amp=use_amp,
    )
    train_loader, val_loader = _create_detection_loaders(data_root, batch_size, num_workers, seed, image_size)

    # Create model with flexible architecture
    arch = DetrArchConfig(variant=detr_variant)
    model = DeTr(
        num_classes=num_classes,
        arch=arch,
        teacher_model=teacher_model,
        gradient_checkpointing=gradient_checkpointing,
    ).to(device)

    matcher = HungarianMatcher()
    criterion = SetCriterion(num_classes=num_classes, matcher=matcher).to(device)

    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.937, weight_decay=weight_decay)

    if teacher_model is None:
        logger.info(f"Training DETR-{variant} (no teacher) - baseline")
    else:
        logger.info(f"Training DETR-{variant} with {teacher_model.model_name} teacher")
        logger.info("  Distillation enabled; compare against the no-teacher baseline to measure its benefit")

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=start_epoch + epochs)
    _restore_training_state(model, optimizer, scaler, save_dir, start_epoch, device, scheduler)
    if start_epoch + epochs > scheduler.T_max:
        raise ValueError(
            f"Requested end epoch {start_epoch + epochs} exceeds the saved cosine horizon {scheduler.T_max}; "
            "use the remaining epoch count rather than restarting the schedule"
        )

    for epoch_rel in range(epochs):
        epoch = start_epoch + epoch_rel

        model.train()
        totals = torch.zeros(3, device=device)

        for images, targets, _ in train_loader:
            images = images.to(device, non_blocking=True)
            targets = [
                {
                    "boxes": _abs_xywh_to_norm_cxcywh(t["boxes"].to(device), image_size),
                    "labels": t["labels"].to(device),
                }
                for t in targets
            ]

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                predictions, distill_loss = model(images)

            # Matching (Hungarian assignment) and GIoU are precision-sensitive, so run
            # the loss computation in fp32 even though the model forward ran under AMP.
            predictions_fp32 = {k: v.float() for k, v in predictions.items()}
            detection_loss = criterion(predictions_fp32, targets)["loss"]
            loss = detection_loss + distill_weight * distill_loss.float()

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            totals += torch.stack((loss.detach(), detection_loss.detach(), distill_loss.detach()))

        if len(train_loader) == 0:
            raise RuntimeError("Training loader produced no batches")
        scheduler.step()
        train_loss, train_detection_loss, train_distill_loss = (totals / len(train_loader)).tolist()
        val_loss, val_match_rate, val_detection_loss, val_distill_loss = _evaluate_validation_proxy(
            model,
            val_loader,
            criterion,
            device,
            distill_weight,
            image_size,
            amp_enabled,
            amp_dtype,
            eval_with_teacher=eval_with_teacher,
        )

        logger.info(
            f"Epoch {epoch + 1}/{epochs} | "
            f"train_loss={train_loss:.4f} (det={train_detection_loss:.4f}, dist={train_distill_loss:.4f}) | "
            f"val_loss={val_loss:.4f} (det={val_detection_loss:.4f}, dist={val_distill_loss:.4f}) | "
            f"val_match_rate_proxy={val_match_rate:.4f}"
        )

        checkpoint_path = Path(save_dir) / f"epoch_{epoch + 1:03d}.pth"
        temporary_path = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "teacher_name": teacher_model_name,
                "teacher_variant": teacher_variant,
                "teacher_checkpoint": teacher_checkpoint_path,
                "teacher_input_size": teacher_model.input_size if teacher_model is not None else None,
                "teacher_input_norm": teacher_input_norm
                or ("denormalize" if teacher_model_name.lower() == "dino" else "none"),
                "teacher_random_init": teacher_random_init,
                "distill_weight": distill_weight,
            },
            temporary_path,
        )
        temporary_path.replace(checkpoint_path)


def main():
    parser = argparse.ArgumentParser(description="Flexible DETR with Optional Knowledge Distillation")
    parser.add_argument(
        "--data-root", type=str, default="./data/kaggle/coco/coco2017", help="Root directory for COCO dataset"
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="s",
        choices=["s", "m", "l", "xl"],
        help="DETR variant to train: s (small), m (medium), l (large), xl (extra large)",
    )
    parser.add_argument(
        "--teacher",
        type=str,
        default="none",
        choices=["none", "mae", "dino", "dino-v1", "dino-v2", "ijepa"],
        help="Teacher: dino = in-house checkpoint; dino-v1/dino-v2 = official pretrained backbone",
    )
    parser.add_argument(
        "--teacher-checkpoint",
        type=str,
        default=None,
        help="In-house checkpoint (auto-detected if omitted), or official raw weights (download if omitted)",
    )
    parser.add_argument(
        "--teacher-variant",
        type=str,
        default="auto",
        help="In-house: auto infers architecture. Official: small (default), base; v2 also large, giant",
    )
    parser.add_argument("--teacher-input-size", type=int, help="Override teacher training resolution")
    parser.add_argument(
        "--teacher-input-norm",
        choices=("none", "imagenet", "denormalize"),
        help="Default: undo dataset normalization for in-house DINO; leave it unchanged for other teachers",
    )
    parser.add_argument("--teacher-random-init", action="store_true", help="Use random teacher weights as a control")
    parser.add_argument("--no-eval-teacher", action="store_true", help="Skip teacher computation during validation")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--start-epoch", type=int, default=0, help="Starting epoch for training (useful for resuming)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (adjust for GPU memory)")
    parser.add_argument("--image-size", type=int, default=640, help="Square input resolution, divisible by 16")
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Reduce activation memory by recomputing backbone/transformer layers during backward",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument(
        "--save-dir", type=str, default="detr_checkpoints", help="Directory to save checkpoints and logs"
    )
    parser.add_argument("--distill-weight", type=float, default=0.1, help="Weight for knowledge distillation loss")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Number of DataLoader workers. Defaults to automatic CPU-count based selection.",
    )

    args = parser.parse_args()

    train(
        data_root=args.data_root,
        variant=args.variant,
        teacher_model_name=args.teacher,
        teacher_checkpoint_path=args.teacher_checkpoint,
        teacher_variant=args.teacher_variant,
        epochs=args.epochs,
        start_epoch=args.start_epoch,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        save_dir=args.save_dir,
        distill_weight=args.distill_weight,
        num_workers=args.num_workers,
        image_size=args.image_size,
        gradient_checkpointing=args.gradient_checkpointing,
        teacher_input_size=args.teacher_input_size,
        teacher_input_norm=args.teacher_input_norm,
        teacher_random_init=args.teacher_random_init,
        eval_with_teacher=not args.no_eval_teacher,
    )


if __name__ == "__main__":
    configure_logger("detr")
    main()
