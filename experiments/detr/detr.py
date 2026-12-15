"""Train DETR; use --recipe improved --eval-map-every 1 to evaluate the alternative recipe.

The legacy recipe remains the default for existing runs. The improved recipe uses
AdamW, a downweighted no-object class, summed coordinate L1 and gradient clipping.
Compare COCO AP with a separately trained legacy baseline; improvement is not
guaranteed. The detector starts from random weights, including with distillation.
Resume with the same recipe; the evaluator runs a separate validation pass.
"""

import argparse
from pathlib import Path

import torch
from components.semi_detr.detr_adapter import DeTrAdapter
from components.semi_detr.semi_detr_defs import SemiDETRConfig
from components.utils.device import get_device
from components.utils.logger import configure_logger, logger
from components.vit.detr import (
    DeTr,
    DetrArchConfig,
    DetrVariant,
    HungarianMatcher,
    SetCriterion,
    _abs_xywh_to_norm_cxcywh,
    _create_detection_loaders,
    _evaluate_validation_proxy,
    _restore_training_state,
)
from components.vit.detr import (
    _load_teacher_model as _component_load_teacher_model,
)
from components.vit.teacher_models import create_teacher_model


def _load_teacher_model(teacher_model_name, teacher_checkpoint_path, teacher_variant, device, **teacher_kwargs):
    return _component_load_teacher_model(
        teacher_model_name,
        teacher_checkpoint_path,
        teacher_variant,
        device,
        _teacher_factory=create_teacher_model,
        **teacher_kwargs,
    )


def train(  # noqa: C901
    data_root: str = "./data/kaggle/coco/coco2017/",
    variant: str = "s",
    teacher_model_name: str = "none",
    teacher_checkpoint_path: str | None = None,
    teacher_variant: str = "auto",
    epochs: int = 100,
    start_epoch: int = 0,
    batch_size: int = 32,
    learning_rate: float | None = None,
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
    recipe: str = "legacy",
    eval_map_every: int = 0,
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
        learning_rate: Initial learning rate; defaults to 1e-3 for legacy or 2e-4 for improved.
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
        recipe: "legacy" or the opt-in AdamW / reweighted-loss "improved" recipe.
        eval_map_every: Evaluate COCO AP every N epochs and at the end; 0 disables it.
    """

    torch.manual_seed(seed)
    if recipe not in ("legacy", "improved"):
        raise ValueError("recipe must be 'legacy' or 'improved'")
    if learning_rate is None:
        learning_rate = 2e-4 if recipe == "improved" else 1e-3
    if not 0 < learning_rate < float("inf"):
        raise ValueError("learning_rate must be finite and positive")
    if eval_map_every < 0:
        raise ValueError("eval_map_every must be non-negative")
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
    criterion = SetCriterion(
        num_classes=num_classes,
        matcher=matcher,
        background_weight=0.1 if recipe == "improved" else 1.0,
        bbox_coordinate_sum=recipe == "improved",
    ).to(device)

    if recipe == "improved":
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.937, weight_decay=weight_decay)

    evaluator = None
    if eval_map_every:
        from experiments.semi_detr.evaluation import COCOEvaluator

        eval_cfg = SemiDETRConfig(
            data_root=data_root,
            num_classes=num_classes,
            image_size=image_size,
            eval_batch_size=batch_size,
            num_workers=val_loader.num_workers,
            pin_memory=val_loader.pin_memory,
            persistent_workers=val_loader.persistent_workers,
            prefetch_factor=val_loader.prefetch_factor or 2,
            amp=amp_enabled and amp_dtype == torch.bfloat16,
        )
        evaluator = COCOEvaluator(eval_cfg, train_loader.dataset.category_ids)
        eval_model = DeTrAdapter(model, allow_teacher=True).to(device)

    if teacher_model is None:
        logger.info(f"Training DETR-{variant} (no teacher) - baseline")
    else:
        logger.info(f"Training DETR-{variant} with {teacher_model.model_name} teacher")
        logger.info("  Distillation enabled; compare against the no-teacher baseline to measure its benefit")

    logger.info("Training recipe: %s; learning rate: %.2g", recipe, learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=start_epoch + epochs)
    resume_path = Path(save_dir) / f"epoch_{start_epoch:03d}.pth"
    if start_epoch and resume_path.is_file():
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=True)
        if checkpoint.get("training_recipe", "legacy") != recipe:
            raise ValueError("Resume requires the same DETR training recipe")
        del checkpoint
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
            if recipe == "improved":
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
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

        metrics = None
        if evaluator is not None and ((epoch + 1) % eval_map_every == 0 or epoch_rel + 1 == epochs):
            eval_model.eval()
            metrics = evaluator(eval_model)
            logger.info(
                "COCO validation epoch %d | map=%.4f map50=%.4f map75=%.4f",
                epoch + 1,
                metrics["map"],
                metrics["map50"],
                metrics["map75"],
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
                "training_recipe": recipe,
                "coco_metrics": metrics,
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
    parser.add_argument("--learning-rate", type=float, help="Initial learning rate (default depends on recipe)")
    parser.add_argument("--recipe", choices=("legacy", "improved"), default="legacy")
    parser.add_argument("--eval-map-every", type=int, default=0, help="Evaluate COCO AP every N epochs; 0 disables")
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
        recipe=args.recipe,
        eval_map_every=args.eval_map_every,
    )


if __name__ == "__main__":
    configure_logger("detr")
    main()
