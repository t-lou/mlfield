"""Train DETR with COCO mAP/AP50 every epoch (disable with --eval-map-every 0).

New runs use the improved recipe; resumes retain the saved recipe. It uses
AdamW, a downweighted no-object class, summed coordinate L1 and gradient clipping.
Compare COCO AP with a separately trained legacy baseline; improvement is not
guaranteed. The detector starts from random weights, including with distillation.
``--attention deformable`` swaps in Deformable DETR (components.vit.deformable_*), which trains much faster.
Resume with the same recipe; the evaluator runs a separate validation pass.

    python experiments/supervised_baselines/detr/detr.py --recipe improved --output-dir runs/detr
    python experiments/supervised_baselines/detr/detr.py --path-config my_run.yaml
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # project root -> `components`

import argparse

import torch
from components.detection.detr import (
    DeTr,
    DetrArchConfig,
    DetrVariant,
    _create_detection_loaders,
    _create_detr_optimization,
    _criterion_targets,
    _evaluate_validation_proxy,
    _outputs_to_float,
    _resolve_training_recipe,
    _restore_training_state,
)
from components.detection.detr import (
    _load_teacher_model as _component_load_teacher_model,
)
from components.detection.detr_train_config import DetrTrainConfig
from components.distillation.teacher_models import create_teacher_model
from components.utils.config import parse_config_args
from components.utils.device import get_device
from components.utils.logger import logger
from components.utils.run import setup_run
from components.utils.sampler import EPOCH_SEED_STEP
from components.utils.train_utils import backward_step
from experiments.supervised_baselines.detr.evaluation import EvaluationDetector, build_evaluator


def _load_teacher_model(teacher_model_name, teacher_checkpoint_path, teacher_variant, device, **teacher_kwargs):
    return _component_load_teacher_model(
        teacher_model_name,
        teacher_checkpoint_path,
        teacher_variant,
        device,
        _teacher_factory=create_teacher_model,
        **teacher_kwargs,
    )


_VARIANTS = {"s": DetrVariant.S, "m": DetrVariant.M, "l": DetrVariant.L, "xl": DetrVariant.XL}


def _validate_run(learning_rate, eval_map_every: int, epochs: int, start_epoch: int, batch_size: int) -> None:
    if learning_rate is not None and not 0 < learning_rate < float("inf"):
        raise ValueError("learning_rate must be finite and positive")
    if eval_map_every < 0:
        raise ValueError("eval_map_every must be non-negative")
    if epochs < 1 or start_epoch < 0 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive; start_epoch must be non-negative")


def _validate_model(variant: str, distill_weight: float, teacher_input_size, image_size: int) -> DetrVariant:
    """Check the model settings and return the variant."""
    if not 0 <= distill_weight < float("inf"):
        raise ValueError("distill_weight must be finite and non-negative")
    if teacher_input_size is not None and teacher_input_size < 1:
        raise ValueError("teacher_input_size must be positive")
    if variant.lower() not in _VARIANTS:
        raise ValueError(f"Invalid variant '{variant}'. Choices: {list(_VARIANTS.keys())}")
    if image_size < 16 or image_size % 16:
        raise ValueError("image_size must be a positive multiple of 16")
    return _VARIANTS[variant.lower()]


def _log_setup(variant: str, teacher_model, arch: DetrArchConfig, recipe: str, optimizer) -> None:
    if teacher_model is None:
        logger.info(f"Training DETR-{variant} (no teacher) - baseline")
    else:
        logger.info(f"Training DETR-{variant} with {teacher_model.model_name} teacher")
        logger.info("  Distillation enabled; compare against the no-teacher baseline to measure its benefit")

    if arch.deformable:
        logger.info(
            "Deformable attention: %d levels, %d points, box_refine=%s, aux_loss=%s",
            arch.deformable_levels,
            arch.deformable_points,
            arch.box_refine,
            arch.aux_loss,
        )
    logger.info("Training recipe: %s; learning rate: %.2g", recipe, optimizer.param_groups[0]["lr"])
    if recipe == "legacy":
        logger.warning(
            "Legacy DETR uses SGD, background weight 1 and coordinate-mean L1; "
            "a low loss can hide foreground collapse. Prefer a fresh --recipe improved run."
        )


def _train_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    *,
    image_size: int,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    clip: bool,
    distill_weight: float,
) -> torch.Tensor:
    """One epoch; returns the summed (total, detection, distillation) losses."""
    totals = torch.zeros(3, device=device)
    for images, targets, _ in loader:
        images = images.to(device, non_blocking=True)
        targets = [_criterion_targets(t, image_size, device) for t in targets]

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            predictions, distill_loss = model(images)

        # Matching (Hungarian assignment) and GIoU are precision-sensitive, so run
        # the loss computation in fp32 even though the model forward ran under AMP.
        predictions_fp32 = _outputs_to_float(predictions)
        detection_loss = criterion(predictions_fp32, targets)["loss"]
        loss = detection_loss + distill_weight * distill_loss.float()

        backward_step(loss, optimizer, scaler, model.parameters(), 0.1 if clip else 0.0)
        totals += torch.stack((loss.detach(), detection_loss.detach(), distill_loss.detach()))
    return totals


def _log_epoch(epoch: int, epochs: int, train_losses, val_losses, metrics, diagnostics) -> None:
    train_loss, train_detection_loss, train_distill_loss = train_losses
    val_loss, val_detection_loss, val_distill_loss, val_match_rate = val_losses
    ap_text = f" | AP50={metrics['map50']:.4f} AP={metrics['map']:.4f}" if metrics is not None else ""
    logger.info(
        f"Epoch {epoch + 1}/{epochs} | "
        f"train_loss={train_loss:.4f} (det={train_detection_loss:.4f}, dist={train_distill_loss:.4f}) | "
        f"val_loss={val_loss:.4f} (det={val_detection_loss:.4f}, dist={val_distill_loss:.4f}) | "
        f"val_foreground_rate_proxy={val_match_rate:.4f}{ap_text}"
    )
    _log_diagnostics(diagnostics)


def _log_diagnostics(diagnostics: dict) -> None:
    logger.info(
        "Validation components | CE=%.4f L1=%.4f GIoU=%.4f | "
        "foreground_CE=%.4f background_CE=%.4f matched_accuracy=%.4f",
        diagnostics["ce"],
        diagnostics["bbox"],
        diagnostics["giou"],
        diagnostics["foreground_ce"],
        diagnostics["background_ce"],
        diagnostics["matched_accuracy"],
    )


def _save_atomically(state: dict, path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def train(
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
    recipe: str | None = None,
    eval_map_every: int = 1,
    attention: str = "standard",
    deformable_levels: int = 2,
    deformable_points: int = 4,
    box_refine: bool = True,
    aux_loss: bool = True,
    deformable_low_memory: bool = False,
    deformable_impl: str = "kernels",
    augment: bool = False,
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
        recipe: Defaults to "improved" for a new run, or the checkpoint recipe on
            resume. Explicit "legacy" preserves the old SGD / unweighted loss.
        eval_map_every: Evaluate COCO AP every N epochs and at the end; 0 disables it.
        attention: "standard" (dense DETR attention) or "deformable" (Deformable DETR: multi-scale
            deformable attention, converges in far fewer epochs).
        deformable_levels: Pyramid levels (1-4) from the stride-16 ViT map: 1 = 16, 2 = 16/32 (default),
            3 = 8/16/32 (about 4x the encoder tokens, much slower), 4 = 8/16/32/64.
        deformable_points: Sampled points per attention head and level.
        box_refine: Refine boxes layer by layer in the deformable decoder.
        aux_loss: Also supervise every intermediate deformable decoder layer.
        deformable_low_memory: Recompute the encoder's deformable sampling in backward: less memory, slower (torch impl).
        deformable_impl: "kernels" (default) runs the prebuilt hub CUDA kernel (needs `pip install kernels`, CUDA and
            network for the first download; raises instead of falling back) or "torch" for pure PyTorch.
        augment: Apply the shared detection crop/affine/flip/color/noise recipe to training images
            and boxes only, before normalization. Disabled by default for existing-run compatibility.
    """

    torch.manual_seed(seed)
    _validate_run(learning_rate, eval_map_every, epochs, start_epoch, batch_size)
    recipe = _resolve_training_recipe(recipe, save_dir, start_epoch)
    detr_variant = _validate_model(variant, distill_weight, teacher_input_size, image_size)

    num_classes = 80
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
    train_loader, val_loader = _create_detection_loaders(
        data_root, batch_size, num_workers, seed, image_size, augment=augment, start_epoch=start_epoch
    )
    logger.info("Training augmentation: %s", "enabled" if augment else "disabled")

    # Create model with flexible architecture
    arch = DetrArchConfig(
        variant=detr_variant,
        attention=attention,
        deformable_levels=deformable_levels,
        deformable_points=deformable_points,
        box_refine=box_refine,
        aux_loss=aux_loss,
        low_memory=deformable_low_memory,
        deformable_impl=deformable_impl,
    )
    model = DeTr(
        num_classes=num_classes,
        arch=arch,
        teacher_model=teacher_model,
        gradient_checkpointing=gradient_checkpointing,
    ).to(device)

    criterion, optimizer = _create_detr_optimization(model, num_classes, recipe, learning_rate)
    criterion = criterion.to(device)

    evaluator = None
    if eval_map_every:
        evaluator = build_evaluator(
            val_loader,
            train_loader.dataset.category_ids,
            num_classes,
            image_size,
            amp_enabled and amp_dtype == torch.bfloat16,
        )
        eval_model = EvaluationDetector(model)

    _log_setup(variant, teacher_model, arch, recipe, optimizer)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=start_epoch + epochs)
    _restore_training_state(model, optimizer, scaler, save_dir, start_epoch, device, scheduler)
    if start_epoch + epochs > scheduler.T_max:
        raise ValueError(
            f"Requested end epoch {start_epoch + epochs} exceeds the saved cosine horizon {scheduler.T_max}; "
            "use the remaining epoch count rather than restarting the schedule"
        )

    if start_epoch > 0:
        torch.manual_seed(seed + EPOCH_SEED_STEP * start_epoch)
    set_epoch = getattr(getattr(train_loader, "sampler", None), "set_epoch", None)
    for epoch_rel in range(epochs):
        epoch = start_epoch + epoch_rel

        model.train()
        if set_epoch is not None:
            set_epoch(epoch)
        totals = _train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            image_size=image_size,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            clip=recipe == "improved",
            distill_weight=distill_weight,
        )

        if len(train_loader) == 0:
            raise RuntimeError("Training loader produced no batches")
        scheduler.step()
        train_loss, train_detection_loss, train_distill_loss = (totals / len(train_loader)).tolist()
        val_loss, val_match_rate, val_detection_loss, val_distill_loss, diagnostics = _evaluate_validation_proxy(
            model,
            val_loader,
            criterion,
            device,
            distill_weight,
            image_size,
            amp_enabled,
            amp_dtype,
            eval_with_teacher=eval_with_teacher,
            return_diagnostics=True,
        )

        metrics = None
        if evaluator is not None and ((epoch + 1) % eval_map_every == 0 or epoch_rel + 1 == epochs):
            eval_model.eval()
            metrics = evaluator(eval_model)
        _log_epoch(
            epoch,
            epochs,
            (train_loss, train_detection_loss, train_distill_loss),
            (val_loss, val_detection_loss, val_distill_loss, val_match_rate),
            metrics,
            diagnostics,
        )

        checkpoint_path = Path(save_dir) / f"epoch_{epoch + 1:03d}.pth"
        _save_atomically(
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
                "augmentation": augment,
                "coco_metrics": metrics,
                "val_ap": metrics["map"] if metrics is not None else None,
                "val_ap50": metrics["map50"] if metrics is not None else None,
                "val_diagnostics": diagnostics,
                "detector_config": {
                    "variant": variant,
                    **arch.to_dict(),
                    "image_size": image_size,
                    "num_classes": num_classes,
                    "category_ids": train_loader.dataset.category_ids,
                },
            },
            checkpoint_path,
        )


def main():
    cfg = parse_args()
    setup_run("detr", cfg.output_dir, cfg)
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
        num_workers=cfg.num_workers,
        image_size=cfg.image_size,
        gradient_checkpointing=cfg.gradient_checkpointing,
        teacher_input_size=cfg.teacher_input_size,
        teacher_input_norm=cfg.teacher_input_norm,
        teacher_random_init=cfg.teacher_random_init,
        eval_with_teacher=cfg.eval_teacher,
        recipe=cfg.recipe,
        eval_map_every=cfg.eval_map_every,
        attention=cfg.attention,
        deformable_levels=cfg.deformable_levels,
        deformable_points=cfg.deformable_points,
        box_refine=cfg.box_refine,
        aux_loss=cfg.aux_loss,
        deformable_low_memory=cfg.deformable_low_memory,
        deformable_impl=cfg.deformable_impl,
        augment=cfg.augment,
    )


def parse_args() -> DetrTrainConfig:
    parser = argparse.ArgumentParser(description="DETR with optional knowledge distillation (COCO)")
    help_text = {
        "teacher": "dino = in-house checkpoint; dino-v1 / dino-v2 = official pretrained backbone",
        "teacher_checkpoint": "In-house checkpoint (auto-detected if omitted), or official raw weights (downloaded)",
        "teacher_variant": "In-house: auto infers the architecture. Official: small (default), base; v2 also large, giant",
        "teacher_input_norm": "Default: undo the dataset normalization for in-house DINO, unchanged otherwise",
        "learning_rate": "Initial learning rate (default depends on the recipe)",
        "recipe": "legacy or improved; default: improved for new runs, the saved recipe when resuming",
        "augment": "Training-only joint random crop, affine, flip, color jitter and noise (same recipe as YOLO)",
        "start_epoch": "Epoch to resume from (the last finished epoch in --output-dir)",
        "eval_map_every": "Evaluate COCO AP every N epochs; 0 disables",
        "eval_teacher": "Compute the teacher during validation (--no-eval-teacher skips it)",
        "deformable_levels": "Deformable: feature pyramid levels, 1-4",
        "deformable_impl": "Deformable sampling: kernels (prebuilt CUDA kernel, raises instead of falling back) or torch",
        "box_refine": "Deformable: iterative box refinement (--no-box-refine disables)",
        "aux_loss": "Deformable: supervise all decoder layers (--no-aux-loss: only the last)",
        "num_workers": "DataLoader workers (default: chosen from the CPU count)",
    }
    return parse_config_args(
        parser, DetrTrainConfig, "experiments/supervised_baselines/detr/default_detr.yaml", help_text=help_text
    )


if __name__ == "__main__":
    main()
