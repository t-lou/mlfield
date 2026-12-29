"""DETR with a frozen DINO backbone, rather than a separate distillation teacher.

    python experiments/supervised_baselines/detr/detr_dino.py --backbone dino-v2 --output-dir runs/detr_dino
    python experiments/supervised_baselines/detr/detr_dino.py --path-config my_run.yaml

Use ``--help`` to see the available options.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # project root -> `components`

import argparse

import torch
from components.detection.detr import (
    DetrArchConfig,
    DetrDecoder,
    DetrEncoder,
    DetrHead,
    DetrVariant,
    _create_detection_loaders,
    _create_detr_optimization,
    _criterion_targets,
    _evaluate_validation_proxy,
    _load_teacher_model,
    _resolve_training_recipe,
    _restore_training_state,
)
from components.detection.detr_train_config import DetrDinoTrainConfig
from components.distillation.teacher_models import TeacherModel
from components.utils.config import parse_config_args
from components.utils.device import get_device
from components.utils.logger import logger
from components.utils.run import setup_run
from components.utils.train_utils import backward_step
from experiments.supervised_baselines.detr.detr import _log_diagnostics, _save_atomically
from experiments.supervised_baselines.detr.evaluation import EvaluationDetector, build_evaluator
from torch import nn


class FrozenDinoDetr(nn.Module):
    """Frozen DINO patch features -> trainable projection -> existing DETR layers."""

    def __init__(
        self,
        backbone: TeacherModel,
        num_classes: int = 80,
        arch: DetrArchConfig | None = None,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.arch = arch or DetrArchConfig()
        self.num_classes = num_classes
        # Reconstruct the frozen source explicitly; keep its weights out of each detector checkpoint.
        object.__setattr__(self, "backbone", backbone)
        for parameter in backbone.parameters():
            parameter.requires_grad = False
        backbone.eval()
        self.input_projection = nn.Conv2d(backbone.feature_dim, self.arch.embed_dim, kernel_size=1)
        self.encoder = DetrEncoder(self.arch.embed_dim, self.arch.num_layers, self.arch.num_heads)
        self.decoder = DetrDecoder(
            self.arch.embed_dim, self.arch.num_queries, self.arch.num_layers, self.arch.num_heads
        )
        self.encoder.gradient_checkpointing = gradient_checkpointing
        self.decoder.gradient_checkpointing = gradient_checkpointing
        self.head = DetrHead(num_classes, self.arch.embed_dim)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self.backbone.to(self.input_projection.weight.device)
        return self

    def forward(self, images: torch.Tensor, with_teacher: bool = True) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Return the existing DETR output contract; there is no distillation loss.

        ``with_teacher`` is accepted for the shared validation helper. DINO is the
        required backbone and always runs, including inference.
        """
        with torch.no_grad():
            features, _, _ = self.backbone.extract_features(images)
        if features.ndim != 4 or features.shape[:2] != (images.shape[0], self.backbone.feature_dim):
            raise ValueError("DINO must return spatial features shaped (batch, feature_dim, height, width)")
        features = self.input_projection(features.float()).flatten(2).transpose(1, 2)
        outputs = self.head(self.decoder(self.encoder(features)))
        return outputs, features.new_zeros(())


def _validate(args: DetrDinoTrainConfig) -> None:
    if min(args.epochs, args.batch_size, args.image_size, args.num_classes) < 1 or args.start_epoch < 0:
        raise ValueError("epochs, batch-size, image-size and num-classes must be positive; start-epoch non-negative")
    if args.backbone_input_size is not None and args.backbone_input_size < 1:
        raise ValueError("backbone-input-size must be positive")
    if args.learning_rate is not None and not 0 < args.learning_rate < float("inf"):
        raise ValueError("learning-rate must be finite and positive")
    if args.eval_map_every < 0:
        raise ValueError("eval-map-every must be non-negative")


def _settings(args: DetrDinoTrainConfig, backbone) -> dict:
    """What a resumed run must agree on."""
    return {
        "backbone": args.backbone,
        "backbone_checkpoint": str(Path(args.backbone_checkpoint).resolve()) if args.backbone_checkpoint else None,
        "backbone_variant": args.backbone_variant,
        "backbone_input_size": backbone.input_size,
        "backbone_input_norm": args.backbone_input_norm or ("denormalize" if args.backbone == "dino" else "none"),
        "variant": args.variant,
        "num_classes": args.num_classes,
        "image_size": args.image_size,
    }


def _check_resume(path: Path, settings: dict) -> None:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("frozen_dino_settings") != settings:
        raise ValueError("Resume requires the same frozen DINO source, preprocessing and detector settings")


def _train_epoch(
    model, loader, criterion, optimizer, scaler, device, *, image_size: int, amp_enabled: bool, amp_dtype, clip: bool
) -> torch.Tensor:
    """One epoch; returns the summed loss."""
    total = torch.zeros((), device=device)
    for images, targets, _ in loader:
        images = images.to(device, non_blocking=True)
        targets = [_criterion_targets(target, image_size, device) for target in targets]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            outputs, _ = model(images)
        loss = criterion({key: value.float() for key, value in outputs.items()}, targets)["loss"]
        backward_step(loss, optimizer, scaler, model.parameters(), 0.1 if clip else 0.0)
        total += loss.detach()
    return total


def train(args: DetrDinoTrainConfig) -> None:
    _validate(args)
    recipe = _resolve_training_recipe(args.recipe, args.output_dir, args.start_epoch)
    torch.manual_seed(args.seed)
    device = get_device()
    amp_enabled = args.amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and amp_dtype == torch.float16)
    backbone = _load_teacher_model(
        args.backbone,
        args.backbone_checkpoint,
        args.backbone_variant,
        device,
        input_size=args.backbone_input_size,
        input_norm=args.backbone_input_norm,
        use_amp=args.amp,
    )
    if backbone is None:
        raise ValueError("A DINO backbone is required")
    model = FrozenDinoDetr(
        backbone,
        args.num_classes,
        DetrArchConfig(variant=DetrVariant[args.variant.upper()]),
        args.gradient_checkpointing,
    ).to(device)
    train_loader, val_loader = _create_detection_loaders(
        args.data_root,
        args.batch_size,
        args.num_workers,
        args.seed,
        args.image_size,
        augment=args.augment,
        start_epoch=args.start_epoch,
    )
    logger.info("Training augmentation: %s", "enabled" if args.augment else "disabled")
    evaluator = (
        build_evaluator(
            val_loader,
            train_loader.dataset.category_ids,
            args.num_classes,
            args.image_size,
            amp_enabled and amp_dtype == torch.bfloat16,
        )
        if args.eval_map_every
        else None
    )
    eval_model = EvaluationDetector(model)
    criterion, optimizer = _create_detr_optimization(model, args.num_classes, recipe, args.learning_rate)
    criterion = criterion.to(device)
    logger.info("Training recipe: %s; learning rate: %.2g", recipe, optimizer.param_groups[0]["lr"])
    if recipe == "legacy":
        logger.warning("Resuming/using legacy SGD and loss scaling; prefer --recipe improved for a fresh run.")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.start_epoch + args.epochs)
    save_dir = Path(args.output_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    settings = _settings(args, backbone)
    if args.start_epoch > 0:
        _check_resume(save_dir / f"epoch_{args.start_epoch:03d}.pth", settings)
    _restore_training_state(model, optimizer, scaler, save_dir, args.start_epoch, device, scheduler)
    if args.start_epoch + args.epochs > scheduler.T_max:
        raise ValueError("Requested end epoch exceeds the saved cosine schedule; use the remaining epoch count")
    logger.info(
        "Frozen %s backbone at %dpx; training DETR-%s projection/encoder/decoder/head",
        backbone.model_name,
        backbone.input_size,
        args.variant,
    )
    set_epoch = getattr(getattr(train_loader, "sampler", None), "set_epoch", None)
    for epoch in range(args.start_epoch, args.start_epoch + args.epochs):
        model.train()
        if set_epoch is not None:
            set_epoch(epoch)
        total = _train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            image_size=args.image_size,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            clip=recipe == "improved",
        )
        if len(train_loader) == 0:
            raise RuntimeError("Training loader produced no batches")
        scheduler.step()
        train_loss = (total / len(train_loader)).item()
        val_loss, foreground_rate, _, _, diagnostics = _evaluate_validation_proxy(
            model,
            val_loader,
            criterion,
            device,
            0.0,
            args.image_size,
            amp_enabled,
            amp_dtype,
            return_diagnostics=True,
        )
        metrics = None
        if evaluator is not None and (
            (epoch + 1) % args.eval_map_every == 0 or epoch + 1 == args.start_epoch + args.epochs
        ):
            eval_model.eval()
            metrics = evaluator(eval_model)
        ap_text = f" | AP50={metrics['map50']:.4f} AP={metrics['map']:.4f}" if metrics is not None else ""
        logger.info(
            "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | val_foreground_rate_proxy=%.4f%s",
            epoch + 1,
            args.start_epoch + args.epochs,
            train_loss,
            val_loss,
            foreground_rate,
            ap_text,
        )
        _log_diagnostics(diagnostics)
        path = save_dir / f"epoch_{epoch + 1:03d}.pth"
        _save_atomically(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "frozen_dino_settings": settings,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "training_recipe": recipe,
                "augmentation": args.augment,
                "val_diagnostics": diagnostics,
                "coco_metrics": metrics,
                "val_ap": metrics["map"] if metrics is not None else None,
                "val_ap50": metrics["map50"] if metrics is not None else None,
                "detector_config": {
                    "image_size": args.image_size,
                    "category_ids": train_loader.dataset.category_ids,
                },
            },
            path,
        )


def parse_args() -> DetrDinoTrainConfig:
    parser = argparse.ArgumentParser(description="DETR with a frozen DINO backbone")
    help_text = {
        "variant": "Trainable DETR variant",
        "backbone": "dino = in-house checkpoint, dino-v1 / dino-v2 = official backbone",
        "backbone_checkpoint": "In-house DINO checkpoint or official raw backbone weights",
        "backbone_variant": "Official: small / base (v2 also large / giant)",
        "backbone_input_size": "Frozen DINO input resolution",
        "image_size": "Detection dataset resize and target normalization",
        "augment": "Training-only joint random crop, affine, flip, color jitter and noise (same recipe as YOLO)",
        "epochs": "Additional epochs within the saved schedule horizon",
        "learning_rate": "Default: 2e-4 improved, 1e-3 legacy",
        "recipe": "legacy or improved; default: improved for new runs, the saved recipe when resuming",
        "eval_map_every": "Evaluate COCO AP every N epochs; 0 disables",
        "gradient_checkpointing": "Checkpoint trainable DETR layers only",
    }
    return parse_config_args(
        parser,
        DetrDinoTrainConfig,
        "experiments/supervised_baselines/detr/default_detr_dino.yaml",
        help_text=help_text,
    )


def main() -> None:
    cfg = parse_args()
    setup_run("detr_dino", cfg.output_dir, cfg)
    train(cfg)


if __name__ == "__main__":
    main()
