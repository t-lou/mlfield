"""DETR with a frozen DINO backbone, rather than a separate distillation teacher.

Run from the project root and use ``--help`` to see the available options.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from components.utils.config import parse_args_with_yaml
from components.utils.device import get_device
from components.utils.logger import logger
from components.utils.run import setup_run
from components.vit.detr import (
    DetrArchConfig,
    DetrDecoder,
    DetrEncoder,
    DetrHead,
    DetrVariant,
    _abs_xywh_to_norm_cxcywh,
    _create_detection_loaders,
    _create_detr_optimization,
    _evaluate_validation_proxy,
    _load_teacher_model,
    _resolve_training_recipe,
    _restore_training_state,
)
from components.vit.teacher_models import TeacherModel
from experiments.supervised_baselines.detr.evaluation import EvaluationDetector, build_evaluator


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


def train(args: argparse.Namespace) -> None:  # noqa: C901
    if min(args.epochs, args.batch_size, args.image_size, args.num_classes) < 1 or args.start_epoch < 0:
        raise ValueError("epochs, batch-size, image-size and num-classes must be positive; start-epoch non-negative")
    if args.backbone_input_size is not None and args.backbone_input_size < 1:
        raise ValueError("backbone-input-size must be positive")
    if args.learning_rate is not None and not 0 < args.learning_rate < float("inf"):
        raise ValueError("learning-rate must be finite and positive")
    recipe = _resolve_training_recipe(args.recipe, args.save_dir, args.start_epoch)
    if args.eval_map_every < 0:
        raise ValueError("eval-map-every must be non-negative")
    torch.manual_seed(args.seed)
    device = get_device()
    amp_enabled = not args.disable_amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and amp_dtype == torch.float16)
    backbone = _load_teacher_model(
        args.backbone,
        args.backbone_checkpoint,
        args.backbone_variant,
        device,
        input_size=args.backbone_input_size,
        input_norm=args.backbone_input_norm,
        use_amp=not args.disable_amp,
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
        args.data_root, args.batch_size, args.num_workers, args.seed, args.image_size, augment=args.augment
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
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    settings = {
        "backbone": args.backbone,
        "backbone_checkpoint": str(Path(args.backbone_checkpoint).resolve()) if args.backbone_checkpoint else None,
        "backbone_variant": args.backbone_variant,
        "backbone_input_size": backbone.input_size,
        "backbone_input_norm": args.backbone_input_norm or ("denormalize" if args.backbone == "dino" else "none"),
        "variant": args.variant,
        "num_classes": args.num_classes,
        "image_size": args.image_size,
    }
    if args.start_epoch > 0:
        state = torch.load(save_dir / f"epoch_{args.start_epoch:03d}.pth", map_location="cpu", weights_only=True)
        if state.get("frozen_dino_settings") != settings:
            raise ValueError("Resume requires the same frozen DINO source, preprocessing and detector settings")
        del state
    _restore_training_state(model, optimizer, scaler, save_dir, args.start_epoch, device, scheduler)
    if args.start_epoch + args.epochs > scheduler.T_max:
        raise ValueError("Requested end epoch exceeds the saved cosine schedule; use the remaining epoch count")
    logger.info(
        "Frozen %s backbone at %dpx; training DETR-%s projection/encoder/decoder/head",
        backbone.model_name,
        backbone.input_size,
        args.variant,
    )
    for epoch in range(args.start_epoch, args.start_epoch + args.epochs):
        model.train()
        total = torch.zeros((), device=device)
        for images, targets, _ in train_loader:
            images = images.to(device, non_blocking=True)
            targets = [
                {
                    "boxes": _abs_xywh_to_norm_cxcywh(target["boxes"].to(device), args.image_size),
                    "labels": target["labels"].to(device),
                }
                for target in targets
            ]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                outputs, _ = model(images)
            loss = criterion({key: value.float() for key, value in outputs.items()}, targets)["loss"]
            scaler.scale(loss).backward()
            if recipe == "improved":
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            scaler.step(optimizer)
            scaler.update()
            total += loss.detach()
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
        path = save_dir / f"epoch_{epoch + 1:03d}.pth"
        temporary = path.with_name(path.name + ".tmp")
        torch.save(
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
            temporary,
        )
        temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="./data/kaggle/coco/coco2017")
    parser.add_argument("--variant", choices=("s", "m", "l", "xl"), default="s", help="Trainable DETR variant")
    parser.add_argument("--backbone", choices=("dino", "dino-v1", "dino-v2"), default="dino-v2")
    parser.add_argument("--backbone-checkpoint", help="In-house DINO checkpoint or official raw backbone weights")
    parser.add_argument("--backbone-variant", default="auto", help="Official: small/base (v2 also large/giant)")
    parser.add_argument("--backbone-input-size", type=int, help="Frozen DINO input resolution")
    parser.add_argument("--backbone-input-norm", choices=("none", "imagenet", "denormalize"))
    parser.add_argument("--image-size", type=int, default=640, help="Detection dataset resize and target normalization")
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Training-only joint random crop, affine, flip, color jitter and noise (same recipe as YOLO)",
    )
    parser.add_argument("--num-classes", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=100, help="Additional epochs within the saved schedule horizon")
    parser.add_argument("--start-epoch", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, help="Default: 2e-4 improved, 1e-3 legacy")
    parser.add_argument(
        "--recipe",
        choices=("legacy", "improved"),
        help="Default: improved for new runs; saved recipe when resuming",
    )
    parser.add_argument("--save-dir", default="detr_dino_checkpoints")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--disable-amp", action="store_true")
    parser.add_argument("--eval-map-every", type=int, default=1, help="Evaluate COCO AP every N epochs; 0 disables")
    parser.add_argument("--gradient-checkpointing", action="store_true", help="Checkpoint trainable DETR layers only")
    args = parse_args_with_yaml(parser)
    setup_run("detr_dino", args.save_dir, args=args)
    train(args)


if __name__ == "__main__":
    main()
