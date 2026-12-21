"""Supervised Faster R-CNN training on COCO (``fast_rcnn_model.py`` has the detector).

A baseline next to ``yolo`` and ``detr`` in this experiment, and the supervised starting point for two-stage
teacher-student detectors: ``fast_rcnn_model.load_fast_rcnn`` / ``predict`` turn a checkpoint into a pseudo-label
teacher.
Validation reports the same COCO-style AP / AP50 as ``yolo.py`` (``average_precision``; not official COCO crowd/area
evaluation), so the numbers compare across the detectors of this folder.

    python -m experiments.supervised_baselines.fast_rcnn.fast_rcnn --data-root data/coco2017 --save-dir frcnn_runs/a
"""

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import torch
from components.augmentation.cnn_augmentations import gpu_color_jitter
from components.augmentation.detr import DETRTrainingAugmentation
from components.dataset.coco_like_detection_dataset import COCOLikeDetectionDataset, Mode
from components.utils.checkpoint_io import load_checkpoint, save_checkpoint
from components.utils.config import parse_args_with_yaml
from components.utils.device import get_device, resolve_num_workers
from components.utils.logger import logger
from components.utils.run import setup_run
from components.utils.train_utils import build_amp, seed_everything, warmup_cosine
from experiments.supervised_baselines.fast_rcnn.fast_rcnn_model import (
    RESNET_BACKBONES,
    FastRCNNConfig,
    build_fast_rcnn,
    predict,
    to_torchvision_targets,
)
from experiments.supervised_baselines.training_utils import (
    epoch_checkpoint_path,
    latest_epoch_checkpoint,
    refuse_to_overwrite,
)
from experiments.supervised_baselines.yolo.yolo import average_precision
from torch.utils.data import DataLoader

_FINITE_CHECK_INTERVAL = 50  # steps between the (synchronizing) checks for a diverged loss


def _collate(batch):
    """uint8 images stacked, targets kept as a list of dicts (their box counts differ)."""
    images, targets, image_ids = zip(*batch)
    return torch.stack(images, dim=0), list(targets), list(image_ids)


def _create_detection_loaders(data_root, batch_size, num_workers, seed, image_size, augment=False):
    """Train / val loaders: uint8 images at ``image_size`` and DETR-style targets (absolute XYWH, 0-based labels)."""
    train_dataset = COCOLikeDetectionDataset(
        data_root,
        split="train",
        image_size=image_size,
        mode=Mode.DETR,
        detr_transform=DETRTrainingAugmentation(image_size, photometric=False) if augment else None,
        return_uint8=True,
    )
    val_dataset = COCOLikeDetectionDataset(
        data_root, split="val", image_size=image_size, mode=Mode.DETR, return_uint8=True
    )
    workers = resolve_num_workers(num_workers)
    common = {"batch_size": batch_size, "pin_memory": torch.cuda.is_available(), "collate_fn": _collate}
    if workers > 0:
        common.update({"num_workers": workers, "prefetch_factor": 2, "persistent_workers": True})
    train_loader = DataLoader(
        train_dataset, shuffle=True, drop_last=True, generator=torch.Generator().manual_seed(seed), **common
    )
    return train_loader, DataLoader(val_dataset, shuffle=False, **common)


def _to_float(images: torch.Tensor, device: torch.device, color_jitter: bool = False) -> list[torch.Tensor]:
    """uint8 batch to a list of float images in [0, 1] (what the detector expects), optionally color-jittered.

    The photometric part of the augmentation runs here on the device: on the CPU workers the hue jitter alone costs
    tens of milliseconds per image.
    """
    batch = images.to(device, non_blocking=True).float().div_(255)
    return list(gpu_color_jitter(batch) if color_jitter else batch)


@torch.inference_mode()
def evaluate(model, loader, device, image_size: int, num_classes: int, max_batches: int = -1) -> dict[str, float]:
    """COCO-style AP / AP50 (fractions) on ``loader``; crowd regions are not part of the ground truth."""
    model.eval()
    detections, ground_truths = [], []
    for step, (images, targets, _) in enumerate(loader):
        if 0 <= max_batches <= step:
            break
        for boxes, scores, labels in predict(model, _to_float(images, device)):
            detections.append((boxes.cpu() / image_size, scores.cpu(), labels.cpu()))
        for target in to_torchvision_targets(targets):
            ground_truths.append((target["boxes"] / image_size, target["labels"] - 1))
    return average_precision(detections, ground_truths, num_classes=num_classes)


def _build_optimizer(model, learning_rate: float, momentum: float, weight_decay: float):
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [  # no weight decay on biases and normalization parameters
        {"params": [p for p in params if p.ndim > 1], "weight_decay": weight_decay},
        {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0.0},
    ]
    return torch.optim.SGD(groups, lr=learning_rate, momentum=momentum)


def train(  # noqa: C901
    data_root: str,
    save_dir: str,
    cfg: FastRCNNConfig,
    epochs: int = 12,
    batch_size: int = 8,
    learning_rate: float = 0.01,
    momentum: float = 0.9,
    weight_decay: float = 1e-4,
    warmup_iters: int = 500,
    grad_clip: float = 10.0,
    use_amp: bool = True,
    amp_dtype: str = "bfloat16",
    augment: bool = False,
    max_steps: int = -1,
    eval_ap_interval: int = 1,
    num_workers: int | None = None,
    seed: int = 42,
    resume: bool = False,
) -> None:
    """Train (SGD, linear warm-up, cosine decay per step) and save ``epoch_<n>.pth`` after every epoch."""
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    if not resume:
        refuse_to_overwrite(save_path)
    seed_everything(seed)
    device = get_device()
    latest = latest_epoch_checkpoint(save_path) if resume else None
    # a resumed run must not replay the shuffling (and augmentation randomness) of the epochs it already did
    train_loader, val_loader = _create_detection_loaders(
        data_root, batch_size, num_workers, seed + (latest[0] if latest else 0), cfg.image_size, augment
    )
    if len(train_loader) == 0:
        raise ValueError(f"fewer training images than one batch of {batch_size}")
    model = build_fast_rcnn(cfg).to(device)
    optimizer = _build_optimizer(model, learning_rate, momentum, weight_decay)
    amp_context, scaler = build_amp(device, use_amp, amp_dtype)

    steps_per_epoch = len(train_loader) if max_steps < 0 else min(max_steps, len(train_loader))
    total_steps = epochs * steps_per_epoch
    start_epoch = 0
    if latest is not None:
        start_epoch, path = latest
        state = load_checkpoint(path)
        if state["config"] != asdict(cfg):
            raise ValueError(f"{path} was trained with a different model config: {state['config']}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        logger.info("Resumed from %s (epoch %d)", path, start_epoch)

    for epoch in range(start_epoch, epochs):
        model.train()
        started, running, steps_done = time.time(), torch.zeros((), device=device), 0
        for step, (images, targets, _) in enumerate(train_loader):
            if step >= steps_per_epoch:
                break
            global_step = epoch * steps_per_epoch + step
            scale = warmup_cosine(global_step, warmup_iters, total_steps, min_ratio=0.0)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate * scale

            with amp_context:
                losses = model(_to_float(images, device, color_jitter=augment), to_torchvision_targets(targets, device))
            loss = sum(losses.values())

            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            running += loss.detach()  # no per-step host sync: the GPU keeps running ahead of the Python loop
            steps_done += 1
            if steps_done % _FINITE_CHECK_INTERVAL == 0 and not torch.isfinite(running):
                raise FloatingPointError(f"non-finite loss before step {global_step + 1}")

        if not torch.isfinite(running):
            raise FloatingPointError(f"non-finite loss in epoch {epoch + 1}")
        mean_loss = running.item() / max(1, steps_done)
        message = f"epoch {epoch + 1}/{epochs} loss {mean_loss:.4f} ({time.time() - started:.0f}s)"
        if eval_ap_interval > 0 and ((epoch + 1) % eval_ap_interval == 0 or epoch + 1 == epochs):
            metrics = evaluate(model, val_loader, device, cfg.image_size, cfg.num_classes, max_batches=max_steps)
            message += f", val AP {metrics['ap']:.4f} AP50 {metrics['ap50']:.4f}"
        logger.info(message)
        save_checkpoint(
            epoch_checkpoint_path(save_path, epoch + 1),
            asdict(cfg),
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            epoch=epoch + 1,
            train_loss=mean_loss,
        )


def main():
    parser = argparse.ArgumentParser(description="Faster R-CNN (ResNet-FPN) supervised baseline on COCO")
    parser.add_argument("--data-root", type=str, default="./data/kaggle/coco/coco2017")
    parser.add_argument("--save-dir", type=str, default="fast_rcnn_checkpoints")
    parser.add_argument("--backbone", type=str, default="resnet50", choices=RESNET_BACKBONES)
    parser.add_argument("--pretrained-backbone", action="store_true", help="ImageNet weights for the backbone")
    parser.add_argument(
        "--backbone-checkpoint",
        type=str,
        default="",
        help="classifier.py checkpoint of the same ResNet as the backbone start (instead of --pretrained-backbone)",
    )
    parser.add_argument("--trainable-layers", type=int, default=5, help="ResNet stages to train (5 = all)")
    parser.add_argument("--num-classes", type=int, default=80)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.01, help="Peak learning rate (SGD)")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-iters", type=int, default=500)
    parser.add_argument("--grad-clip", type=float, default=10.0, help="Max gradient norm (0 = no clipping)")
    parser.add_argument("--disable-amp", action="store_true", help="Disable mixed precision on CUDA")
    parser.add_argument("--amp-dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"])
    parser.add_argument("--augment", action="store_true", help="Shared detection augmentation (as yolo / detr)")
    parser.add_argument("--max-steps", type=int, default=-1, help="Steps (and val batches) per epoch, -1 = all")
    parser.add_argument("--eval-ap-interval", type=int, default=1, help="AP every N epochs (0 = never)")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Continue from the newest epoch checkpoint in --save-dir")

    args = parse_args_with_yaml(parser)
    setup_run("fast_rcnn", args.save_dir, args=args)
    cfg = FastRCNNConfig(
        num_classes=args.num_classes,
        backbone=args.backbone,
        pretrained_backbone=args.pretrained_backbone,
        backbone_checkpoint=args.backbone_checkpoint,
        trainable_layers=args.trainable_layers,
        image_size=args.image_size,
    )
    train(
        data_root=args.data_root,
        save_dir=args.save_dir,
        cfg=cfg,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_iters=args.warmup_iters,
        grad_clip=args.grad_clip,
        use_amp=not args.disable_amp,
        amp_dtype=args.amp_dtype,
        augment=args.augment,
        max_steps=args.max_steps,
        eval_ap_interval=args.eval_ap_interval,
        num_workers=args.num_workers,
        seed=args.seed,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
