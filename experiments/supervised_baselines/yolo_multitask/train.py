"""Train YOLOv8 for detection, optionally together with instance segmentation and person pose.

    python experiments/supervised_baselines/yolo_multitask/train.py --tasks "det seg pose" --output-dir runs/mt_all
    python experiments/supervised_baselines/yolo_multitask/train.py --path-config my_run.yaml

Run one training per task set with the same seed and compare the reports: the detector's initial weights, the
data order and the detection loss are the same for every task set. No augmentation yet.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # project root -> `components`

import argparse
import math
import time
from contextlib import nullcontext

import torch
from components.dataset.coco_like_detection_dataset import COCOLikeDetectionDataset
from components.detection.yolo import YOLOArchConfig, YOLOVariant
from components.detection.yolo_multitask import MASK_STRIDE, MultiTaskYOLO, normalize_tasks
from components.detection.yolo_multitask_config import YOLOMultiTaskConfig
from components.detection.yolo_training import (
    ImagePreprocessor,
    ModelEMA,
    YOLOConfig,
    build_yolo_optimizer,
    write_training_report,
)
from components.utils.config import config_to_dict, parse_config_args
from components.utils.device import get_device, resolve_num_workers
from components.utils.epoch_checkpoints import (
    epoch_checkpoint_path,
    latest_epoch_checkpoint,
    refuse_to_overwrite,
)
from components.utils.logger import logger
from components.utils.run import setup_run
from components.utils.sampler import EPOCH_SEED_STEP, EpochSampler
from experiments.supervised_baselines.yolo_multitask.evaluation import coco_ap, coco_results
from experiments.supervised_baselines.yolo_multitask.losses import multitask_loss
from torch.utils.data import DataLoader, Subset, default_collate

PERSON_CATEGORY_ID = 1


def collate_multitask(batch):
    """Images stacked; targets of all images concatenated into one dict, ``boxes`` with a leading batch index."""
    images, targets, image_ids = zip(*batch)
    targets = [t if isinstance(t, dict) else {"boxes": t} for t in targets]
    boxes = []
    for batch_index, target in enumerate(targets):
        rows = target["boxes"].reshape(-1, 5).float()
        boxes.append(torch.cat([rows.new_full((len(rows), 1), batch_index), rows], 1))
    flat = {"boxes": torch.cat(boxes)}
    for key in targets[0]:
        if key != "boxes":
            flat[key] = torch.cat([target[key] for target in targets])
    return default_collate(list(images)), flat, list(image_ids)


def build_dataset(data_root: str, split: str, image_size: int, tasks) -> COCOLikeDetectionDataset:
    return COCOLikeDetectionDataset(
        data_root,
        split=split,
        image_size=image_size,
        return_uint8=True,
        include_masks="seg" in tasks,
        include_keypoints="pose" in tasks,
        mask_size=image_size // MASK_STRIDE if "seg" in tasks else None,
    )


def total_loss(losses: dict, weights: dict) -> torch.Tensor:
    return sum(weights[name] * value for name, value in losses.items())


@torch.no_grad()
def evaluate(
    model, loader, dataset, preprocess, amp_context, weights, device, compute_ap=True, nms_on_cpu=False
) -> dict:
    """Validation losses per term and, with ``compute_ap``, COCO AP per enabled task."""
    model.eval()
    person_class = dataset.category_id_to_index.get(PERSON_CATEGORY_ID, -1)
    sums: dict[str, torch.Tensor] = {}
    results = {"bbox": [], "segm": [], "keypoints": []}
    seen: list[int] = []
    for images, targets, image_ids in loader:
        images = preprocess(images)
        targets = {k: v.to(device, non_blocking=True) for k, v in targets.items()}
        with amp_context:
            outputs = model(images)
        outputs = _as_float(outputs)
        for name, value in multitask_loss(outputs, targets, model.num_classes, model.tasks, person_class).items():
            sums[name] = sums.get(name, 0) + value
        if compute_ap:
            sizes = [(dataset.coco.imgs[i]["height"], dataset.coco.imgs[i]["width"]) for i in image_ids]
            batch = coco_results(
                outputs, image_ids, sizes, dataset.category_ids, model.num_classes, person_class, nms_on_cpu
            )
            for key, entries in batch.items():
                results[key].extend(entries)
            seen.extend(image_ids)
    model.train()

    losses = {name: float(value) / max(len(loader), 1) for name, value in sums.items()}
    metrics = {"loss": total_loss(losses, weights), "losses": losses}
    if compute_ap:
        metrics["bbox"] = coco_ap(dataset.coco, results["bbox"], "bbox", seen)
        if "seg" in model.tasks:
            metrics["segm"] = coco_ap(dataset.coco, results["segm"], "segm", seen)
        if "pose" in model.tasks:
            from pycocotools.coco import COCO

            metrics["keypoints"] = coco_ap(COCO(dataset.keypoints_ann_file), results["keypoints"], "keypoints", seen)
    return metrics


def _as_float(outputs: dict) -> dict:
    return {k: [m.float() for m in v] if isinstance(v, (list, tuple)) else v.float() for k, v in outputs.items()}


def _build_loaders(cfg: YOLOMultiTaskConfig, tasks, on_cuda: bool):
    """Datasets, the epoch sampler, the loader seed generator and the train / val loaders."""
    num_workers = resolve_num_workers(cfg.num_workers)
    train_set = build_dataset(cfg.data_root, "train", cfg.image_size, tasks)
    val_set = build_dataset(cfg.data_root, "val", cfg.image_size, tasks)
    val_images = len(val_set) if cfg.max_val_images <= 0 else min(cfg.max_val_images, len(val_set))
    loader_args = {
        "batch_size": cfg.batch_size,
        "num_workers": num_workers,
        "collate_fn": collate_multitask,
        "pin_memory": on_cuda,
        "persistent_workers": num_workers > 0,
    }
    sampler = EpochSampler(len(train_set), cfg.seed)
    loader_generator = torch.Generator().manual_seed(cfg.seed)  # seeds the workers
    train_loader = DataLoader(train_set, sampler=sampler, drop_last=True, generator=loader_generator, **loader_args)
    val_loader = DataLoader(Subset(val_set, range(val_images)), shuffle=False, **loader_args)
    if len(train_loader) == 0:
        raise ValueError("The training set is smaller than one batch")
    return train_set, val_set, val_images, sampler, loader_generator, train_loader, val_loader


def _build_amp(enabled: bool):
    """(autocast context, GradScaler or None): bfloat16 where supported, else float16 with loss scaling."""
    if not enabled:
        return nullcontext(), None
    if torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16), None
    return torch.autocast(device_type="cuda", dtype=torch.float16), torch.amp.GradScaler("cuda")


def _resume(path: Path, cfg: YOLOMultiTaskConfig, tasks, device, model, optimizer, ema, scaler) -> list:
    """Load a checkpoint into the training objects; returns its report epochs."""
    checkpoint = torch.load(path, map_location=device)
    if tuple(checkpoint["tasks"]) != tasks or checkpoint["variant"] != cfg.variant:
        raise ValueError(f"{path} was trained with tasks={checkpoint['tasks']}, variant={checkpoint['variant']}")
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if ema is not None and "ema_state_dict" in checkpoint:
        ema.load_state_dict(checkpoint["ema_state_dict"])
        ema.updates = checkpoint["ema_updates"]
    if scaler is not None and "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    return checkpoint["report_epochs"]


def _optimizer_step(loss, model, optimizer, scaler, grad_clip: float) -> None:
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
    else:
        loss.backward()
    if grad_clip > 0:
        # separately, so that the size of an extra head's gradient does not rescale the detector's
        for group in model.task_parameters():
            torch.nn.utils.clip_grad_norm_(group, grad_clip)
    if scaler is not None:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()


def _train_epoch(
    model,
    loader,
    optimizer,
    scaler,
    ema,
    preprocess,
    amp_context,
    device,
    cfg: YOLOMultiTaskConfig,
    epoch: int,
    *,
    steps: int,
    warmup_steps: int,
    tasks,
    weights: dict,
    person_class: int,
) -> dict[str, float]:
    """One epoch of ``steps`` batches; returns the mean of each loss term."""
    sums: dict[str, torch.Tensor] = {}
    for step, (images, targets, _) in enumerate(loader):
        if step >= steps:
            break
        lr = 0.5 * cfg.learning_rate * (1.0 + math.cos(math.pi * epoch / cfg.epochs))
        global_step = epoch * steps + step
        if global_step < warmup_steps:
            lr *= (global_step + 1) / warmup_steps
        for group in optimizer.param_groups:
            group["lr"] = lr
        images = preprocess(images)
        targets = {k: v.to(device, non_blocking=True) for k, v in targets.items()}
        optimizer.zero_grad(set_to_none=True)
        with amp_context:
            outputs = model(images)
        losses = multitask_loss(_as_float(outputs), targets, model.num_classes, tasks, person_class)
        _optimizer_step(total_loss(losses, weights), model, optimizer, scaler, cfg.grad_clip)
        if ema is not None:
            ema.update(model)
        for name, value in losses.items():
            sums[name] = sums.get(name, 0) + value.detach()
    return {name: float(value) / steps for name, value in sums.items()}


def _log_epoch(number: int, epochs: int, train_losses: dict, train_seconds: float, metrics: dict) -> None:
    ap_text = " | ".join(
        f"{key} AP={metrics[key]['ap']:.4f} AP50={metrics[key]['ap50']:.4f}"
        for key in ("bbox", "segm", "keypoints")
        if key in metrics
    )
    terms = ", ".join(f"{name}={value:.3f}" for name, value in train_losses.items())
    logger.info(
        f"Epoch {number}/{epochs} | train ({terms}) | val_loss={metrics['loss']:.3f} | {train_seconds:.0f}s {ap_text}"
    )


def _save_checkpoint(save_dir, number, cfg, tasks, model, optimizer, ema, scaler, report_epochs) -> None:
    checkpoint = {
        "epoch": number,
        "tasks": list(tasks),
        "variant": cfg.variant,
        "num_classes": model.num_classes,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "report_epochs": report_epochs,
    }
    if ema is not None:
        checkpoint.update({"ema_state_dict": ema.state_dict(), "ema_updates": ema.updates})
    if scaler is not None:
        checkpoint["scaler_state_dict"] = scaler.state_dict()
    path = epoch_checkpoint_path(save_dir, number)
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, tmp_path)
    tmp_path.replace(path)


def train(cfg: YOLOMultiTaskConfig) -> None:
    tasks = normalize_tasks(cfg.tasks.replace(",", " ").split())
    if cfg.image_size % 32:
        raise ValueError("--image-size must be a multiple of 32")
    weights = {
        "det": 1.0,
        "mask": cfg.mask_weight,
        "kpt": cfg.kpt_weight,
        "kpt_vis": cfg.kpt_vis_weight,
    }
    save_dir = Path(cfg.output_dir)
    if not cfg.resume:
        refuse_to_overwrite(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg.seed)
    device = get_device()
    on_cuda = device.type == "cuda"
    if on_cuda:
        torch.backends.cudnn.benchmark = True

    train_set, val_set, val_images, sampler, loader_generator, train_loader, val_loader = _build_loaders(
        cfg, tasks, on_cuda
    )

    arch = YOLOArchConfig(variant=YOLOVariant[cfg.variant.upper()])
    model = MultiTaskYOLO(num_classes=len(train_set.category_ids), arch=arch, tasks=tasks).to(device)
    if on_cuda:
        model = model.to(memory_format=torch.channels_last)
    config = YOLOConfig(arch=arch, batch_size=cfg.batch_size, learning_rate=cfg.learning_rate)
    optimizer = build_yolo_optimizer(model, config)
    ema = ModelEMA(model, decay=cfg.ema_decay) if cfg.ema_decay > 0 else None
    preprocess = ImagePreprocessor(device, channels_last=on_cuda)

    amp_context, scaler = _build_amp(on_cuda and cfg.amp)

    report_path = save_dir / "training_report.json"
    report = {"metadata": {**config_to_dict(cfg), "tasks": list(tasks), "loss_weights": weights}, "epochs": []}
    start_epoch = 0
    latest = latest_epoch_checkpoint(save_dir) if cfg.resume else None
    if latest is not None:
        start_epoch, path = latest
        report["epochs"] = _resume(path, cfg, tasks, device, model, optimizer, ema, scaler)
        logger.info(f"Resuming after epoch {start_epoch} from {path}")
        loader_generator.manual_seed(cfg.seed + EPOCH_SEED_STEP * start_epoch)
        torch.manual_seed(cfg.seed + EPOCH_SEED_STEP * start_epoch)

    steps = len(train_loader) if cfg.max_steps <= 0 else min(len(train_loader), cfg.max_steps)
    warmup_steps = cfg.warmup_epochs * steps
    person_class = train_set.category_id_to_index.get(PERSON_CATEGORY_ID, -1)
    parameters = sum(p.numel() for p in model.parameters())
    logger.info(f"Tasks {tasks}, {parameters / 1e6:.2f} M parameters, {len(train_set)} train / {val_images} val images")

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        sampler.set_epoch(epoch)
        epoch_start = time.perf_counter()
        train_losses = _train_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            ema,
            preprocess,
            amp_context,
            device,
            cfg,
            epoch,
            steps=steps,
            warmup_steps=warmup_steps,
            tasks=tasks,
            weights=weights,
            person_class=person_class,
        )
        train_seconds = time.perf_counter() - epoch_start
        number = epoch + 1
        run_ap = number % max(cfg.eval_ap_interval, 1) == 0 or number == cfg.epochs
        with ema.applied_to(model) if ema is not None else nullcontext():
            metrics = evaluate(
                model, val_loader, val_set, preprocess, amp_context, weights, device, run_ap, cfg.nms_on_cpu
            )
        _log_epoch(number, cfg.epochs, train_losses, train_seconds, metrics)
        report["epochs"].append(
            {"epoch": number, "train_losses": train_losses, "train_seconds": train_seconds, "validation": metrics}
        )
        write_training_report(report_path, report)

        if number % max(cfg.save_interval, 1) == 0 or number == cfg.epochs:
            _save_checkpoint(save_dir, number, cfg, tasks, model, optimizer, ema, scaler, report["epochs"])


def parse_args() -> YOLOMultiTaskConfig:
    parser = argparse.ArgumentParser(description="Multi-task YOLO (detection, instance segmentation, person pose)")
    help_text = {
        "tasks": 'Quoted, space or comma separated subset of det, seg, pose; "det" is required (default: det).',
        "num_workers": "Data loader workers (default: chosen from the CPU count).",
        "max_steps": "Training steps per epoch (-1: all).",
        "max_val_images": "Validate on the first N images (-1: all).",
        "eval_ap_interval": "COCO AP every N epochs and after the last (default: 5).",
        "resume": "Continue from the latest epoch checkpoint in --output-dir.",
    }
    return parse_config_args(
        parser,
        YOLOMultiTaskConfig,
        "experiments/supervised_baselines/yolo_multitask/default_yolo_multitask.yaml",
        help_text=help_text,
    )


def main() -> None:
    cfg = parse_args()
    setup_run("yolo_multitask", cfg.output_dir, cfg)
    train(cfg)


if __name__ == "__main__":
    main()
