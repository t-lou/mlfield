"""Train YOLOv8 for detection, optionally together with instance segmentation and person pose.

    python -m experiments.supervised_baselines.yolo_multitask.multitask --tasks det seg pose --save-dir runs/mt_all

Run one training per task set with the same seed and compare the reports: the detector's initial weights, the
data order and the detection loss are the same for every task set. No augmentation yet.
"""

import argparse
import math
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset, default_collate

from components.cnn.yolo import YOLOArchConfig, YOLOVariant
from components.cnn.yolo_multitask import MASK_STRIDE, TASKS, MultiTaskYOLO, normalize_tasks
from components.dataset.coco_like_detection_dataset import COCOLikeDetectionDataset
from components.utils.config import parse_args_with_yaml
from components.utils.device import get_device, resolve_num_workers
from components.utils.logger import logger
from components.utils.run import setup_run
from experiments.supervised_baselines.training_utils import (
    epoch_checkpoint_path,
    latest_epoch_checkpoint,
    refuse_to_overwrite,
)
from experiments.supervised_baselines.yolo.yolo import (
    ModelEMA,
    YOLOConfig,
    _build_optimizer,
    _ImagePreprocessor,
    _write_training_report,
)
from experiments.supervised_baselines.yolo_multitask.evaluation import coco_ap, coco_results
from experiments.supervised_baselines.yolo_multitask.losses import multitask_loss

PERSON_CATEGORY_ID = 1
LOSS_WEIGHTS = {"mask": 7.5, "kpt": 12.0, "kpt_vis": 1.0}  # YOLOv8 gains for seg / pose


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


def train(args: argparse.Namespace) -> None:
    tasks = normalize_tasks(args.tasks)
    if args.image_size % 32:
        raise ValueError("--image-size must be a multiple of 32")
    weights = {
        "det": 1.0,
        "mask": args.mask_weight,
        "kpt": args.kpt_weight,
        "kpt_vis": args.kpt_vis_weight,
    }
    save_dir = Path(args.save_dir)
    if not args.resume:
        refuse_to_overwrite(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    device = get_device()
    on_cuda = device.type == "cuda"
    if on_cuda:
        torch.backends.cudnn.benchmark = True
    num_workers = resolve_num_workers(args.num_workers)

    train_set = build_dataset(args.data_root, "train", args.image_size, tasks)
    val_set = build_dataset(args.data_root, "val", args.image_size, tasks)
    val_images = len(val_set) if args.max_val_images <= 0 else min(args.max_val_images, len(val_set))
    loader_args = {
        "batch_size": args.batch_size,
        "num_workers": num_workers,
        "collate_fn": collate_multitask,
        "pin_memory": on_cuda,
        "persistent_workers": num_workers > 0,
    }
    train_loader = DataLoader(
        train_set, shuffle=True, drop_last=True, generator=torch.Generator().manual_seed(args.seed), **loader_args
    )
    val_loader = DataLoader(Subset(val_set, range(val_images)), shuffle=False, **loader_args)
    if len(train_loader) == 0:
        raise ValueError("The training set is smaller than one batch")

    arch = YOLOArchConfig(variant=YOLOVariant[args.variant.upper()])
    model = MultiTaskYOLO(num_classes=len(train_set.category_ids), arch=arch, tasks=tasks).to(device)
    if on_cuda:
        model = model.to(memory_format=torch.channels_last)
    config = YOLOConfig(arch=arch, batch_size=args.batch_size, learning_rate=args.learning_rate)
    optimizer = _build_optimizer(model, config)
    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None
    preprocess = _ImagePreprocessor(device, channels_last=on_cuda)

    scaler, amp_context = None, nullcontext()
    if on_cuda and not args.disable_amp:
        if torch.cuda.is_bf16_supported():
            amp_context = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        else:
            amp_context = torch.autocast(device_type="cuda", dtype=torch.float16)
            scaler = torch.amp.GradScaler("cuda")

    report_path = save_dir / "training_report.json"
    settings = {k: v for k, v in vars(args).items() if k != "path_config"}  # a Path, not JSON serializable
    report = {"metadata": {**settings, "tasks": list(tasks), "loss_weights": weights}, "epochs": []}
    start_epoch = 0
    latest = latest_epoch_checkpoint(save_dir) if args.resume else None
    if latest is not None:
        start_epoch, path = latest
        checkpoint = torch.load(path, map_location=device)
        if tuple(checkpoint["tasks"]) != tasks or checkpoint["variant"] != args.variant:
            raise ValueError(f"{path} was trained with tasks={checkpoint['tasks']}, variant={checkpoint['variant']}")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if ema is not None and "ema_state_dict" in checkpoint:
            ema.load_state_dict(checkpoint["ema_state_dict"])
            ema.updates = checkpoint["ema_updates"]
        if scaler is not None and "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        report["epochs"] = checkpoint["report_epochs"]
        logger.info(f"Resuming after epoch {start_epoch} from {path}")

    steps = len(train_loader) if args.max_steps <= 0 else min(len(train_loader), args.max_steps)
    warmup_steps = args.warmup_epochs * steps
    person_class = train_set.category_id_to_index.get(PERSON_CATEGORY_ID, -1)
    parameters = sum(p.numel() for p in model.parameters())
    logger.info(f"Tasks {tasks}, {parameters / 1e6:.2f} M parameters, {len(train_set)} train / {val_images} val images")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        sums: dict[str, torch.Tensor] = {}
        epoch_start = time.perf_counter()
        for step, (images, targets, _) in enumerate(train_loader):
            if step >= steps:
                break
            lr = 0.5 * args.learning_rate * (1.0 + math.cos(math.pi * epoch / args.epochs))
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
            loss = total_loss(losses, weights)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()
            if args.grad_clip > 0:
                # separately, so that the size of an extra head's gradient does not rescale the detector's
                for group in model.task_parameters():
                    torch.nn.utils.clip_grad_norm_(group, args.grad_clip)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            if ema is not None:
                ema.update(model)
            for name, value in losses.items():
                sums[name] = sums.get(name, 0) + value.detach()

        train_losses = {name: float(value) / steps for name, value in sums.items()}
        train_seconds = time.perf_counter() - epoch_start
        number = epoch + 1
        run_ap = number % max(args.eval_ap_interval, 1) == 0 or number == args.epochs
        with ema.applied_to(model) if ema is not None else nullcontext():
            metrics = evaluate(
                model, val_loader, val_set, preprocess, amp_context, weights, device, run_ap, args.nms_on_cpu
            )
        ap_text = " | ".join(
            f"{key} AP={metrics[key]['ap']:.4f} AP50={metrics[key]['ap50']:.4f}"
            for key in ("bbox", "segm", "keypoints")
            if key in metrics
        )
        terms = ", ".join(f"{name}={value:.3f}" for name, value in train_losses.items())
        logger.info(
            f"Epoch {number}/{args.epochs} | train ({terms}) | val_loss={metrics['loss']:.3f} | "
            f"{train_seconds:.0f}s {ap_text}"
        )
        report["epochs"].append(
            {"epoch": number, "train_losses": train_losses, "train_seconds": train_seconds, "validation": metrics}
        )
        _write_training_report(report_path, report)

        if number % max(args.save_interval, 1) == 0 or number == args.epochs:
            checkpoint = {
                "epoch": number,
                "tasks": list(tasks),
                "variant": args.variant,
                "num_classes": model.num_classes,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "report_epochs": report["epochs"],
            }
            if ema is not None:
                checkpoint.update({"ema_state_dict": ema.state_dict(), "ema_updates": ema.updates})
            if scaler is not None:
                checkpoint["scaler_state_dict"] = scaler.state_dict()
            path = epoch_checkpoint_path(save_dir, number)
            tmp_path = path.with_name(path.name + ".tmp")
            torch.save(checkpoint, tmp_path)
            tmp_path.replace(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multi-task YOLO (detection, instance segmentation, person pose)")
    parser.add_argument("--data-root", default="./data/kaggle/coco/coco2017")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=["det"], help="det is required")
    parser.add_argument("--variant", choices=["s", "m", "l", "xl"], default="s")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-2)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--mask-weight", type=float, default=LOSS_WEIGHTS["mask"])
    parser.add_argument("--kpt-weight", type=float, default=LOSS_WEIGHTS["kpt"])
    parser.add_argument("--kpt-vis-weight", type=float, default=LOSS_WEIGHTS["kpt_vis"])
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument("--ema-decay", type=float, default=0.9999)
    parser.add_argument("--disable-amp", action="store_true")
    parser.add_argument("--nms-on-cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=-1, help="Training steps per epoch (-1: all)")
    parser.add_argument("--max-val-images", type=int, default=-1, help="Validate on the first N images (-1: all)")
    parser.add_argument("--eval-ap-interval", type=int, default=5, help="COCO AP every N epochs and after the last")
    parser.add_argument("--save-interval", type=int, default=10)
    parser.add_argument("--save-dir", default="yolo_multitask_checkpoints")
    parser.add_argument("--resume", action="store_true")
    return parser


def main():
    args = parse_args_with_yaml(build_parser())
    setup_run("yolo_multitask", args.save_dir, args=args)
    train(args)


if __name__ == "__main__":
    main()
