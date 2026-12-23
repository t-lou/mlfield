"""Train DETR V2 (Deformable DETR, ``components.vit.detr_v2``) on COCO with the recipe of the paper:
AdamW 2e-4 (backbone and the sampling offset / reference point projections 2e-5), weight decay 1e-4,
gradient clipping 0.1, 50 epochs with a tenfold drop after 40. Evaluation is pycocotools COCO AP.

Run from the repository root:

    python -m experiments.supervised_baselines.detr_v2.detr_v2 --data-root ./data/kaggle/coco/coco2017/ \
        --save-dir runs/detr_v2
"""

import argparse
import contextlib
import io
import json
import math
import random
import time
from pathlib import Path

import torch
from components.utils.config import parse_args_with_yaml
from components.utils.device import get_device, resolve_num_workers
from components.utils.logger import logger
from components.utils.run import setup_run
from components.vit.detr_v2 import DetrV2, DetrV2Config, decode_detr_v2
from experiments.supervised_baselines.detr_v2.data import PAPER_SCALES, make_loaders, normalize
from experiments.supervised_baselines.detr_v2.losses import detr_v2_loss
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

_SLOW_PARAMETERS = ("reference_points", "sampling_offsets")


def build_optimizer(model, lr, lr_backbone, weight_decay, fused=False):
    groups = {"default": (lr, []), "backbone": (lr_backbone, []), "offsets": (lr * 0.1, [])}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("backbone."):
            key = "backbone"
        elif any(part in name for part in _SLOW_PARAMETERS):
            key = "offsets"
        else:
            key = "default"
        groups[key][1].append(parameter)
    return torch.optim.AdamW(
        [{"params": p, "lr": rate, "base_lr": rate} for rate, p in groups.values() if p],
        lr=lr,
        weight_decay=weight_decay,
        fused=fused,
    )


def lr_factor(epoch, step, lr_drop, warmup_steps):
    """Step schedule of the paper, with an optional linear warmup over the first ``warmup_steps``."""
    factor = 0.1 if epoch >= lr_drop else 1.0
    if step < warmup_steps:
        factor *= (step + 1) / warmup_steps
    return factor


def move_targets(targets, device):
    return [{key: value.to(device, non_blocking=True) for key, value in t.items()} for t in targets]


def save_checkpoint(state, save_dir, names):
    """Write through a temporary file: an interrupted save keeps the previous checkpoint."""
    for name in names:
        torch.save(state, save_dir / (name + ".tmp"))
        (save_dir / (name + ".tmp")).replace(save_dir / name)


@torch.no_grad()
def evaluate(model, loader, annotation_file, device, amp):
    """pycocotools COCO metrics of ``model`` on ``loader``."""
    model.eval()
    category_ids = loader.dataset.category_ids
    results, image_ids = [], []
    for images, mask, targets in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            mask = mask.to(device)
            output = model(normalize(images.to(device), mask), mask)
        for (boxes, scores, labels), target in zip(decode_detr_v2(output), targets):
            image_id = int(target["image_id"])
            image_ids.append(image_id)
            boxes = boxes * target["orig_size"].repeat(2)
            boxes[:, 2:] -= boxes[:, :2]  # xyxy -> xywh
            results.extend(
                {"image_id": image_id, "category_id": category_ids[label], "bbox": box, "score": score}
                for box, score, label in zip(boxes.tolist(), scores.tolist(), labels.tolist())
                if label < len(category_ids)  # the model may have more classes than the dataset
            )
    model.train()
    with contextlib.redirect_stdout(io.StringIO()):  # pycocotools prints its tables
        ground_truth = COCO(str(annotation_file))
        evaluator = COCOeval(ground_truth, ground_truth.loadRes(results), "bbox")
        evaluator.params.imgIds = image_ids
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    names = ("ap", "ap50", "ap75", "ap_small", "ap_medium", "ap_large")
    return {name: float(value) for name, value in zip(names, evaluator.stats)}


def train(
    data_root="./data/kaggle/coco/coco2017/",
    save_dir="detr_v2_checkpoints",
    backbone="resnet50",
    backbone_weights="imagenet",
    box_refine=True,
    two_stage=True,
    num_queries=300,
    encoder_layers=6,
    decoder_layers=6,
    num_classes=80,
    batch_size=2,
    epochs=50,
    lr_drop=40,
    learning_rate=2e-4,
    backbone_lr=None,
    weight_decay=1e-4,
    warmup_steps=0,
    grad_clip=0.1,
    augment=True,
    scales=PAPER_SCALES,
    max_size=1333,
    deformable_impl="kernels",
    use_amp=True,
    grad_checkpoint=False,
    eval_interval=1,
    num_workers=None,
    seed=42,
    max_steps=-1,
    accumulate=1,
    log_interval=50,
    group_aspect=True,
    save_interval=1000,
    resume=None,
    eval_only=False,
):
    """``epochs`` is the total of the run; ``resume`` continues a ``last.pth`` / ``epoch_*.pth`` up to it.
    ``last.pth`` is also written every ``save_interval`` optimizer steps (0: only after each epoch).

    ``backbone_lr`` defaults to a tenth of ``learning_rate`` for an ImageNet backbone (the paper) and to
    ``learning_rate`` for one trained from random weights.
    """
    if accumulate < 1:
        raise ValueError("accumulate must be at least 1")
    torch.manual_seed(seed)
    device = get_device()
    on_cuda = device.type == "cuda"
    if on_cuda:
        torch.set_float32_matmul_precision("high")
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    amp = use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported()

    checkpoint = torch.load(resume, map_location="cpu", weights_only=True) if resume else None
    if checkpoint is not None:
        config = DetrV2Config(**checkpoint["model_config"] | {"deformable_impl": deformable_impl})
    else:
        if eval_only:
            raise ValueError("eval_only needs resume=<checkpoint>")
        config = DetrV2Config(
            num_classes=num_classes,
            backbone=backbone,
            backbone_weights=backbone_weights,
            box_refine=box_refine,
            two_stage=two_stage,
            num_queries=num_queries,
            encoder_layers=encoder_layers,
            decoder_layers=decoder_layers,
            deformable_impl=deformable_impl,
        )
    model = DetrV2(config, load_pretrained=checkpoint is None)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
    model.grad_checkpoint = grad_checkpoint
    model.to(device)
    logger.info(
        "DETR V2 (%s, %s): %.1f M parameters",
        config.backbone,
        config.backbone_weights,
        sum(p.numel() for p in model.parameters()) / 1e6,
    )

    train_loader, val_loader = make_loaders(
        data_root,
        batch_size,
        resolve_num_workers(num_workers),
        seed,
        augment,
        scales,
        max_size,
        cache_dir=save_dir if group_aspect and not eval_only else None,
    )
    if len(train_loader.dataset.category_ids) > config.num_classes:
        raise ValueError(f"The dataset has {len(train_loader.dataset.category_ids)} categories, model has fewer")
    annotation_file = Path(data_root) / "annotations" / "instances_val2017.json"
    if eval_only:
        metrics = evaluate(model, val_loader, annotation_file, device, amp)
        logger.info(" ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
        return metrics

    if backbone_lr is None:
        backbone_lr = learning_rate * (0.1 if config.backbone_weights == "imagenet" else 1.0)
    optimizer = build_optimizer(model, learning_rate, backbone_lr, weight_decay, fused=on_cuda)
    start_epoch, start_step, report = 0, 0, {"epochs": []}
    report_path = save_dir / "training_report.json"
    if checkpoint is not None:
        start_epoch, start_step = checkpoint["epoch"], checkpoint.get("step", 0)
        if start_step and checkpoint["batch_size"] != batch_size:
            raise ValueError(f"A mid-epoch checkpoint needs its batch size {checkpoint['batch_size']}")
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if report_path.exists():
            history = json.loads(report_path.read_text(encoding="utf-8"))["epochs"]
            report["epochs"] = [e for e in history if e["epoch"] <= start_epoch]

    steps_per_epoch = len(train_loader) if max_steps <= 0 else min(len(train_loader), max_steps)
    if steps_per_epoch < 1:
        raise ValueError("The training set is smaller than one batch")
    if start_step >= steps_per_epoch:
        raise ValueError("The checkpoint is further into its epoch than this run's epochs are long")
    # Fresh augmentation and dropout randomness for a resumed run (the loader workers are seeded from torch)
    run_seed = seed + 100_003 * start_epoch + start_step
    torch.manual_seed(run_seed)
    random.seed(run_seed)
    model.train()
    metrics = {}
    for epoch in range(start_epoch, epochs):
        start = time.perf_counter()
        running: dict[str, torch.Tensor] = {}
        if on_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)
        data_wait, batch_end = 0.0, start
        first_step, start_step = start_step, 0  # only the first epoch of a resumed run starts inside
        train_loader.batch_sampler.set_epoch(epoch, first_step)
        for step, (images, mask, targets) in enumerate(train_loader, first_step):
            data_wait += time.perf_counter() - batch_end
            optimizer_step = epoch * math.ceil(steps_per_epoch / accumulate) + step // accumulate
            factor = lr_factor(epoch, optimizer_step, lr_drop, warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * factor
            targets = move_targets(targets, device)
            mask = mask.to(device, non_blocking=True)
            images = normalize(images.to(device, non_blocking=True), mask)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                output = model(images, mask)
            loss, parts = detr_v2_loss(output, targets)
            (loss / accumulate).backward()
            if (step + 1) % accumulate == 0 or step + 1 >= steps_per_epoch:
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                updates = (step + 1) // accumulate
                if save_interval > 0 and updates % save_interval == 0 and step + 1 < steps_per_epoch:
                    if not torch.isfinite(loss):  # keep the previous checkpoint
                        raise FloatingPointError(f"Non-finite training loss at epoch {epoch + 1}, step {step + 1}")
                    state = {
                        "epoch": epoch,  # completed epochs
                        "step": step + 1,  # batches done in the next one
                        "batch_size": batch_size,
                        "model_config": {**config.__dict__},
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                    }
                    save_checkpoint(state, save_dir, ["last.pth"])
            for key, value in {"loss": loss.detach(), **parts}.items():
                running[key] = running.get(key, 0) + value
            if log_interval > 0 and (step + 1) % log_interval == 0:
                average = float(running["loss"]) / (step + 1 - first_step)  # waits for the device
                if not math.isfinite(average):
                    raise FloatingPointError(f"Non-finite training loss at epoch {epoch + 1}, step {step + 1}")
                elapsed = time.perf_counter() - start
                logger.info(
                    "  step %d/%d | loss=%.4f | %.2f img/s | waiting for data %.0f%% | peak GPU memory %.1f GB",
                    step + 1,
                    steps_per_epoch,
                    average,
                    (step + 1 - first_step) * batch_size / elapsed,
                    100 * data_wait / elapsed,
                    torch.cuda.max_memory_allocated(device) / 1e9 if on_cuda else 0.0,
                )
            if step + 1 >= steps_per_epoch:
                break
            batch_end = time.perf_counter()

        done = steps_per_epoch - first_step
        means = {key: float(value) / done for key, value in running.items()}
        if not math.isfinite(means["loss"]):
            raise FloatingPointError(f"Non-finite training loss in epoch {epoch + 1}: {means}")
        seconds = time.perf_counter() - start  # reading the means above waited for the device
        record = {
            "epoch": epoch + 1,
            "train": means,
            "seconds": seconds,
            "images_per_second": done * batch_size / seconds,
            "data_wait_fraction": data_wait / seconds,
            "peak_gpu_memory_gb": torch.cuda.max_memory_allocated(device) / 1e9 if on_cuda else None,
        }
        logger.info(
            "Epoch %d/%d | %s | %.0fs",
            epoch + 1,
            epochs,
            " ".join(f"{k}={v:.4f}" for k, v in means.items()),
            record["seconds"],
        )

        state = {
            "epoch": epoch + 1,
            "model_config": {**config.__dict__},
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        }
        names = ["last.pth"]
        if (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            names.append(f"epoch_{epoch + 1:03d}.pth")
        save_checkpoint(state, save_dir, names)

        if eval_interval > 0 and ((epoch + 1) % eval_interval == 0 or epoch + 1 == epochs):
            metrics = evaluate(model, val_loader, annotation_file, device, amp)
            record["val"] = metrics
            logger.info("  val %s", " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
        report["epochs"].append(record)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return metrics


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default="./data/kaggle/coco/coco2017/")
    parser.add_argument("--save-dir", default="detr_v2_checkpoints")
    parser.add_argument("--backbone", choices=["resnet18", "resnet34", "resnet50", "resnet101"], default="resnet50")
    parser.add_argument("--backbone-weights", choices=["imagenet", "none"], default="imagenet")
    parser.add_argument("--box-refine", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--two-stage", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num-queries", type=int, default=300)
    parser.add_argument("--encoder-layers", type=int, default=6)
    parser.add_argument("--decoder-layers", type=int, default=6)
    parser.add_argument("--num-classes", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=50, help="Total epochs of the run")
    parser.add_argument("--lr-drop", type=int, default=40, help="Epoch after which the rates drop tenfold")
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--backbone-lr", type=float)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--grad-clip", type=float, default=0.1)
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--scales", type=int, nargs="+", default=list(PAPER_SCALES), help="Short sides")
    parser.add_argument("--max-size", type=int, default=1333, help="Long side limit")
    parser.add_argument("--deformable-impl", choices=["kernels", "torch"], default="kernels")
    parser.add_argument("--no-amp", dest="use_amp", action="store_false")
    parser.add_argument("--grad-checkpoint", action="store_true", help="Recompute layers to save memory")
    parser.add_argument("--eval-interval", type=int, default=1)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=-1, help="Limit of steps per epoch (smoke tests)")
    parser.add_argument("--accumulate", type=int, default=1, help="Batches per optimizer step")
    parser.add_argument("--log-interval", type=int, default=50, help="Batches between progress lines (0 = off)")
    parser.add_argument("--group-aspect", action=argparse.BooleanOptionalAction, default=True, help="Less padding")
    parser.add_argument("--save-interval", type=int, default=1000, help="Optimizer steps between saves (0 = off)")
    parser.add_argument("--resume", help="last.pth / epoch_*.pth of a V2 run")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate the --resume checkpoint")
    return parser


def main():
    args = parse_args_with_yaml(build_parser())
    setup_run("detr_v2", args.save_dir, args=args)
    options = vars(args)
    options.pop("path_config", None)
    train(**options)


if __name__ == "__main__":
    main()
