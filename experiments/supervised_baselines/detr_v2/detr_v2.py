"""Train DETR V2 (Deformable DETR, ``components.detection.detr_v2``) on COCO with the recipe of the paper:
AdamW 2e-4 (backbone and the sampling offset / reference point projections 2e-5), weight decay 1e-4,
gradient clipping 0.1, 50 epochs with a tenfold drop after 40. Evaluation is pycocotools COCO AP.
``--tasks det seg pose`` adds instance masks and person keypoints (their gradients are clipped per head).

Run from the repository root:

    python experiments/supervised_baselines/detr_v2/detr_v2.py --data-root ./data/kaggle/coco/coco2017/ \
        --output-dir runs/detr_v2
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # project root -> `components`

import argparse
import contextlib
import io
import json
import math
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from components.detection.detr_train_config import DetrV2TrainConfig
from components.detection.detr_v2 import DetrV2, DetrV2Config, decode_detr_v2
from components.utils.config import parse_config_args
from components.utils.device import get_device, resolve_num_workers
from components.utils.logger import logger
from components.utils.run import setup_run
from experiments.supervised_baselines.detr_v2.data import PAPER_SCALES, make_loaders, normalize
from experiments.supervised_baselines.detr_v2.losses import detr_v2_loss
from pycocotools import mask as mask_utils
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


def encode_masks(logits, size, orig_size, chunk=20):
    """COCO RLEs at the original size from stride 4 logits (n, h4, w4) of the padded batch.

    ``size`` is the (height, width) of the network input without padding, ``orig_size`` that of the file.
    """
    height, width = size
    logits = logits[:, : (height + 3) // 4, : (width + 3) // 4]
    rles = []
    for start in range(0, len(logits), chunk):
        part = logits[start : start + chunk, None]
        scale = (part.shape[-2] * 4, part.shape[-1] * 4)
        part = F.interpolate(part, size=scale, mode="bilinear", align_corners=False)[..., :height, :width]
        part = F.interpolate(part, size=orig_size, mode="bilinear", align_corners=False)[:, 0]
        binary = (part > 0).permute(1, 2, 0).to(torch.uint8).cpu().numpy()
        rles.extend(mask_utils.encode(np.asfortranarray(binary)))
    return rles


def coco_stats(ground_truth_file, results, image_ids, iou_type):
    """The pycocotools summary numbers; zeros without any prediction."""
    if not results:
        return [0.0] * 12
    with contextlib.redirect_stdout(io.StringIO()):  # pycocotools prints its tables
        ground_truth = COCO(str(ground_truth_file))
        evaluator = COCOeval(ground_truth, ground_truth.loadRes(results), iou_type)
        evaluator.params.imgIds = image_ids
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return evaluator.stats


@torch.no_grad()
def evaluate(model, loader, annotation_file, device, amp):
    """pycocotools COCO metrics of ``model`` on ``loader``: box AP, plus "segm_*" and "kpt_*" for a model
    that predicts masks / keypoints."""
    model.eval()
    category_ids = loader.dataset.category_ids
    person = category_ids.index(1) if 1 in category_ids else None
    results, image_ids = [], []
    segmentations, poses = [], []
    has_masks = has_keypoints = False
    for images, mask, targets in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            mask = mask.to(device)
            output = model(normalize(images.to(device), mask), mask)
        has_masks, has_keypoints = "mask_embed" in output, "keypoints" in output
        detections = decode_detr_v2(output, return_queries=True)
        for i, ((boxes, scores, labels, queries), target) in enumerate(zip(detections, targets)):
            image_id = int(target["image_id"])
            image_ids.append(image_id)
            boxes = boxes * target["orig_size"].repeat(2)
            boxes[:, 2:] -= boxes[:, :2]  # xyxy -> xywh
            known = labels < len(category_ids)  # the model may have more classes than the dataset
            entries = [
                {"image_id": image_id, "category_id": category_ids[label], "score": score}
                for score, label in zip(scores[known].tolist(), labels[known].tolist())
            ]
            results.extend({**entry, "bbox": box} for entry, box in zip(entries, boxes[known].tolist()))
            queries = queries[known].to(device)
            if has_masks:
                logits = (
                    torch.einsum(
                        "qd,dhw->qhw", output["mask_embed"][-1, i, queries].float(), output["pixel_embed"][i].float()
                    )
                    + output["mask_bias"].float()
                )
                size = (int((~mask[i, :, 0]).sum()), int((~mask[i, 0]).sum()))
                orig_width, orig_height = target["orig_size"].tolist()
                rles = encode_masks(logits, size, (orig_height, orig_width))
                segmentations.extend({**entry, "segmentation": rle} for entry, rle in zip(entries, rles))
            if has_keypoints and person is not None:
                # the 20 best persons (what COCO scores), not those that made the all-class top 100
                score = output["logits"][-1, i, :, person].float().sigmoid()
                if "keypoint_queries" in output:  # the decoder's candidates, best person first
                    best = output["keypoint_queries"][i][:20]
                    points = output["keypoints"][-1, i, : len(best)].float().cpu()
                    score = score[best]
                else:
                    score, best = score.topk(min(20, len(score)))
                    points = output["keypoints"][-1, i, best].float().cpu()
                points[..., :2] *= target["orig_size"]
                points[..., 2] = points[..., 2].sigmoid()
                poses.extend(
                    {"image_id": image_id, "category_id": 1, "score": value, "keypoints": point}
                    for value, point in zip(score.tolist(), points.flatten(1).tolist())
                )
    model.train()
    names = ("ap", "ap50", "ap75", "ap_small", "ap_medium", "ap_large")
    stats = coco_stats(annotation_file, results, image_ids, "bbox")
    metrics = {name: float(value) for name, value in zip(names, stats)}
    if has_masks:
        stats = coco_stats(annotation_file, segmentations, image_ids, "segm")
        metrics.update(segm_ap=float(stats[0]), segm_ap50=float(stats[1]))
    if has_keypoints:
        keypoint_file = Path(annotation_file).with_name(
            Path(annotation_file).name.replace("instances", "person_keypoints")
        )
        stats = coco_stats(keypoint_file, poses, image_ids, "keypoints")
        metrics.update(kpt_ap=float(stats[0]), kpt_ap50=float(stats[1]))
    return metrics


def _model_config(checkpoint: dict | None, eval_only: bool, **settings) -> DetrV2Config:
    """The checkpoint's model config (with this run's deformable implementation), or one from ``settings``."""
    if checkpoint is not None:
        return DetrV2Config(**checkpoint["model_config"] | {"deformable_impl": settings["deformable_impl"]})
    if eval_only:
        raise ValueError("eval_only needs resume=<checkpoint>")
    return DetrV2Config(**settings)


def _build_model(config: DetrV2Config, checkpoint: dict | None, grad_checkpoint: bool, device) -> DetrV2:
    model = DetrV2(config, load_pretrained=checkpoint is None)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
    model.grad_checkpoint = grad_checkpoint
    model.to(device)
    logger.info(
        "DETR V2 (%s, %s, %s): %.1f M parameters",
        "+".join(config.tasks),
        config.backbone,
        config.backbone_weights,
        sum(p.numel() for p in model.parameters()) / 1e6,
    )
    return model


def _person_class(config: DetrV2Config, category_ids: list[int]) -> int:
    """Check the dataset's categories against the model; returns the person class index (0 without pose)."""
    if len(category_ids) > config.num_classes:
        raise ValueError(f"The dataset has {len(category_ids)} categories, model has fewer")
    if "pose" not in config.tasks:
        return 0
    if 1 not in category_ids:
        raise ValueError("The pose task needs the COCO person category (id 1)")
    return category_ids.index(1)


def _resume_progress(checkpoint: dict | None, optimizer, batch_size: int, report_path: Path):
    """(first epoch, batches already done in it, training report) and the optimizer state of a checkpoint."""
    report = {"epochs": []}
    if checkpoint is None:
        return 0, 0, report
    start_epoch, start_step = checkpoint["epoch"], checkpoint.get("step", 0)
    if start_step and checkpoint["batch_size"] != batch_size:
        raise ValueError(f"A mid-epoch checkpoint needs its batch size {checkpoint['batch_size']}")
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if report_path.exists():
        history = json.loads(report_path.read_text(encoding="utf-8"))["epochs"]
        report["epochs"] = [e for e in history if e["epoch"] <= start_epoch]
    return start_epoch, start_step, report


def _checkpoint_state(config: DetrV2Config, model, optimizer, epoch: int, **progress) -> dict:
    """``epoch`` counts completed epochs; a mid-epoch checkpoint adds ``step`` and ``batch_size``."""
    return {
        "epoch": epoch,
        **progress,
        "model_config": {**config.__dict__},
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }


@dataclass
class _EpochRun:
    """What stays the same for every training epoch of a run."""

    model: DetrV2
    loader: object
    optimizer: torch.optim.Optimizer
    config: DetrV2Config
    device: torch.device
    amp: bool
    save_dir: Path
    batch_size: int
    steps_per_epoch: int
    person_class: int
    lr_drop: int
    warmup_steps: int
    grad_clip: float
    accumulate: int
    log_interval: int
    save_interval: int
    mask_weight: float
    keypoint_weight: float


def _forward_backward(run: _EpochRun, images, mask, targets):
    """(loss, its parts) of one batch, with the gradients accumulated."""
    targets = move_targets(targets, run.device)
    mask = mask.to(run.device, non_blocking=True)
    images = normalize(images.to(run.device, non_blocking=True), mask)
    with torch.autocast(run.device.type, dtype=torch.bfloat16, enabled=run.amp):
        output = run.model(images, mask)
    loss, parts = detr_v2_loss(output, targets, run.person_class, run.mask_weight, run.keypoint_weight)
    (loss / run.accumulate).backward()
    return loss, parts


def _optimizer_step(run: _EpochRun, epoch: int, step: int, loss: torch.Tensor) -> None:
    """Clip, step, and save the periodic mid-epoch checkpoint."""
    if run.grad_clip > 0:
        for parameters in run.model.task_parameters():
            torch.nn.utils.clip_grad_norm_(parameters, run.grad_clip)
    run.optimizer.step()
    run.optimizer.zero_grad(set_to_none=True)
    updates = (step + 1) // run.accumulate
    if run.save_interval > 0 and updates % run.save_interval == 0 and step + 1 < run.steps_per_epoch:
        if not torch.isfinite(loss):  # keep the previous checkpoint
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch + 1}, step {step + 1}")
        state = _checkpoint_state(
            run.config, run.model, run.optimizer, epoch=epoch, step=step + 1, batch_size=run.batch_size
        )
        save_checkpoint(state, run.save_dir, ["last.pth"])


def _log_step(run: _EpochRun, epoch: int, step: int, first_step: int, running, start: float, data_wait: float):
    average = float(running["loss"]) / (step + 1 - first_step)  # waits for the device
    if not math.isfinite(average):
        raise FloatingPointError(f"Non-finite training loss at epoch {epoch + 1}, step {step + 1}")
    elapsed = time.perf_counter() - start
    logger.info(
        "  step %d/%d | loss=%.4f | %.2f img/s | waiting for data %.0f%% | peak GPU memory %.1f GB",
        step + 1,
        run.steps_per_epoch,
        average,
        (step + 1 - first_step) * run.batch_size / elapsed,
        100 * data_wait / elapsed,
        torch.cuda.max_memory_allocated(run.device) / 1e9 if run.device.type == "cuda" else 0.0,
    )


def _train_epoch(run: _EpochRun, epoch: int, first_step: int) -> dict:
    """Train from batch ``first_step`` of the epoch; returns the epoch's report record."""
    on_cuda = run.device.type == "cuda"
    start = time.perf_counter()
    running: dict[str, torch.Tensor] = {}
    if on_cuda:
        torch.cuda.reset_peak_memory_stats(run.device)
    run.optimizer.zero_grad(set_to_none=True)
    data_wait, batch_end = 0.0, start
    run.loader.batch_sampler.set_epoch(epoch, first_step)
    for step, (images, mask, targets) in enumerate(run.loader, first_step):
        data_wait += time.perf_counter() - batch_end
        optimizer_step = epoch * math.ceil(run.steps_per_epoch / run.accumulate) + step // run.accumulate
        factor = lr_factor(epoch, optimizer_step, run.lr_drop, run.warmup_steps)
        for group in run.optimizer.param_groups:
            group["lr"] = group["base_lr"] * factor
        loss, parts = _forward_backward(run, images, mask, targets)
        if (step + 1) % run.accumulate == 0 or step + 1 >= run.steps_per_epoch:
            _optimizer_step(run, epoch, step, loss)
        for key, value in {"loss": loss.detach(), **parts}.items():
            running[key] = running.get(key, 0) + value
        if run.log_interval > 0 and (step + 1) % run.log_interval == 0:
            _log_step(run, epoch, step, first_step, running, start, data_wait)
        if step + 1 >= run.steps_per_epoch:
            break
        batch_end = time.perf_counter()

    done = run.steps_per_epoch - first_step
    means = {key: float(value) / done for key, value in running.items()}
    if not math.isfinite(means["loss"]):
        raise FloatingPointError(f"Non-finite training loss in epoch {epoch + 1}: {means}")
    seconds = time.perf_counter() - start  # reading the means above waited for the device
    return {
        "epoch": epoch + 1,
        "train": means,
        "seconds": seconds,
        "images_per_second": done * run.batch_size / seconds,
        "data_wait_fraction": data_wait / seconds,
        "peak_gpu_memory_gb": torch.cuda.max_memory_allocated(run.device) / 1e9 if on_cuda else None,
    }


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
    tasks=("det",),
    pose_head="decoder",
    mask_weight=1.0,
    keypoint_weight=1.0,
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
    config = _model_config(
        checkpoint,
        eval_only,
        num_classes=num_classes,
        backbone=backbone,
        backbone_weights=backbone_weights,
        box_refine=box_refine,
        two_stage=two_stage,
        num_queries=num_queries,
        encoder_layers=encoder_layers,
        decoder_layers=decoder_layers,
        deformable_impl=deformable_impl,
        tasks=tuple(tasks),
        pose_head=pose_head,
    )
    model = _build_model(config, checkpoint, grad_checkpoint, device)

    train_loader, val_loader = make_loaders(
        data_root,
        batch_size,
        resolve_num_workers(num_workers),
        seed,
        augment,
        scales,
        max_size,
        cache_dir=save_dir if group_aspect and not eval_only else None,
        tasks=() if eval_only else config.tasks,
    )
    person_class = _person_class(config, train_loader.dataset.category_ids)
    annotation_file = Path(data_root) / "annotations" / "instances_val2017.json"
    if eval_only:
        metrics = evaluate(model, val_loader, annotation_file, device, amp)
        logger.info(" ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
        return metrics

    if backbone_lr is None:
        backbone_lr = learning_rate * (0.1 if config.backbone_weights == "imagenet" else 1.0)
    optimizer = build_optimizer(model, learning_rate, backbone_lr, weight_decay, fused=on_cuda)
    report_path = save_dir / "training_report.json"
    start_epoch, start_step, report = _resume_progress(checkpoint, optimizer, batch_size, report_path)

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
    run = _EpochRun(
        model=model,
        loader=train_loader,
        optimizer=optimizer,
        config=config,
        device=device,
        amp=amp,
        save_dir=save_dir,
        batch_size=batch_size,
        steps_per_epoch=steps_per_epoch,
        person_class=person_class,
        lr_drop=lr_drop,
        warmup_steps=warmup_steps,
        grad_clip=grad_clip,
        accumulate=accumulate,
        log_interval=log_interval,
        save_interval=save_interval,
        mask_weight=mask_weight,
        keypoint_weight=keypoint_weight,
    )
    for epoch in range(start_epoch, epochs):
        first_step, start_step = start_step, 0  # only the first epoch of a resumed run starts inside
        record = _train_epoch(run, epoch, first_step)
        logger.info(
            "Epoch %d/%d | %s | %.0fs",
            epoch + 1,
            epochs,
            " ".join(f"{k}={v:.4f}" for k, v in record["train"].items()),
            record["seconds"],
        )

        state = _checkpoint_state(config, model, optimizer, epoch=epoch + 1)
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


def parse_args() -> DetrV2TrainConfig:
    parser = argparse.ArgumentParser(description="Deformable DETR (V2) on COCO")
    help_text = {
        "epochs": "Total epochs of the run",
        "lr_drop": "Epoch after which the rates drop tenfold",
        "backbone_lr": "Default: a tenth of learning_rate with ImageNet weights",
        "max_size": "Long side limit",
        "grad_checkpoint": "Recompute layers to save memory",
        "max_steps": "Limit of steps per epoch (smoke tests)",
        "accumulate": "Batches per optimizer step",
        "log_interval": "Batches between progress lines (0 = off)",
        "group_aspect": "Group images of similar aspect ratio (less padding)",
        "save_interval": "Optimizer steps between saves (0 = off)",
        "tasks": 'Quoted, space or comma separated subset of det, seg, pose, e.g. "det seg pose"',
        "pose_head": "decoder or query, see the README",
        "mask_weight": "Factor on the mask losses",
        "keypoint_weight": "Factor on the keypoint losses",
        "resume": "last.pth / epoch_*.pth of a V2 run",
        "eval_only": "Evaluate the --resume checkpoint",
    }
    return parse_config_args(
        parser,
        DetrV2TrainConfig,
        "experiments/supervised_baselines/detr_v2/default_detr_v2.yaml",
        help_text=help_text,
    )


def main():
    cfg = parse_args()
    setup_run("detr_v2", cfg.output_dir, cfg)
    options = {
        **vars(cfg),
        "save_dir": cfg.output_dir,
        "use_amp": cfg.amp,
        "tasks": cfg.tasks.replace(",", " ").split(),
    }
    del options["output_dir"], options["amp"]
    train(**options)


if __name__ == "__main__":
    main()
