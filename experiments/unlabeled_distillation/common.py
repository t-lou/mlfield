"""Training utilities shared by the ViT and the CNN distillation branch."""

import json
import math
import os
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from components.utils.device import get_device
from components.utils.logger import logger
from torch.utils.data import DataLoader, DistributedSampler

from .data import normalize_on_device

NO_DECAY_SUFFIXES = ("pos_embed", "cls_token", "dist_token", "mask_token")


@dataclass
class DistContext:
    enabled: bool
    rank: int
    world_size: int
    local_rank: int
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def setup_distributed() -> DistContext:
    """torchrun-aware setup. The device is chosen by LOCAL_RANK (the old code used the global rank)."""
    enabled = dist.is_available() and "RANK" in os.environ
    local_rank = int(os.environ.get("LOCAL_RANK", 0)) if enabled else 0
    if torch.cuda.is_available():
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    else:
        device = get_device()
    if enabled:
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
        return DistContext(True, dist.get_rank(), dist.get_world_size(), local_rank, device)
    return DistContext(False, 0, 1, 0, device)


def run_rank0_first(ctx: DistContext, fn):
    """Run ``fn`` on rank 0 first, then on the others (e.g. one torch.hub download instead of N parallel ones)."""
    if ctx.enabled and not ctx.is_main:
        dist.barrier()
    result = fn()
    if ctx.enabled and ctx.is_main:
        dist.barrier()
    return result


def enable_fast_math() -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True  # fixed input shapes
    torch.set_float32_matmul_precision("high")


# --------------------------------------------------------------------------- schedule / optimizer
def lr_at(step: int, total_steps: int, warmup_steps: int, peak: float, floor: float) -> float:
    """Linear warm-up, then cosine decay to ``floor`` (evaluated per optimizer step)."""
    if warmup_steps > 0 and step < warmup_steps:
        return peak * (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return floor + (peak - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def param_groups(module: nn.Module, weight_decay: float) -> list[dict]:
    """No weight decay for biases, norm weights, position embedding and the (cls / mask) tokens."""
    decay, no_decay = [], []
    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        (no_decay if param.ndim <= 1 or name.endswith(NO_DECAY_SUFFIXES) else decay).append(param)
    groups = [{"params": decay, "weight_decay": weight_decay}]
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def build_optimizer(module: nn.Module, lr: float, weight_decay: float, device: torch.device) -> torch.optim.AdamW:
    kwargs = {"fused": True} if device.type == "cuda" else {}
    return torch.optim.AdamW(param_groups(module, weight_decay), lr=lr, betas=(0.9, 0.999), **kwargs)


def make_autocast(device: torch.device, amp: str):
    """(autocast context, GradScaler or None). bf16 needs no scaler."""
    if device.type == "cuda" and amp == "fp16":
        return torch.autocast("cuda", dtype=torch.float16), torch.amp.GradScaler("cuda")
    if device.type == "cuda" and amp == "bf16":
        return torch.autocast("cuda", dtype=torch.bfloat16), None
    return nullcontext(), None


# --------------------------------------------------------------------------- data loading
def build_loader(dataset, batch_size: int, num_workers: int, ctx: DistContext, *, train: bool, seed: int):
    sampler = None
    if ctx.enabled:
        sampler = DistributedSampler(dataset, shuffle=train, drop_last=train, seed=seed)
    kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": train and sampler is None,
        "sampler": sampler,
        "num_workers": num_workers,
        "pin_memory": ctx.device.type == "cuda",
        "drop_last": train,
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = 4 if train else 2
        kwargs["persistent_workers"] = train
    return DataLoader(**kwargs), sampler


# --------------------------------------------------------------------------- metrics
class MeanMeter:
    """Running means of scalar tensors that stay on the GPU until ``compute`` (one sync, all-reduced over ranks)."""

    def __init__(self, ctx: DistContext):
        self.ctx = ctx
        self.reset()

    def reset(self) -> None:
        self.sums: dict[str, torch.Tensor] = {}
        self.count = torch.zeros((), device=self.ctx.device)

    def update(self, values: dict[str, torch.Tensor], n: float = 1.0) -> None:
        for key, value in values.items():
            value = value.detach().float() * n
            self.sums[key] = self.sums[key] + value if key in self.sums else value
        self.count += n

    def compute(self) -> dict[str, float]:
        keys = sorted(self.sums)
        if not keys:
            return {}
        stacked = torch.stack([self.sums[k] for k in keys] + [self.count])
        if self.ctx.enabled:
            dist.all_reduce(stacked)
        stacked = stacked.cpu()
        count = max(float(stacked[-1]), 1e-12)
        return {k: float(stacked[i]) / count for i, k in enumerate(keys)}


class Throughput:
    """Images per second and the share of the wall time the training loop waited for the data loader."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.start = time.perf_counter()
        self.images = 0
        self.data_wait = 0.0

    def stats(self, world_size: int) -> str:
        elapsed = max(time.perf_counter() - self.start, 1e-9)
        return f"{self.images * world_size / elapsed:.0f} img/s, data-wait {100 * self.data_wait / elapsed:.0f}%"


# --------------------------------------------------------------------------- checkpoints
def save_atomic(payload: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


# --------------------------------------------------------------------------- generic training loop
DEFAULT_ORDER = ("loss", "token", "feature", "patch", "p3", "p4", "p5", "cos_cls", "cos_feat", "cos_patch")


def format_metrics(metrics: dict[str, float]) -> str:
    keys = [k for k in DEFAULT_ORDER if k in metrics] + sorted(k for k in metrics if k not in DEFAULT_ORDER)
    return " ".join(f"{k}={metrics[k]:.4f}" for k in keys)


def _unpack(batch, device: torch.device):
    images, masks = batch if isinstance(batch, (list, tuple)) else (batch, None)
    return normalize_on_device(images, device), None if masks is None else masks.to(device, non_blocking=True)


@torch.no_grad()
def evaluate(model: nn.Module, loss_fn, loader, ctx: DistContext, autocast) -> dict[str, float]:
    model.eval()
    meter = MeanMeter(ctx)
    for batch in loader:
        images, masks = _unpack(batch, ctx.device)
        with autocast:
            losses = loss_fn(model, images, masks)
        meter.update(losses, n=images.shape[0])
    model.train()
    return meter.compute()


def _optimizer_update(optimizer: torch.optim.Optimizer, scaler, params: list, lr: float, clip_grad: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr
    if scaler is not None:
        scaler.unscale_(optimizer)
    if clip_grad > 0:
        torch.nn.utils.clip_grad_norm_(params, clip_grad)
    if scaler is not None:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def _log_window(ctx: DistContext, window, speed, prefix: str) -> None:
    values = window.compute()  # every rank reaches this together (deterministic step counter)
    if ctx.is_main:
        logger.info(f"{prefix} {format_metrics(values)} [{speed.stats(ctx.world_size)}]")
    window.reset()
    speed.reset()


def _write_epoch(cfg, epoch: int, model, optimizer, scaler, output_dir: Path, export_fn, train_metrics, val_metrics):
    """Log one epoch and write its checkpoints, the exported weights and the metrics line."""
    line = f"epoch {epoch} train: {format_metrics(train_metrics)}"
    if val_metrics:
        line += f" | held-out: {format_metrics(val_metrics)}"
    logger.info(line)
    payload = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "config": asdict(cfg),
    }
    save_atomic(payload, output_dir / "last.pt")
    if (epoch + 1) % cfg.save_every == 0 or epoch + 1 == cfg.num_epochs:
        save_atomic(payload, output_dir / f"epoch_{epoch:03d}.pt")
    export_fn(output_dir / "student.pt", epoch)
    with (output_dir / "metrics.jsonl").open("a") as f:
        f.write(json.dumps({"epoch": epoch, "train": train_metrics, "val": val_metrics}) + "\n")


def _train_epoch(
    cfg,
    ctx: DistContext,
    ddp: nn.Module,
    loss_fn,
    loader,
    optimizer: torch.optim.Optimizer,
    scaler,
    autocast,
    params: list,
    meter,
    window,
    speed,
    *,
    epoch: int,
    steps_per_epoch: int,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
) -> None:
    accum = cfg.grad_accum_steps
    meter.reset()
    optimizer.zero_grad(set_to_none=True)
    end = time.perf_counter()

    for i, batch in enumerate(loader):
        speed.data_wait += time.perf_counter() - end
        if i // accum >= steps_per_epoch:
            break  # trailing incomplete accumulation window
        images, masks = _unpack(batch, ctx.device)
        step = epoch * steps_per_epoch + i // accum
        is_update = (i + 1) % accum == 0

        sync = nullcontext() if (is_update or not ctx.enabled) else ddp.no_sync()
        with sync:
            with autocast:
                losses = loss_fn(ddp, images, masks)
            loss = losses["loss"] / accum
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

        if is_update:
            lr = lr_at(step, total_steps, warmup_steps, peak_lr, cfg.min_lr)
            _optimizer_update(optimizer, scaler, params, lr, cfg.clip_grad)

        meter.update(losses)
        window.update(losses)
        speed.images += images.shape[0]
        if is_update and (step + 1) % cfg.log_every == 0:
            _log_window(ctx, window, speed, f"epoch {epoch} step {step + 1}/{total_steps} lr {lr:.2e}")
        end = time.perf_counter()


def fit(
    *,
    cfg,
    ctx: DistContext,
    model: nn.Module,
    loss_fn,
    loader,
    sampler,
    val_loader,
    optimizer: torch.optim.Optimizer,
    scaler,
    autocast,
    peak_lr: float,
    steps_per_epoch: int,
    start_epoch: int,
    output_dir: Path,
    export_fn,
) -> None:
    """Epoch loop shared by both branches.

    ``loss_fn(module, images, masks) -> dict`` must contain ``"loss"``; it computes the (frozen) teacher targets and
    calls ``module`` - the DDP wrapper while training, the plain model for validation - so gradients are synchronised
    through ``DistributedDataParallel.forward`` (calling ``ddp.module`` directly would skip that).
    ``export_fn(path, epoch)`` writes the weights that are handed to the next stage.
    """
    ddp = (
        torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[ctx.local_rank] if ctx.device.type == "cuda" else None
        )
        if ctx.enabled
        else model
    )
    total_steps = steps_per_epoch * cfg.num_epochs
    warmup_steps = steps_per_epoch * cfg.warmup_epochs
    params = [p for p in model.parameters() if p.requires_grad]
    meter, window, speed = MeanMeter(ctx), MeanMeter(ctx), Throughput()
    model.train()

    for epoch in range(start_epoch, cfg.num_epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        _train_epoch(
            cfg,
            ctx,
            ddp,
            loss_fn,
            loader,
            optimizer,
            scaler,
            autocast,
            params,
            meter,
            window,
            speed,
            epoch=epoch,
            steps_per_epoch=steps_per_epoch,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            peak_lr=peak_lr,
        )

        train_metrics = meter.compute()
        val_metrics = {}
        if val_loader is not None and ((epoch + 1) % cfg.val_every == 0 or epoch + 1 == cfg.num_epochs):
            val_metrics = evaluate(model, loss_fn, val_loader, ctx, autocast)

        if ctx.is_main:
            _write_epoch(cfg, epoch, model, optimizer, scaler, output_dir, export_fn, train_metrics, val_metrics)

    if ctx.is_main:
        (output_dir / "latest.json").write_text(
            json.dumps({"last_epoch": cfg.num_epochs - 1, "config": asdict(cfg)}, indent=2)
        )
    if ctx.enabled:
        dist.destroy_process_group()
