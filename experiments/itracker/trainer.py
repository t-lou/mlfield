"""Step-based trainer for iTracker (SGD + one LR drop, paper setup) and GazeTR (AdamW + warmup), AMP, exact resume."""

import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
from components.dataset.crop_dataset import ResumableBatchSampler
from components.dataset.gaze_dataset import gaze_collate
from components.gaze.itracker import euclidean_loss, mean_error_cm
from components.utils.checkpoint_io import load_checkpoint, save_checkpoint
from components.utils.logger import logger
from components.utils.train_utils import autocast, resolve_amp, seed_everything
from torch.utils.data import DataLoader

from .config import ITrackerExperimentConfig
from .data import build_datasets, build_val_loader
from .engine import batch_to_device, evaluate
from .model import build_model

LOSSES = {
    "euclidean": euclidean_loss,
    "l1": lambda pred, target: (pred - target).abs().mean(),
}


def build_optimizer(model: torch.nn.Module, t) -> torch.optim.Optimizer:
    if t.optimizer == "sgd":  # paper: the same weight decay on every parameter
        return torch.optim.SGD(model.parameters(), lr=t.lr, momentum=t.momentum, weight_decay=t.weight_decay)
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim < 2 or name.endswith(("cls_token", "pos_embed")) else decay).append(p)
    groups = [{"params": decay, "weight_decay": t.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=t.lr, betas=(0.9, 0.999))


class Trainer:
    def __init__(self, cfg: ITrackerExperimentConfig, resume: str | None = None):
        self.cfg = cfg
        t = cfg.train
        # validate before the (slow) dataset indexing
        if t.batch_size <= 0 or t.max_steps <= 0 or min(t.log_every, t.val_every, t.save_every) <= 0:
            raise ValueError("batch_size, max_steps, log_every, val_every and save_every must be positive")
        if t.best_metric not in ("loss", "error_cm"):
            raise ValueError(f"Unknown best_metric {t.best_metric!r}; expected 'loss' or 'error_cm'")
        if t.optimizer not in ("sgd", "adamw"):
            raise ValueError(f"Unknown optimizer {t.optimizer!r}; expected 'sgd' or 'adamw'")
        if t.loss not in LOSSES:
            raise ValueError(f"Unknown loss {t.loss!r}; expected one of {tuple(LOSSES)}")
        if t.lr_drop_step >= t.max_steps:
            logger.warning(
                f"train.lr_drop_step={t.lr_drop_step} >= train.max_steps={t.max_steps}: the LR drop never happens "
                "(the paper drops after half of the steps; set both when shortening a run)"
            )
        seed_everything(t.seed, t.deterministic)
        self.device = torch.device(t.device)
        self.amp = resolve_amp(self.device, t.amp)

        self.output_dir = Path(t.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if not resume and (self.output_dir / "last.pt").exists():
            raise FileExistsError(f"{self.output_dir} already has last.pt: use --resume or a new train.output_dir")

        self.train_set, val_set = build_datasets(cfg.data)
        self.val_loader = build_val_loader(val_set, t.batch_size, t.num_workers, t.prefetch_factor)

        self.model = build_model(cfg, init_pretrained=not resume).to(self.device)
        self.loss_fn = LOSSES[t.loss]
        if t.channels_last:
            self.model = self.model.to(memory_format=torch.channels_last)
        self.forward_model = torch.compile(self.model) if t.compile else self.model
        self.optimizer = build_optimizer(self.model, t)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lambda step: (
                (t.lr_drop_factor if step >= t.lr_drop_step else 1.0) * min(1.0, (step + 1) / (t.warmup_steps + 1))
            ),
        )
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.amp == "fp16")

        self.step = 0
        self.best = math.inf
        if resume:
            self._load(resume)
        params = sum(p.numel() for p in self.model.parameters())
        logger.info(f"Model: {params / 1e6:.1f}M parameters, device={self.device}, amp={self.amp}")

    def _save(self, name: str):
        rng = {"torch": torch.get_rng_state()}
        if self.device.type == "cuda":
            rng["cuda"] = torch.cuda.get_rng_state()
        save_checkpoint(
            self.output_dir / name,
            asdict(self.cfg),
            model=self.model.state_dict(),
            optimizer=self.optimizer.state_dict(),
            scheduler=self.scheduler.state_dict(),
            scaler=self.scaler.state_dict(),
            rng=rng,
            step=self.step,
            best=self.best,
        )

    def _load(self, path: str):
        ckpt = load_checkpoint(path)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        if ckpt["scaler"]:
            self.scaler.load_state_dict(ckpt["scaler"])
        torch.set_rng_state(ckpt["rng"]["torch"])
        if self.device.type == "cuda" and "cuda" in ckpt["rng"]:
            torch.cuda.set_rng_state(ckpt["rng"]["cuda"])
        self.step, self.best = ckpt["step"], ckpt["best"]
        logger.info(f"Resumed from {path} at step {self.step}")

    def _log_record(self, record: dict):
        with open(self.output_dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps({"step": self.step, **record}) + "\n")

    def validate(self):
        metrics = evaluate(self.model, self.val_loader, self.device, self.amp, self.cfg.train.channels_last)
        self._log_record({"split": "val", **metrics})
        logger.info(f"[val step {self.step}] " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
        key = self.cfg.train.best_metric
        if metrics[key] < self.best:
            self.best = metrics[key]
            self._save("best.pt")

    def fit(self):
        t = self.cfg.train
        sampler = ResumableBatchSampler(len(self.train_set), t.batch_size, t.seed, self.step, t.max_steps)
        loader = DataLoader(
            self.train_set,
            batch_sampler=sampler,
            num_workers=t.num_workers,
            pin_memory=True,
            persistent_workers=t.num_workers > 0,
            prefetch_factor=t.prefetch_factor if t.num_workers > 0 else None,
            collate_fn=gaze_collate,
            generator=torch.Generator().manual_seed(t.seed),
        )
        self.model.train()
        start, since = time.time(), 0
        # running sums stay on the device: reading them every step would stall the GPU pipeline
        running = torch.zeros(2, device=self.device)
        for batch in loader:
            batch = batch_to_device(batch, self.device, t.channels_last)
            with autocast(self.device, self.amp):
                pred = self.forward_model(batch["face"], batch["left_eye"], batch["right_eye"], batch["face_grid"])
            pred = pred.float()
            loss = self.loss_fn(pred, batch["gaze"])

            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            if t.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), t.grad_clip)
            self.scaler.step(self.optimizer)  # skips the update on fp16 overflow
            self.scaler.update()
            self.scheduler.step()
            self.step += 1
            running += torch.stack([loss.detach(), mean_error_cm(pred.detach(), batch["gaze"])])
            since += 1

            saving = self.step % t.val_every == 0 or self.step % t.save_every == 0 or self.step == t.max_steps
            if saving and not self.step % t.log_every == 0 and not torch.isfinite(running).all():
                raise FloatingPointError(f"Non-finite loss in steps {self.step - since + 1}-{self.step}")
            if self.step % t.log_every == 0:
                loss_avg, error_avg = (running / since).tolist()  # the only host sync of the interval
                if not math.isfinite(loss_avg):
                    raise FloatingPointError(f"Non-finite loss in steps {self.step - since + 1}-{self.step}")
                record = {
                    "split": "train",
                    "loss": loss_avg,
                    "error_cm": error_avg,
                    "lr": self.scheduler.get_last_lr()[0],
                    "samples_per_s": since * t.batch_size / (time.time() - start),
                }
                self._log_record(record)
                logger.info(f"step {self.step}/{t.max_steps} loss={record['loss']:.4f} lr={record['lr']:.2e}")
                start, since = time.time(), 0
                running.zero_()
            if self.step % t.val_every == 0 or self.step == t.max_steps:
                self.validate()
            if self.step % t.save_every == 0 or self.step == t.max_steps:
                self._save("last.pt")
            if t.keep_every and self.step % t.keep_every == 0:
                self._save(f"step_{self.step:07d}.pt")
