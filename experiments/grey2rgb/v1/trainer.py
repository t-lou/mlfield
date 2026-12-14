"""Step-based trainer with AMP, EMA, warmup-cosine schedule and exact-step resume."""

import copy
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
from components.colorization.color import normalize_l, split_batch
from components.dataset.crop_dataset import ResumableBatchSampler
from components.utils.checkpoint_io import load_checkpoint, save_checkpoint
from components.utils.logger import logger
from components.utils.train_utils import (
    autocast,
    get_device,
    resolve_amp,
    seed_everything,
    to_float,
    update_ema,
    warmup_cosine,
    weight_decay_groups,
)
from torch.utils.data import DataLoader

from .color_bins import adapt_model, build_bin_loss, inference_model, uses_color_bins
from .config import ColorizationConfig
from .data import build_datasets
from .engine import build_val_loader, evaluate
from .losses import ColorizationLoss
from .model import build_model

BEST_METRIC = "delta_e"  # lower is better


class Trainer:
    def __init__(self, cfg: ColorizationConfig, resume: str | None = None):
        self.cfg = cfg
        t = cfg.train
        seed_everything(t.seed, t.deterministic)
        self.device = get_device()
        self.amp = resolve_amp(self.device, t.amp)

        self.output_dir = Path(t.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if not resume and (self.output_dir / "last.pt").exists():
            raise FileExistsError(f"{self.output_dir} already has last.pt: use --resume or a new train.output_dir")

        self.train_set, val_set = build_datasets(cfg.data, t.seed)
        self.val_loader = build_val_loader(val_set, t.batch_size, t.num_workers)

        self.model = adapt_model(build_model(cfg.model), cfg.loss).to(self.device)
        self.ema = copy.deepcopy(self.model).eval().requires_grad_(False)
        self.forward_model = torch.compile(self.model) if t.compile else self.model
        if uses_color_bins(cfg.loss):
            self.criterion = build_bin_loss(cfg.loss, self.train_set, cfg.data, t, self.device, self.output_dir)
        else:
            self.criterion = ColorizationLoss(cfg.loss)

        self.optimizer = torch.optim.AdamW(weight_decay_groups(self.model, t.weight_decay), lr=t.lr, betas=(0.9, 0.99))
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: warmup_cosine(step, t.warmup_steps, t.max_steps, t.min_lr_ratio)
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
            ema=self.ema.state_dict(),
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
        self.ema.load_state_dict(ckpt["ema"])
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
        previews = self.output_dir / "previews"
        previews.mkdir(exist_ok=True)
        metrics = evaluate(
            inference_model(self.ema, self.cfg.loss),
            self.val_loader,
            self.device,
            self.cfg.data.gray_mode,
            self.amp,
            previews / f"step_{self.step:07d}.png",
            self.cfg.train.preview_images,
        )
        self._log_record({"split": "val", **metrics})
        logger.info(f"[val step {self.step}] " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
        if metrics[BEST_METRIC] < self.best:
            self.best = metrics[BEST_METRIC]
            self._save("best.pt")

    def fit(self):
        t, d = self.cfg.train, self.cfg.data
        sampler = ResumableBatchSampler(len(self.train_set), t.batch_size, t.seed, self.step, t.max_steps)
        loader = DataLoader(
            self.train_set,
            batch_sampler=sampler,
            num_workers=t.num_workers,
            pin_memory=True,
            persistent_workers=t.num_workers > 0,
            generator=torch.Generator().manual_seed(t.seed),
        )
        self.model.train()
        start, running, since = time.time(), 0.0, 0
        for batch in loader:
            rgb = to_float(batch, self.device)
            input_l, target_ab = split_batch(rgb, d.gray_mode)
            with autocast(self.device, self.amp):
                pred = self.forward_model(normalize_l(input_l))
            loss, parts = self.criterion(pred, target_ab)
            if not torch.isfinite(loss) and self.amp != "fp16":
                raise FloatingPointError(f"Non-finite loss at step {self.step}")

            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), t.grad_clip)
            self.scaler.step(self.optimizer)  # skips the update on fp16 overflow
            self.scaler.update()
            self.scheduler.step()
            self.step += 1
            update_ema(self.ema, self.model, self.step, t.ema_decay)
            running += loss.item()
            since += 1

            if self.step % t.log_every == 0:
                record = {
                    "split": "train",
                    "loss": running / since,
                    **{k: v.item() for k, v in parts.items()},
                    "grad_norm": grad_norm.item(),
                    "lr": self.scheduler.get_last_lr()[0],
                    "images_per_s": since * t.batch_size / (time.time() - start),
                }
                self._log_record(record)
                logger.info(f"step {self.step}/{t.max_steps} loss={record['loss']:.4f} lr={record['lr']:.2e}")
                start, running, since = time.time(), 0.0, 0
            if self.step % t.val_every == 0 or self.step == t.max_steps:
                self.validate()
            if self.step % t.save_every == 0 or self.step == t.max_steps:
                self._save("last.pt")
            if t.keep_every and self.step % t.keep_every == 0:
                self._save(f"step_{self.step:07d}.pt")
