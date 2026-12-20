"""v3 trainer: the v2 skeleton (checkpoint keys, resume, warm start, staged unfreezing, augmentation) with a
flow-matching step, an optional color-bin classifier and an optional semantic teacher. Saving, loading, parameter
groups and logging are inherited from the v2 ``Trainer``."""

import copy
import math
import time
from dataclasses import replace
from pathlib import Path

import torch
from components.augmentation.luminance import LuminanceAugment
from components.colorization.color import AB_SCALE, normalize_l, split_batch
from components.dataset.crop_dataset import ResumableBatchSampler
from components.generative.flow_matching import interpolate, sample_times
from components.utils.checkpoint_io import load_checkpoint
from components.utils.logger import logger
from components.utils.train_utils import (
    autocast,
    get_device,
    resolve_amp,
    seed_everything,
    to_float,
    update_ema,
    warmup_cosine,
)
from torch.utils.data import DataLoader

from experiments.grey2rgb.v1.color_bins import build_bin_loss
from experiments.grey2rgb.v1.data import build_datasets
from experiments.grey2rgb.v2.teacher import SemanticTeacher
from experiments.grey2rgb.v2.trainer import Trainer as TrainerV2

from .checkpoint import warm_start
from .config import ColorizationConfigV3
from .engine import build_val_loader, evaluate_flow_loss, evaluate_samples
from .losses import FlowMatchingLoss
from .model import FlowColorizer, build_model, gray_features, predict, uses_color_bins


class Trainer(TrainerV2):
    def __init__(self, cfg: ColorizationConfigV3, resume: str | None = None):
        self.cfg = cfg
        t = cfg.train
        seed_everything(t.seed, t.deterministic)
        self.device = get_device()
        self.amp = resolve_amp(self.device, t.amp)

        self.output_dir = Path(t.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if not resume and (self.output_dir / "last.pt").exists():
            raise FileExistsError(f"{self.output_dir} already has last.pt: use --resume or a new train.output_dir")

        self.teacher = SemanticTeacher(cfg.semantic, self.device) if cfg.semantic.teacher != "none" else None
        if self.teacher is not None:  # feature sizes of the teacher decide the new layers (stored in the checkpoint)
            cfg.model.cond_dim = self.teacher.dim if cfg.model.semantic_input else 0
            cfg.model.repa_dim = self.teacher.dim if cfg.loss.repa_weight > 0 else 0

        self.train_set, val_set = build_datasets(cfg.data, t.seed)  # v1 pipeline, unchanged
        self.val_loader = build_val_loader(val_set, t.batch_size, t.num_workers)
        self.augment = LuminanceAugment(cfg.augment, t.seed)

        self.model = build_model(cfg.model, cfg.loss, cfg.flow).to(self.device)
        if t.channels_last:
            self.model.to(memory_format=torch.channels_last)
        self.init_loaded: set[str] = set()
        resume_metadata = load_checkpoint(resume) if resume else None
        if resume_metadata is not None and "init_loaded" in resume_metadata:
            self.init_loaded = set(resume_metadata["init_loaded"])
        elif t.init_from:
            report = warm_start(self.model, t.init_from)
            self.init_loaded = set(report["loaded"])
            logger.info(
                f"Warm start from {t.init_from}: {len(report['loaded'])} tensors loaded, "
                f"{len(report['new'])} new, {len(report['ignored'])} ignored"
            )
        self.ema = copy.deepcopy(self.model).eval().requires_grad_(False)
        self.forward_model = torch.compile(self.model) if t.compile else self.model
        bin_loss = None
        if uses_color_bins(cfg.loss):  # same prior estimate and cache file (color_prior.pt) as v1/v2
            bin_loss = build_bin_loss(cfg.loss, self.train_set, cfg.data, t, self.device, self.output_dir)
        self.criterion = FlowMatchingLoss(cfg.loss, self.teacher, bin_loss, cfg.flow.data_scale)

        self.optimizer = torch.optim.AdamW(
            self._param_groups(), lr=t.lr, betas=(0.9, 0.99), fused=self.device.type == "cuda"
        )
        mults = [g["lr_mult"] for g in self.optimizer.param_groups]
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            [lambda s, m=m: m * warmup_cosine(s, t.warmup_steps, t.max_steps, t.min_lr_ratio) for m in mults],
        )
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.amp == "fp16")

        self.freeze_steps = t.freeze_init_steps
        if self.freeze_steps and all(name in self.init_loaded for name, _ in self.model.named_parameters()):
            logger.warning("Every parameter was warm-started: nothing would stay trainable, ignoring freeze_init_steps")
            self.freeze_steps = 0

        self.step = 0
        self.best = math.inf
        if resume:
            self._load(resume, resume_metadata)
        self._set_init_frozen(self.step < self.freeze_steps)
        params = sum(p.numel() for p in self.model.parameters())
        logger.info(f"Model {cfg.model.name}: {params / 1e6:.1f}M parameters, device={self.device}, amp={self.amp}")

    def validate(self):
        previews = self.output_dir / "previews"
        previews.mkdir(exist_ok=True)
        metrics, _ = evaluate_samples(
            FlowColorizer.from_config(
                self.ema,
                self.cfg,
                replace(self.cfg.flow, sample_steps=self.cfg.flow.val_sample_steps),
                teacher=self.teacher,
            ).eval(),
            self.val_loader,
            self.device,
            self.cfg.data.gray_mode,
            self.amp,
            self.cfg.flow.num_samples,
            self.cfg.flow.val_sample_batches,
            teacher=self.teacher,
            preview_path=previews / f"step_{self.step:07d}.png",
            preview_images=self.cfg.train.preview_images,
        )
        metrics["flow_loss"] = evaluate_flow_loss(
            self.ema, self.val_loader, self.device, self.cfg, self.criterion, self.amp, self.teacher
        )
        self._log_record({"split": "val", **metrics})
        logger.info(f"[val step {self.step}] " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
        key = self.cfg.train.best_metric  # lower is better
        if metrics[key] < self.best:
            self.best = metrics[key]
            self._save("best.pt")

    def train_step(self, batch) -> tuple[torch.Tensor, dict, torch.Tensor]:
        """One optimizer step on a batch of images: (loss, loss parts, gradient norm), all still on the device."""
        t, d, f = self.cfg.train, self.cfg.data, self.cfg.flow
        rgb = to_float(batch, self.device)
        input_l, target_ab = split_batch(rgb, d.gray_mode)
        condition = self.augment(normalize_l(input_l), self.step)

        x1 = target_ab / AB_SCALE * f.data_scale
        noise = torch.randn_like(x1)
        times = sample_times(len(x1), self.device, f.time_sampling)
        x_t, velocity = interpolate(x1, noise, times)
        null = torch.rand(len(x1), device=self.device) < f.cond_dropout if f.cond_dropout > 0 else None
        with autocast(self.device, self.amp):
            cond = gray_features(self.teacher, condition) if self.model.cond_proj is not None else None
            pred, aux = predict(
                self.forward_model,
                x_t,
                condition,
                times,
                t.channels_last,
                cond=cond,
                null=null,
                prediction=f.prediction,
                x_floor=f.x_floor,
            )
        stop = self.cfg.loss.repa_stop_step
        loss, parts = self.criterion(
            pred,
            velocity,
            target_ab,
            x_t=x_t,
            t=times,
            input_l=input_l,
            target_rgb=rgb,
            aux=aux,
            null=null,
            repa_active=not stop or self.step < stop,
        )

        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), t.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()
        self.step += 1
        update_ema(self.ema, self.model, self.step, t.ema_decay)
        return loss, parts, grad_norm

    def fit(self):
        t = self.cfg.train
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
        start, since = time.time(), 0
        running = torch.zeros((), device=self.device)  # stays on the device: no host sync per step
        for batch in loader:
            if self.step == self.freeze_steps:
                self._set_init_frozen(False)
            loss, parts, grad_norm = self.train_step(batch)
            running += loss.detach()
            since += 1

            if self.step % t.log_every == 0:
                record = {
                    "split": "train",
                    "loss": self._finite(running.item() / since),
                    **{k: v.item() for k, v in parts.items()},  # of the last step
                    "grad_norm": grad_norm.item(),
                    "lr": max(self.scheduler.get_last_lr()),
                    "images_per_s": since * t.batch_size / (time.time() - start),
                }
                self._log_record(record)
                logger.info(f"step {self.step}/{t.max_steps} loss={record['loss']:.4f} lr={record['lr']:.2e}")
                start, since = time.time(), 0
                running.zero_()
            if self.step % t.val_every == 0 or self.step == t.max_steps:
                self._finite(running.item())
                self.validate()
            if self.step % t.save_every == 0 or self.step == t.max_steps:
                self._finite(running.item())
                self._save("last.pt")
            if t.keep_every and self.step % t.keep_every == 0:
                self._save(f"step_{self.step:07d}.pt")
