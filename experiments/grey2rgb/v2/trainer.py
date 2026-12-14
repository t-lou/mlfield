"""v2 trainer. Same skeleton as v1 (step-based, AMP, EMA, warmup-cosine, exact-step resume, same checkpoint
keys) with: warm start + staged unfreezing, luminance augmentation, optional frozen semantic teacher."""

import copy
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
from components.augmentation.luminance import LuminanceAugment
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
)
from torch.utils.data import DataLoader

from experiments.grey2rgb.v1.color_bins import adapt_model, build_bin_loss, inference_model, uses_color_bins
from experiments.grey2rgb.v1.data import build_datasets

from .checkpoint import load_pretrained
from .config import ColorizationConfigV2
from .engine import build_val_loader, evaluate_loader
from .losses import ColorizationLossV2
from .model import build_model
from .teacher import SemanticTeacher


class Trainer:
    def __init__(self, cfg: ColorizationConfigV2, resume: str | None = None):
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
        if self.teacher is not None and cfg.loss.distill_weight > 0:
            cfg.model.semantic_dim = self.teacher.dim

        self.train_set, val_set = build_datasets(cfg.data, t.seed)  # v1 pipeline, unchanged
        self.val_loader = build_val_loader(val_set, t.batch_size, t.num_workers)
        self.augment = LuminanceAugment(cfg.augment, t.seed)

        self.model = adapt_model(build_model(cfg.model), cfg.loss).to(self.device)
        if t.channels_last:
            self.model.to(memory_format=torch.channels_last)
        self.init_loaded: set[str] = set()
        resume_metadata = load_checkpoint(resume) if resume else None
        if resume_metadata is not None and "init_loaded" in resume_metadata:
            self.init_loaded = set(resume_metadata["init_loaded"])
        elif t.init_from:
            report = load_pretrained(self.model, t.init_from)
            self.init_loaded = set(report["loaded"])
            logger.info(
                f"Warm start from {t.init_from}: {len(report['loaded'])} tensors loaded, "
                f"{len(report['new'])} new, {len(report['ignored'])} ignored"
            )
        self.ema = copy.deepcopy(self.model).eval().requires_grad_(False)
        self.forward_model = torch.compile(self.model) if t.compile else self.model
        bin_loss = None
        if uses_color_bins(cfg.loss):
            bin_loss = build_bin_loss(cfg.loss, self.train_set, cfg.data, t, self.device, self.output_dir)
        self.criterion = ColorizationLossV2(cfg.loss, self.teacher, bin_loss)

        self.optimizer = torch.optim.AdamW(
            self._param_groups(),
            lr=t.lr,
            betas=(0.9, 0.99),
            fused=self.device.type == "cuda",  # one kernel, no per-tensor launches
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

    def _param_groups(self) -> list[dict]:
        """Warm-started tensors and new tensors get separate learning-rate multipliers; no decay on 1-D params."""
        t = self.cfg.train
        buckets: dict[tuple[bool, bool], list] = {}
        for name, p in self.model.named_parameters():
            buckets.setdefault((name in self.init_loaded, p.ndim > 1), []).append(p)
        return [
            {
                "params": params,
                "weight_decay": t.weight_decay if decay else 0.0,
                "lr_mult": t.init_lr_mult if loaded else 1.0,
            }
            for (loaded, decay), params in buckets.items()
        ]

    def _set_init_frozen(self, frozen: bool):
        """Stage 1 of the recipe: new modules adapt while the warm-started CNN is untouched."""
        for name, p in self.model.named_parameters():
            if name in self.init_loaded:
                p.requires_grad_(not frozen)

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
            init_loaded=sorted(self.init_loaded),
            step=self.step,
            best=self.best,
        )

    def _load(self, path: str, checkpoint: dict | None = None):
        ckpt = checkpoint if checkpoint is not None else load_checkpoint(path)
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

    def _finite(self, value: float) -> float:
        if not math.isfinite(value) and self.amp != "fp16":  # fp16 + GradScaler skips overflowing steps by design
            raise FloatingPointError(f"Non-finite loss in the steps up to {self.step}")
        return value

    def _log_record(self, record: dict):
        with open(self.output_dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps({"step": self.step, **record}) + "\n")

    def validate(self):
        previews = self.output_dir / "previews"
        previews.mkdir(exist_ok=True)
        metrics, _ = evaluate_loader(
            inference_model(self.ema, self.cfg.loss),
            self.val_loader,
            self.device,
            self.cfg.data.gray_mode,
            self.amp,
            self.teacher,
            previews / f"step_{self.step:07d}.png",
            self.cfg.train.preview_images,
        )
        self._log_record({"split": "val", **metrics})
        logger.info(f"[val step {self.step}] " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
        key = self.cfg.train.best_metric
        if metrics[key] < self.best:
            self.best = metrics[key]
            self._save("best.pt")

    def fit(self):
        t, d = self.cfg.train, self.cfg.data
        wants_aux = self.cfg.loss.distill_weight > 0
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
            rgb = to_float(batch, self.device)
            input_l, target_ab = split_batch(rgb, d.gray_mode)
            model_input = self.augment(normalize_l(input_l), self.step)  # robustness: input only
            if t.channels_last:
                model_input = model_input.contiguous(memory_format=torch.channels_last)
            with autocast(self.device, self.amp):
                if wants_aux:
                    pred, aux = self.forward_model(model_input, return_aux=True)
                else:
                    pred, aux = self.forward_model(model_input), None
            loss, parts = self.criterion(pred, target_ab, input_l, rgb, aux)

            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), t.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
            self.step += 1
            update_ema(self.ema, self.model, self.step, t.ema_decay)
            running += loss.detach()
            since += 1

            # Host syncs only where a value is needed anyway; a NaN stays in ``running`` until it is checked.
            if self.step % t.log_every == 0:
                mean_loss = self._finite(running.item() / since)
                record = {
                    "split": "train",
                    "loss": mean_loss,
                    **{k: v.item() for k, v in parts.items()},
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
