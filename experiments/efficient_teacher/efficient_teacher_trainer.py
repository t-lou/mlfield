"""Trainer: burn-in (supervised) -> semi-supervised with pseudo labels of the EMA teacher."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path

import torch
from components.detection.coco_batches import collate_coco_detection
from components.detection.yolo_training import ImagePreprocessor, build_yolo_optimizer
from components.efficient_teacher.efficient_teacher_defs import EfficientTeacherConfig, Stage
from components.efficient_teacher.teacher_student import TeacherStudent
from components.semi_detr.semi_detr_data import InfiniteIterator, build_loader
from components.utils.checkpoint_io import load_checkpoint, save_checkpoint
from components.utils.logger import logger
from torch import nn
from torch.utils.data import Dataset, default_collate


class EfficientTeacherTrainer:
    """Detector-specific parts default to YOLO and are replaced for another detector (see ``train.py``):

    * ``collate_fn``: batches the labeled dataset into ``(uint8 images, targets, ids)``,
    * ``prepare(images, targets)``: device transfer and augmentation of a labeled batch, returns what ``model`` takes,
    * ``build_optimizer(student, cfg)``,
    * ``channels_last``: memory format of the CUDA path (YOLO's convolutions only).
    """

    def __init__(
        self,
        model: TeacherStudent,
        cfg: EfficientTeacherConfig,
        labeled_ds: Dataset,  # (uint8 image, targets, image_id)
        unlabeled_ds: Dataset | None,  # uint8 image
        evaluator: Callable[[nn.Module], dict[str, float]] | None = None,
        device: str | torch.device | None = None,
        collate_fn: Callable = collate_coco_detection,
        prepare: Callable | None = None,
        build_optimizer: Callable = build_yolo_optimizer,
        channels_last: bool = True,
    ):
        cfg = cfg.resolved()
        self.cfg = cfg
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device)
        self.evaluator = evaluator
        on_cuda = self.device.type == "cuda"
        if on_cuda:
            torch.backends.cudnn.benchmark = True  # fixed input size
            torch.backends.cuda.matmul.allow_tf32 = True
            if channels_last:
                self.model = self.model.to(memory_format=torch.channels_last)
        if (
            prepare is None
        ):  # color jitter and noise on the device, as in the YOLO script (hue jitter is slow on the CPU)
            preprocess = ImagePreprocessor(self.device, channels_last=on_cuda and channels_last)

            def prepare(images, targets):
                return preprocess(images, augment=True), targets.to(self.device, non_blocking=True)

        self.prepare = prepare
        # the unlabeled loader only decodes and resizes: give it the smaller share of the workers
        if cfg.burn_in_iters >= cfg.total_iters:
            unlabeled_ds = None  # supervised baseline: all workers for the labeled images
        total = max(0, cfg.num_workers)
        unlabeled_workers = total // 3 if unlabeled_ds is not None else 0
        labeled_cfg = replace(cfg, num_workers=total - unlabeled_workers)
        unlabeled_cfg = replace(cfg, num_workers=unlabeled_workers)
        self.lab_it = InfiniteIterator(build_loader(labeled_ds, cfg.batch_labeled, labeled_cfg, collate_fn))
        self.unl_it = (
            InfiniteIterator(build_loader(unlabeled_ds, cfg.batch_unlabeled, unlabeled_cfg, default_collate))
            if unlabeled_ds is not None
            else None
        )
        self.opt = build_optimizer(model.student, cfg)
        self.it = 0
        self.data_wait = 0.0  # seconds spent waiting for the loaders since the last log line
        self.output_dir = Path(cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if cfg.resume:
            self.load(cfg.resume)

    def _lr(self, it: int) -> float:
        c = self.cfg
        if it < c.warmup_iters:
            return c.learning_rate * (it + 1) / c.warmup_iters
        progress = (it - c.warmup_iters) / max(c.total_iters - c.warmup_iters, 1)
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return c.learning_rate * (c.final_lr_fraction + (1 - c.final_lr_fraction) * cosine)

    def save(self, name: str | None = None) -> None:
        """``model_state_dict`` is the evaluated (EMA) network, so the existing YOLO tools can load the file."""
        save_checkpoint(
            self.output_dir / (name or f"iter_{self.it:07d}.pt"),
            asdict(self.cfg),
            it=self.it,
            model_state_dict=self.model.teacher.state_dict(),
            student_state_dict=self.model.student.state_dict(),
            optimizer_state_dict=self.opt.state_dict(),
            ema_updates=self.model.ema_updates,
        )

    def load(self, path: str) -> None:
        checkpoint = load_checkpoint(path)
        self.model.student.load_state_dict(checkpoint["student_state_dict"])
        self.model.teacher.load_state_dict(checkpoint["model_state_dict"])
        self.model.ema_updates = checkpoint["ema_updates"]
        self.opt.load_state_dict(checkpoint["optimizer_state_dict"])
        self.it = checkpoint["it"]

    def _train_step(self, stage: Stage) -> dict[str, torch.Tensor]:
        waiting = time.perf_counter()
        images, targets, _ = next(self.lab_it)
        unlabeled = next(self.unl_it) if stage == Stage.SSOD else None
        self.data_wait += time.perf_counter() - waiting
        images, targets = self.prepare(images, targets)
        if unlabeled is not None:
            unlabeled = unlabeled.to(self.device, non_blocking=True)

        self.opt.zero_grad(set_to_none=True)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.cfg.amp):
            losses, stats = self.model(images, targets, unlabeled)
        loss = sum(losses.values())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.student.parameters(), self.cfg.grad_clip)
        self.opt.step()
        self.model.update_teacher()
        return {**{k: v.detach() for k, v in losses.items()}, **stats, "loss": loss.detach()}

    def _evaluate(self) -> None:
        if self.evaluator is None:
            return
        values = " ".join(f"{k}={v:.4f}" for k, v in self.evaluator(self.model.teacher).items())
        logger.info("[eval @ %d model=ema] %s", self.it, values)

    def train(self) -> None:
        cfg = self.cfg
        self.model.train()
        sums: dict[str, torch.Tensor | float] = defaultdict(float)
        counts: dict[str, int] = defaultdict(int)  # per key: unsupervised terms exist only after burn-in
        started, steps = time.time(), 0
        last_loss: torch.Tensor | None = None
        while self.it < cfg.total_iters:
            stage = Stage.SSOD if self.unl_it is not None and self.it >= cfg.burn_in_iters else Stage.BURN_IN
            for group in self.opt.param_groups:
                group["lr"] = self._lr(self.it)

            results = self._train_step(stage)
            last_loss = results["loss"]
            for key, value in results.items():
                sums[key] = sums[key] + value  # stays on the device until logging
                counts[key] += 1
            self.it += 1
            steps += 1

            logging = self.it % cfg.log_interval == 0 or self.it == cfg.total_iters
            saving = self.it % cfg.ckpt_interval == 0 or self.it == cfg.total_iters
            # a device sync, so only where one happens anyway; never write a diverged model over a good one
            if (logging or saving) and not torch.isfinite(last_loss):
                raise FloatingPointError(f"non-finite loss at iteration {self.it}; resume from an earlier checkpoint")

            if logging:
                values = " ".join(f"{k}={float(v) / counts[k]:.4f}" for k, v in sums.items())
                elapsed = time.time() - started
                memory = ""
                if self.device.type == "cuda":
                    memory = f" gpu_mem={torch.cuda.max_memory_reserved(self.device) / 2**30:.1f}GB"
                logger.info(
                    "[%d/%d] %s lr=%.2e %.2fit/s data_wait=%.0f%%%s %s",
                    self.it,
                    cfg.total_iters,
                    stage.value,
                    self._lr(self.it),
                    steps / elapsed,
                    100 * self.data_wait / elapsed,
                    memory,
                    values,
                )
                sums.clear()
                counts.clear()
                started, steps, self.data_wait = time.time(), 0, 0.0
            if self.it % cfg.ckpt_interval == 0:
                self.save()
            if self.it % cfg.eval_interval == 0 or self.it == cfg.total_iters:
                paused = time.time()
                self._evaluate()
                started += time.time() - paused
        self.save("final.pt")
