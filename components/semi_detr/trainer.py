"""Trainer: burn-in (supervised) -> teacher init -> semi-supervised with EMA teacher."""

from __future__ import annotations

import math
import os
import time
from collections import defaultdict
from collections.abc import Callable

import torch
from torch.utils.data import Dataset, Sampler

from components.detection.detr import optimizer_parameters
from components.semi_detr.checkpoint import validate_training_config
from components.semi_detr.matching import stage_for_iter
from components.semi_detr.semi_detr import SemiDETR
from components.semi_detr.semi_detr_data import InfiniteIterator, build_loader, collate_labeled, collate_unlabeled
from components.semi_detr.semi_detr_defs import DETRAdapter, SemiDETRConfig, Stage
from components.utils.logger import logger


class SemiDETRTrainer:
    def __init__(
        self,
        model: SemiDETR,
        cfg: SemiDETRConfig,
        labeled_ds: Dataset,  # LabeledDataset
        unlabeled_ds: Dataset | None,  # UnlabeledDataset, or None for supervised-only training
        device: str | torch.device | None = None,
        evaluator: Callable[[DETRAdapter], dict[str, float]] | None = None,
        labeled_sampler: Sampler[int] | None = None,
    ):
        self.cfg = cfg
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device)
        self.evaluator = evaluator
        # augmentation runs here, on the device, with the datasets' transforms
        self.lab_tf = labeled_ds.tf
        self.unl_tf = None if unlabeled_ds is None else unlabeled_ds.tf
        self.two_strong = unlabeled_ds is not None and unlabeled_ds.two
        if evaluator is not None and cfg.eval_interval <= 0:
            raise ValueError("eval_interval must be positive")
        self.lab_it = InfiniteIterator(
            build_loader(labeled_ds, cfg.batch_labeled, cfg, collate_labeled, labeled_sampler)
        )
        self.unl_it = (
            InfiniteIterator(build_loader(unlabeled_ds, cfg.batch_unlabeled, cfg, collate_unlabeled))
            if unlabeled_ds is not None
            else None
        )
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.opt = torch.optim.AdamW(
            optimizer_parameters(model.student, cfg.lr),  # deformable offsets / reference points: 0.1x lr
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            fused=self.device.type == "cuda",
        )
        self.it = 0
        os.makedirs(cfg.output_dir, exist_ok=True)
        if cfg.resume:
            self.load(cfg.resume)
            if self.unl_it is None and self.model.teacher_ready:
                raise ValueError("Cannot resume a semi-supervised checkpoint in supervised-only mode")

    # ------------------------------------------------------------------ schedule
    def _lr(self, it: int) -> float:
        c = self.cfg
        if it < c.warmup_iters:
            return c.lr * (it + 1) / c.warmup_iters
        prog = (it - c.warmup_iters) / max(c.total_iters - c.warmup_iters, 1)
        return c.lr * (0.5 * (1 + math.cos(math.pi * prog)) * 0.99 + 0.01)

    def _autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.cfg.amp)

    # ------------------------------------------------------------------ checkpoints
    def save(self, name: str | None = None) -> str:
        path = os.path.join(self.cfg.output_dir, name or f"iter_{self.it:07d}.pt")
        torch.save(
            {
                "it": self.it,
                "model": self.model.state_dict(),
                "opt": self.opt.state_dict(),
                "teacher_ready": self.model.teacher_ready,
                "training_config": {
                    "detr_loss_recipe": self.cfg.detr_loss_recipe,
                    "exclude_crowd": self.cfg.exclude_crowd,
                },
            },
            path,
        )
        return path

    def load(self, path: str) -> None:
        ck = torch.load(path, map_location=self.device)
        validate_training_config(self.cfg, ck, path)
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["opt"])
        self.model.teacher_ready = ck["teacher_ready"]
        self.it = ck["it"]

    def _train_step(
        self, lab, unl, stage
    ) -> tuple[dict[str, torch.Tensor], dict[str, float | torch.Tensor], torch.Tensor]:
        m = self.model
        self.opt.zero_grad(set_to_none=True)
        if self.cfg.split_backward:
            with self._autocast():
                losses = m.supervised_losses(lab)
            loss = sum(losses.values())
            loss.backward()
            loss = loss.detach()
            stats = {}
            if unl is not None:
                with self._autocast():
                    u_losses, stats = m.unsupervised_losses(unl, stage)
                u_loss = sum(u_losses.values())
                u_loss.backward()
                losses.update(u_losses)
                loss = loss + u_loss.detach()
        else:
            with self._autocast():
                losses, stats = m(lab, unl, stage)
            loss = sum(losses.values())
            loss.backward()
        torch.nn.utils.clip_grad_norm_(m.student.parameters(), self.cfg.grad_clip)
        self.opt.step()
        if stage != Stage.BURN_IN:
            m.update_teacher()
        return losses, stats, loss

    @staticmethod
    def _format_log(acc: dict[str, torch.Tensor | float], n: int, semi_n: int) -> str:
        msg = " ".join(
            f"{k}={float(v) / (semi_n if k == 'pseudo_per_img' else n):.4f}"
            for k, v in acc.items()
            if k not in ("pseudo_count", "pseudo_confidence_sum")
        )
        if semi_n:
            count = int(acc["pseudo_count"])
            confidence = f"{float(acc['pseudo_confidence_sum']) / count:.4f}" if count else "n/a"
            msg += f" pseudo_count={count} pseudo_confidence={confidence}"
        return msg

    def _stage_label(self, stage: Stage) -> str:
        return stage.value

    def _evaluate(self) -> None:
        if self.evaluator is None:
            return
        teacher_ready = self.model.teacher_ready
        net = self.model.teacher if teacher_ready else self.model.student
        was_training = net.training
        net.eval()
        try:
            with torch.inference_mode():
                metrics = self.evaluator(net)
        finally:
            net.train(was_training)
        values = " ".join(f"{name}={value:.4f}" for name, value in metrics.items())
        logger.info("[eval @ %d model=%s] %s", self.it, "teacher" if teacher_ready else "student", values)

    def _next_batches(self, stage: Stage):
        """Next labeled batch and, once past burn-in, the next unlabeled one, both on the device."""
        lab = next(self.lab_it).to(self.device)
        unl = next(self.unl_it).to(self.device) if self.unl_it is not None and stage != Stage.BURN_IN else None
        return lab, unl

    def _augment(self, lab, unl):
        lab = self.lab_tf.labeled(lab)
        if unl is not None:
            unl = self.unl_tf.unlabeled(unl, self.two_strong)
        return lab, unl

    @staticmethod
    def _accumulate(acc: dict[str, torch.Tensor | float], losses: dict, stats: dict, loss: torch.Tensor) -> None:
        """Sum on the device; only sync at log time."""
        for k, v in losses.items():
            acc[k] = acc[k] + v.detach()
        acc["loss"] = acc["loss"] + loss.detach()
        for k, v in stats.items():
            acc[k] = acc[k] + v

    def _log_progress(self, acc: dict, n: int, semi_n: int, stage: Stage, elapsed: float, data_wait: float) -> None:
        msg = self._format_log(acc, n, semi_n)
        logger.info(
            "[%d/%d] %s lr=%.2e %.2fit/s data_wait=%.0f%% %s",
            self.it,
            self.cfg.total_iters,
            self._stage_label(stage),
            self._lr(self.it),
            n / elapsed,
            100 * data_wait / elapsed,
            msg,
        )

    # ------------------------------------------------------------------ loop
    def train(self) -> None:
        cfg, m = self.cfg, self.model
        m.train()
        acc: dict[str, torch.Tensor | float] = defaultdict(float)
        n, semi_n, t0 = 0, 0, time.time()
        data_wait = 0.0
        while self.it < cfg.total_iters:
            stage = stage_for_iter(self.it, cfg) if self.unl_it is not None else Stage.BURN_IN
            if stage != Stage.BURN_IN and not m.teacher_ready:
                m.init_teacher()
            for g in self.opt.param_groups:
                g["lr"] = self._lr(self.it) * g.get("lr_scale", 1.0)

            data_started = time.perf_counter()
            lab, unl = self._next_batches(stage)
            data_wait += time.perf_counter() - data_started
            lab, unl = self._augment(lab, unl)

            losses, stats, loss = self._train_step(lab, unl, stage)

            self._accumulate(acc, losses, stats, loss)
            if unl is not None:
                semi_n += 1
            n += 1
            self.it += 1

            if self.it % cfg.log_interval == 0 or self.it == cfg.total_iters:
                self._log_progress(acc, n, semi_n, stage, time.time() - t0, data_wait)
                acc.clear()
                n, semi_n, t0 = 0, 0, time.time()
                data_wait = 0.0
            if self.it % cfg.ckpt_interval == 0:
                self.save()
            if self.evaluator and (self.it % cfg.eval_interval == 0 or self.it == cfg.total_iters):
                self._evaluate()
        self.save("final.pt")
