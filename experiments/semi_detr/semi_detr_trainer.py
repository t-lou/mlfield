"""Trainer: burn-in (supervised) -> teacher init -> semi-supervised with EMA teacher."""

from __future__ import annotations

import math
import os
import time
from collections import defaultdict
from collections.abc import Callable

import torch
from components.semi_detr.matching import stage_for_iter
from components.semi_detr.semi_detr import SemiDETR
from components.semi_detr.semi_detr_data import InfiniteIterator, build_loader, collate_labeled, collate_unlabeled
from components.semi_detr.semi_detr_defs import SemiDETRConfig, Stage
from torch.utils.data import Dataset


class SemiDETRTrainer:
    def __init__(
        self,
        model: SemiDETR,
        cfg: SemiDETRConfig,
        labeled_ds: Dataset,  # LabeledDataset
        unlabeled_ds: Dataset,  # UnlabeledDataset
        device: str | torch.device | None = None,
        evaluator: Callable[[torch.nn.Module], dict] | None = None,  # evaluator(model_for_eval) -> metrics
    ):
        self.cfg = cfg
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device)
        self.evaluator = evaluator
        self.lab_it = InfiniteIterator(build_loader(labeled_ds, cfg.batch_labeled, cfg, collate_labeled))
        self.unl_it = InfiniteIterator(build_loader(unlabeled_ds, cfg.batch_unlabeled, cfg, collate_unlabeled))
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.opt = torch.optim.AdamW(
            model.student.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, fused=self.device.type == "cuda"
        )
        self.it = 0
        os.makedirs(cfg.output_dir, exist_ok=True)
        if cfg.resume:
            self.load(cfg.resume)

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
            },
            path,
        )
        return path

    def load(self, path: str) -> None:
        ck = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["opt"])
        self.model.teacher_ready = ck["teacher_ready"]
        self.it = ck["it"]

    def _train_step(self, lab, unl, stage) -> tuple[dict[str, torch.Tensor], dict[str, float], torch.Tensor]:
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

    # ------------------------------------------------------------------ loop
    def train(self) -> None:
        cfg, m = self.cfg, self.model
        m.train()
        acc: dict[str, torch.Tensor | float] = defaultdict(float)
        n, t0 = 0, time.time()
        while self.it < cfg.total_iters:
            stage = stage_for_iter(self.it, cfg)
            if stage != Stage.BURN_IN and not m.teacher_ready:
                m.init_teacher()
            for g in self.opt.param_groups:
                g["lr"] = self._lr(self.it)

            lab = next(self.lab_it).to(self.device)
            unl = next(self.unl_it).to(self.device) if stage != Stage.BURN_IN else None

            losses, stats, loss = self._train_step(lab, unl, stage)

            # accumulate on device; only sync at log time
            for k, v in losses.items():
                acc[k] = acc[k] + v.detach()
            acc["loss"] = acc["loss"] + loss.detach()
            for k, v in stats.items():
                acc[k] = acc[k] + v
            n += 1
            self.it += 1

            if self.it % cfg.log_interval == 0:
                msg = " ".join(f"{k}={float(v) / n:.4f}" for k, v in acc.items())
                print(
                    f"[{self.it}/{cfg.total_iters}] {stage.value} lr={self._lr(self.it):.2e} "
                    f"{n / (time.time() - t0):.2f}it/s {msg}",
                    flush=True,
                )
                acc.clear()
                n, t0 = 0, time.time()
            if self.it % cfg.ckpt_interval == 0:
                self.save()
            if self.evaluator and self.it % cfg.eval_interval == 0:
                net = m.teacher if m.teacher_ready else m.student
                print(f"[eval @ {self.it}]", self.evaluator(net), flush=True)
        self.save("final.pt")
