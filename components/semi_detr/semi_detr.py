"""SemiDETR: student + EMA teacher, supervised and unsupervised loss computation.

Unlabeled step (per iteration):
  1. teacher(weak view)            -> predictions -> score-thresholded pseudo labels (+ optional PLM)
  2. student(strong view)          -> one-to-one loss and/or one-to-many loss vs. pseudo labels
                                      (stage-wise, see matching.stage_weights)
  3. student(strong view 2)        -> cross-view query consistency against view 1 (optional)
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from components.semi_detr.consistency import cqc_loss
from components.semi_detr.data_types import LabeledBatch, UnlabeledBatch
from components.semi_detr.ema import build_teacher, copy_weights, ema_update
from components.semi_detr.losses import OneToManyLoss
from components.semi_detr.matching import one_to_many_assign, stage_weights
from components.semi_detr.pseudo_labels import CostBasedMiner, PseudoLabelGenerator, PseudoLabels
from components.semi_detr.semi_detr_defs import DETRAdapter, DETROutput, SemiDETRConfig, Stage


class SemiDETR(nn.Module):
    def __init__(self, student: DETRAdapter, cfg: SemiDETRConfig):
        super().__init__()
        self.cfg = cfg
        self.student = student
        self.teacher = build_teacher(student)
        self.teacher_ready = False
        self.pl_gen = PseudoLabelGenerator(cfg.score_thr, self.teacher.class_probs)
        self.miner = (
            CostBasedMiner(self._plm_cost_fn, self.teacher.class_probs, cfg.plm_min_samples)
            if cfg.plm_enabled
            else None
        )
        self.o2m_loss = OneToManyLoss(student.class_activation, cfg.o2m_w_cls, cfg.o2m_w_l1, cfg.o2m_w_giou)

    # ------------------------------------------------------------------ teacher
    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()  # teacher is always in eval mode
        return self

    @torch.no_grad()
    def init_teacher(self) -> None:
        copy_weights(self.teacher, self.student)
        self.teacher_ready = True

    @torch.no_grad()
    def update_teacher(self, decay: float | None = None) -> None:
        ema_update(self.teacher, self.student, self.cfg.ema_decay if decay is None else decay)

    # ------------------------------------------------------------------ PLM hook
    def _plm_cost_fn(self, out: DETROutput, pl: PseudoLabels) -> list[Tensor]:
        # TODO(paper): per-query cost for below-threshold teacher predictions, e.g. derived from
        # self.teacher.matching_cost(out, pseudo targets). Needs the DETR matcher.
        raise NotImplementedError("PLM cost function not implemented; set plm_enabled=False or implement.")

    # ------------------------------------------------------------------ losses
    def supervised_losses(self, lab: LabeledBatch) -> dict[str, Tensor]:
        out = self.student(lab.images, lab.masks)
        return {f"sup_{k}": v for k, v in self.student.criterion(out, lab.targets).items()}

    def unsupervised_losses(self, unl: UnlabeledBatch, stage: Stage):
        cfg = self.cfg
        w_o2o, w_o2m = stage_weights(stage, cfg)

        with torch.no_grad():
            out_t = self.teacher(unl.weak.images, unl.weak.masks)
            pl = self.pl_gen(out_t)
            if self.miner is not None:
                pl = self.miner(out_t, pl)

        tgt1 = pl.to_targets(unl.weak.metas, unl.strong.metas)
        use_cqc = cfg.cqc_enabled and unl.strong2 is not None
        if use_cqc and unl.strong2.images.shape == unl.strong.images.shape:
            # one student forward for both strong views (same memory, fewer launches)
            nb = unl.strong.images.shape[0]
            out = self.student(
                torch.cat([unl.strong.images, unl.strong2.images]), torch.cat([unl.strong.masks, unl.strong2.masks])
            )
            out1, out2 = out.split(nb)
        else:
            out1 = self.student(unl.strong.images, unl.strong.masks)
            out2 = self.student(unl.strong2.images, unl.strong2.masks) if use_cqc else None

        # matching: cost matrices are computed once per view and shared by o2o / o2m / CQC
        costs1 = m1 = None
        if w_o2o > 0 or w_o2m > 0 or use_cqc:
            costs1 = self.student.matching_cost(out1, tgt1)
        if w_o2o > 0 or use_cqc:
            m1 = self.student.hungarian_match(out1, tgt1, costs1)

        losses: dict[str, Tensor] = {}
        if w_o2o > 0:
            for k, v in self.student.criterion(out1, tgt1, m1).items():
                losses[f"unsup_o2o_{k}"] = w_o2o * v
        if w_o2m > 0:
            assign = one_to_many_assign(costs1, cfg.o2m_topk)
            for k, v in self.o2m_loss(out1, tgt1, assign).items():
                losses[f"unsup_{k}"] = w_o2m * v

        if use_cqc:
            tgt2 = pl.to_targets(unl.weak.metas, unl.strong2.metas)
            m2 = self.student.hungarian_match(out2, tgt2)
            losses["unsup_cqc"] = cfg.cqc_weight * cqc_loss(
                out1.query_embeds, out2.query_embeds, m1, m2, cfg.cqc_temperature, cfg.cqc_detach_target
            )

        losses = {k: cfg.unsup_weight * v for k, v in losses.items()}
        return losses, {
            "pseudo_per_img": pl.mean_per_image,
            "pseudo_count": sum(len(scores) for scores in pl.scores),
            "pseudo_confidence_sum": sum(scores.sum() for scores in pl.scores),
        }

    def forward(self, lab: LabeledBatch, unl: UnlabeledBatch | None, stage: Stage):
        losses = self.supervised_losses(lab)
        stats: dict[str, float | Tensor] = {}
        if stage != Stage.BURN_IN:
            assert unl is not None and self.teacher_ready
            u_losses, stats = self.unsupervised_losses(unl, stage)
            losses.update(u_losses)
        return losses, stats

    @torch.no_grad()
    def predict(self, images: Tensor, masks: Tensor | None = None, use_teacher: bool = True) -> DETROutput:
        net = self.teacher if (use_teacher and self.teacher_ready) else self.student
        was_training = net.training
        net.eval()
        out = net(images, masks)
        net.train(was_training)
        return out
