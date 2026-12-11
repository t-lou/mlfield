"""Pseudo-label generation (score threshold) and cost-based pseudo-label mining (PLM)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from components.semi_detr.box_ops import transfer_boxes
from components.semi_detr.semi_detr_defs import DETROutput, Target, ViewMeta

ProbsFn = Callable[[DETROutput], Tensor]  # DETRAdapter.class_probs


@dataclass
class PseudoLabels:
    boxes: list[Tensor]  # per image [N,4] cxcywh, in the *teacher view* frame
    labels: list[Tensor]  # per image [N]
    scores: list[Tensor]  # per image [N]
    keep_mask: Tensor | None = None  # [B,Q] queries accepted by the score threshold

    def to_targets(self, src_metas: list[ViewMeta], dst_metas: list[ViewMeta]) -> list[Target]:
        return [
            {"boxes": transfer_boxes(boxes, src, dst), "labels": labels}
            for boxes, labels, src, dst in zip(self.boxes, self.labels, src_metas, dst_metas)
        ]

    @property
    def mean_per_image(self) -> float:
        return sum(len(b) for b in self.boxes) / max(len(self.boxes), 1)


class PseudoLabelGenerator:
    def __init__(self, score_thr: float, probs_fn: ProbsFn):
        self.score_thr = score_thr
        self.probs_fn = probs_fn

    @torch.no_grad()
    def __call__(self, out: DETROutput) -> PseudoLabels:
        scores, labels = self.probs_fn(out).max(-1)  # [B,Q]
        keep = scores > self.score_thr
        batch_indices, query_indices = keep.cpu().nonzero(as_tuple=True)
        counts = torch.bincount(batch_indices, minlength=keep.shape[0]).tolist()
        batch_indices = batch_indices.to(out.pred_boxes.device)
        query_indices = query_indices.to(out.pred_boxes.device)
        boxes = out.pred_boxes[batch_indices, query_indices].float()
        selected_labels = labels[batch_indices, query_indices]
        selected_scores = scores[batch_indices, query_indices]
        return PseudoLabels(
            boxes=list(torch.split(boxes, counts)),
            labels=list(torch.split(selected_labels, counts)),
            scores=list(torch.split(selected_scores, counts)),
            keep_mask=keep,
        )


# --------------------------------------------------------------------------- #
# PLM: pick extra pseudo labels among below-threshold queries via a 2-component GMM on a cost.
# --------------------------------------------------------------------------- #
def fit_gmm_1d(x: Tensor, iters: int = 20, eps: float = 1e-6):
    """Tiny EM for a 2-component 1-D Gaussian mixture. Returns (mu, var, pi, responsibilities)."""
    x = x.float()
    mu = torch.stack([torch.quantile(x, 0.25), torch.quantile(x, 0.75)])
    var = x.var().clamp_min(eps).expand(2).clone()
    pi = torch.full((2,), 0.5, device=x.device)
    for _ in range(iters):
        logp = -0.5 * ((x[:, None] - mu) ** 2 / var + var.log()) + pi.log()
        r = logp.softmax(1)
        nk = r.sum(0).clamp_min(eps)
        mu = (r * x[:, None]).sum(0) / nk
        var = (r * (x[:, None] - mu) ** 2).sum(0) / nk + eps
        pi = nk / nk.sum()
    return mu, var, pi, r


def gmm_low_cost_mask(costs: Tensor, min_samples: int) -> Tensor:
    """True for samples that belong to the low-mean (= 'good') component."""
    if costs.numel() < max(min_samples, 4):
        return torch.zeros_like(costs, dtype=torch.bool)
    mu, _, _, r = fit_gmm_1d(costs)
    return r[:, mu.argmin()] > 0.5


CostFn = Callable[[DETROutput, PseudoLabels], list[Tensor]]


class CostBasedMiner:
    """Adds below-threshold queries whose cost falls in the low-cost GMM component.

    ``cost_fn(out_teacher, pseudo_labels) -> list of [Q] costs`` (lower = more likely a real object).
    TODO(paper): define the cost exactly as in Semi-DETR.
    """

    def __init__(self, cost_fn: CostFn, probs_fn: ProbsFn, min_samples: int = 32):
        self.cost_fn = cost_fn
        self.probs_fn = probs_fn
        self.min_samples = min_samples

    @torch.no_grad()
    def __call__(self, out: DETROutput, pl: PseudoLabels) -> PseudoLabels:
        costs = self.cost_fn(out, pl)
        cand = ~pl.keep_mask  # [B,Q]
        flat = torch.cat([c[cand[b]] for b, c in enumerate(costs)])
        selected = gmm_low_cost_mask(flat, self.min_samples)
        scores, labels = self.probs_fn(out).max(-1)
        off = 0
        for b in range(cand.shape[0]):
            idx = cand[b].nonzero(as_tuple=True)[0]
            sel = idx[selected[off : off + len(idx)]]
            off += len(idx)
            if len(sel):
                pl.boxes[b] = torch.cat([pl.boxes[b], out.pred_boxes[b][sel].float()])
                pl.labels[b] = torch.cat([pl.labels[b], labels[b][sel]])
                pl.scores[b] = torch.cat([pl.scores[b], scores[b][sel]])
        return pl
