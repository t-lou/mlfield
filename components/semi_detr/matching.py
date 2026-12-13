"""Stage-wise hybrid matching: schedule + one-to-many assignment (detector-agnostic)."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from components.semi_detr.semi_detr_defs import SemiDETRConfig, Stage


def stage_for_iter(it: int, cfg: SemiDETRConfig) -> Stage:
    if it < cfg.burn_in_iters:
        return Stage.BURN_IN
    if it < cfg.burn_in_iters + cfg.hybrid_switch_iter:
        return Stage.SEMI_O2M
    return Stage.SEMI_HYBRID


def stage_weights(stage: Stage, cfg: SemiDETRConfig) -> tuple[float, float]:
    """(one-to-one weight, one-to-many weight) applied to the unsupervised loss."""
    if stage == Stage.BURN_IN:
        return 0.0, 0.0
    if stage == Stage.SEMI_O2M:
        return 0.0, cfg.o2m_weight
    return cfg.o2o_weight, cfg.o2m_weight


def one_to_many_assign(costs: list[Tensor], k: int) -> list[tuple[Tensor, Tensor]]:
    """Each target takes its ``k`` lowest-cost queries; a query claimed by several targets
    keeps the one with the lowest cost. costs[i]: [Q, N_i] -> (all query indices, target indices),
    where -1 marks an unassigned query. All images are processed at once (padded with inf)."""
    Q = costs[0].shape[0]
    device = costs[0].device
    queries = torch.arange(Q, device=device)
    if max(c.shape[1] for c in costs) == 0:
        return [(queries, torch.full((Q,), -1, dtype=torch.long, device=device)) for _ in costs]
    padded = pad_sequence([c.T for c in costs], batch_first=True, padding_value=float("inf")).transpose(1, 2)  # [B,Q,N]
    topv, topi = padded.topk(min(k, Q), dim=1, largest=False)  # [B,kk,N]
    dense = torch.full_like(padded, float("inf")).scatter_(1, topi, topv)
    minv, mint = dense.min(2)
    target_indices = torch.where(torch.isfinite(minv), mint, -1)
    return [(queries, t) for t in target_indices.unbind(0)]
