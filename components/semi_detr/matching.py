"""Stage-wise hybrid matching: schedule + one-to-many assignment (detector-agnostic)."""

from __future__ import annotations

import torch
from torch import Tensor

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
    where -1 marks an unassigned query."""
    out = []
    for c in costs:
        Q, N = c.shape
        if N == 0:
            out.append((torch.arange(Q, device=c.device), torch.full((Q,), -1, dtype=torch.long, device=c.device)))
            continue
        kk = min(k, Q)
        topv, topi = c.topk(kk, dim=0, largest=False)  # [kk, N]
        dense = torch.full((Q, N), float("inf"), device=c.device, dtype=c.dtype)
        dense.scatter_(0, topi, topv)
        minv, mint = dense.min(1)
        target_indices = torch.where(torch.isfinite(minv), mint, -1)
        out.append((torch.arange(Q, device=c.device), target_indices))
    return out
