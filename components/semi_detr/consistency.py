"""Cross-view query consistency (CQC): InfiniteNCE-style alignment of object-query features that
were matched to the same pseudo object in two different views (detector-agnostic)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def _cqc_loss_with_target_counts(
    emb_a: Tensor,
    emb_b: Tensor,
    match_a: list[tuple[Tensor, Tensor]],
    match_b: list[tuple[Tensor, Tensor]],
    target_counts: list[int],
    temperature: float,
    detach_b: bool,
) -> Tensor:
    device = emb_a.device
    offsets = []
    total_targets = 0
    for count in target_counts:
        offsets.append(total_targets)
        total_targets += count
    if total_targets == 0:
        return emb_a.sum() * 0.0

    def target_to_query(matches: list[tuple[Tensor, Tensor]]) -> Tensor:
        query_map = torch.full((total_targets,), -1, dtype=torch.long, device=device)
        target_indices = [indices.to(device) + offsets[b] for b, (_, indices) in enumerate(matches) if indices.numel()]
        query_indices = [queries.to(device) for queries, targets in matches if targets.numel()]
        if target_indices:
            query_map[torch.cat(target_indices)] = torch.cat(query_indices)
        return query_map

    query_a = target_to_query(match_a)
    query_b = target_to_query(match_b)
    valid = (query_a >= 0) & (query_b >= 0)
    batch_indices = torch.arange(len(target_counts)).repeat_interleave(torch.tensor(target_counts))
    batch_indices = batch_indices.to(device, non_blocking=True)
    za = F.normalize(emb_a[batch_indices, query_a.clamp_min(0)].float(), dim=-1)
    zb = F.normalize(emb_b[batch_indices, query_b.clamp_min(0)].float(), dim=-1)
    if detach_b:
        zb = zb.detach()
    logits = za @ zb.T / temperature
    labels = torch.arange(total_targets, device=device)
    denominator = valid.sum().clamp_min(1)

    def direction_loss(scores: Tensor) -> Tensor:
        scores = scores.masked_fill(~valid[None, :], float("-inf"))
        scores = torch.where(valid[:, None], scores, torch.zeros_like(scores))
        return (F.cross_entropy(scores, labels, reduction="none") * valid).sum() / denominator

    loss_ab = direction_loss(logits)
    loss_ba = direction_loss(logits.T)
    return 0.5 * (loss_ab + loss_ba)


def cqc_loss(
    emb_a: Tensor,  # [B,Q,D] queries of view A
    emb_b: Tensor,  # [B,Q,D] queries of view B
    match_a: list[tuple[Tensor, Tensor]],  # per image (query_idx, pseudo_idx) in view A
    match_b: list[tuple[Tensor, Tensor]],
    temperature: float = 0.1,
    detach_b: bool = False,
    target_counts: list[int] | None = None,
) -> Tensor:
    if target_counts is not None:
        return _cqc_loss_with_target_counts(emb_a, emb_b, match_a, match_b, target_counts, temperature, detach_b)

    za, zb = [], []
    for b, ((qa, ta), (qb, tb)) in enumerate(zip(match_a, match_b)):
        if len(ta) == 0 or len(tb) == 0:
            continue
        n = int(max(ta.max(), tb.max())) + 1
        ia = torch.full((n,), -1, dtype=torch.long, device=emb_a.device)
        ib = torch.full((n,), -1, dtype=torch.long, device=emb_a.device)
        ia[ta] = qa
        ib[tb] = qb
        both = (ia >= 0) & (ib >= 0)
        if both.any():
            za.append(emb_a[b, ia[both]])
            zb.append(emb_b[b, ib[both]])
    if not za or sum(len(z) for z in za) < 2:
        return emb_a.sum() * 0.0  # keeps the graph, contributes nothing
    za = F.normalize(torch.cat(za).float(), dim=-1)
    zb = F.normalize(torch.cat(zb).float(), dim=-1)
    if detach_b:
        zb = zb.detach()
    logits = za @ zb.T / temperature
    labels = torch.arange(len(za), device=za.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
