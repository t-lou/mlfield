"""Cross-view query consistency (CQC): InfiniteNCE-style alignment of object-query features that
were matched to the same pseudo object in two different views (detector-agnostic)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def cqc_loss(
    emb_a: Tensor,  # [B,Q,D] queries of view A
    emb_b: Tensor,  # [B,Q,D] queries of view B
    match_a: list[tuple[Tensor, Tensor]],  # per image (query_idx, pseudo_idx) in view A
    match_b: list[tuple[Tensor, Tensor]],
    temperature: float = 0.1,
    detach_b: bool = False,
) -> Tensor:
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
