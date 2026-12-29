"""Deformable DETR transformer (encoder, decoder, head) on top of ``components.vit.deformable_attention``.

Designed for a plain single-scale ViT backbone (stride 16): ``SimpleFeaturePyramid`` builds the multi-scale
maps (ViTDet style) that the deformable encoder consumes. Padding masks are not supported (fixed-size inputs,
like the rest of ``components.detection.detr``), so every valid ratio is 1.

Differences from the original Deformable DETR, chosen to plug into the existing DETR pipeline:

* Softmax classification with a no-object class (same ``SetCriterion`` / ``HungarianMatcher`` as DETR),
  not sigmoid focal loss.
* Single-stage (learned queries + reference points); iterative box refinement and auxiliary decoding
  losses are optional.
"""

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from components.vit.deformable_attention import (
    MSDeformAttn,
    SpatialShapes,
    inverse_sigmoid,
    sine_position_embedding_2d,
)

# stride of each pyramid level relative to the stride-16 ViT feature map, by number of levels
_PYRAMID_SCALES = {1: (1.0,), 2: (1.0, 0.5), 3: (2.0, 1.0, 0.5), 4: (2.0, 1.0, 0.5, 0.25)}


def _group_norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(32 if channels % 32 == 0 else 1, channels)


class SimpleFeaturePyramid(nn.Module):
    """Turn one ViT feature map ``(B, C, H, W)`` into ``num_levels`` maps, finest first.

    Levels (relative to the input): 1 -> [1x]; 2 -> [1x, 1/2]; 3 -> [2x, 1x, 1/2]; 4 -> [2x, 1x, 1/2, 1/4].
    With a stride-16 ViT these are strides 8 / 16 / 32 / 64.
    """

    def __init__(self, in_dim: int, out_dim: int, num_levels: int = 3):
        super().__init__()
        if num_levels not in _PYRAMID_SCALES:
            raise ValueError(f"num_levels must be one of {sorted(_PYRAMID_SCALES)}")
        self.scales = _PYRAMID_SCALES[num_levels]
        self.resamplers = nn.ModuleList()
        self.projections = nn.ModuleList()
        for scale in self.scales:
            if scale == 2.0:
                resample = nn.Sequential(
                    nn.ConvTranspose2d(in_dim, in_dim, kernel_size=2, stride=2), _group_norm(in_dim), nn.GELU()
                )
            elif scale == 1.0:
                resample = nn.Identity()
            else:
                steps = int(round(-torch.tensor(scale).log2().item()))
                resample = nn.Sequential(*[nn.MaxPool2d(2, 2, ceil_mode=True) for _ in range(steps)])
            self.resamplers.append(resample)
            self.projections.append(nn.Sequential(nn.Conv2d(in_dim, out_dim, kernel_size=1), _group_norm(out_dim)))

    def forward(self, feats: torch.Tensor) -> list[torch.Tensor]:
        return [proj(resample(feats)) for resample, proj in zip(self.resamplers, self.projections)]


class DeformableEncoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, num_levels, num_points, dim_feedforward=None, dropout=0.1):
        super().__init__()
        dim_feedforward = dim_feedforward or embed_dim * 4
        self.self_attn = MSDeformAttn(embed_dim, num_heads, num_levels, num_points)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.linear1 = nn.Linear(embed_dim, dim_feedforward)
        self.activation = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, embed_dim)
        self.dropout3 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, src, pos, reference_points, spatial_shapes):
        src2 = self.self_attn(src + pos, reference_points, src, spatial_shapes)
        src = self.norm1(src + self.dropout1(src2))
        src2 = self.linear2(self.dropout2(self.activation(self.linear1(src))))
        return self.norm2(src + self.dropout3(src2))


class DeformableEncoder(nn.Module):
    """Pyramid + deformable self-attention over all levels. Input ``(B, C, H, W)``, output ``(memory, shapes)``."""

    def __init__(self, embed_dim=384, num_layers=6, num_heads=6, num_levels=3, num_points=4, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_levels = num_levels
        self.gradient_checkpointing = False
        self.pyramid = SimpleFeaturePyramid(embed_dim, embed_dim, num_levels)
        self._geometry_cache: dict = {}  # fixed-size inputs repeat the same grids every step
        self.level_embed = nn.Parameter(torch.empty(num_levels, embed_dim))
        nn.init.normal_(self.level_embed)
        self.layers = nn.ModuleList(
            [
                DeformableEncoderLayer(embed_dim, num_heads, num_levels, num_points, dropout=dropout)
                for _ in range(num_layers)
            ]
        )

    @staticmethod
    def reference_points(spatial_shapes: SpatialShapes, device, dtype) -> torch.Tensor:
        """Normalized pixel centers of every level, ``(1, N, levels, 2)``; identical across levels (valid ratio 1)."""
        points = []
        for h, w in spatial_shapes:
            ys, xs = torch.meshgrid(
                (torch.arange(h, device=device, dtype=dtype) + 0.5) / h,
                (torch.arange(w, device=device, dtype=dtype) + 0.5) / w,
                indexing="ij",
            )
            points.append(torch.stack((xs.reshape(-1), ys.reshape(-1)), -1))
        ref = torch.cat(points, 0)  # (N, 2)
        return ref[None, :, None, :].expand(1, -1, len(spatial_shapes), -1)

    def _geometry(self, spatial_shapes, device, dtype):
        key = (tuple(spatial_shapes), device, dtype)
        if key not in self._geometry_cache:
            if len(self._geometry_cache) >= 8:  # varying input sizes: do not grow without bound
                self._geometry_cache.clear()
            pos = torch.cat(
                [sine_position_embedding_2d(h, w, self.embed_dim, device, dtype) for h, w in spatial_shapes]
            )
            level_ids = torch.cat(
                [torch.full((h * w,), i, dtype=torch.long, device=device) for i, (h, w) in enumerate(spatial_shapes)]
            )
            self._geometry_cache[key] = (pos, self.reference_points(spatial_shapes, device, dtype), level_ids)
        return self._geometry_cache[key]

    def forward(self, feats: torch.Tensor):
        levels = self.pyramid(feats)
        spatial_shapes = [(f.shape[-2], f.shape[-1]) for f in levels]
        src = torch.cat([f.flatten(2).transpose(1, 2) for f in levels], 1)  # (B, N, D)
        pos_base, ref, level_ids = self._geometry(spatial_shapes, src.device, src.dtype)
        pos = (pos_base + self.level_embed.to(src.dtype)[level_ids])[None]
        ref = ref.expand(src.shape[0], -1, -1, -1)
        for layer in self.layers:
            src = (
                checkpoint(layer, src, pos, ref, spatial_shapes, use_reentrant=False)
                if self.gradient_checkpointing and self.training and torch.is_grad_enabled()
                else layer(src, pos, ref, spatial_shapes)
            )
        return src, spatial_shapes


class DeformableDecoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, num_levels, num_points, dim_feedforward=None, dropout=0.1):
        super().__init__()
        dim_feedforward = dim_feedforward or embed_dim * 4
        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.cross_attn = MSDeformAttn(embed_dim, num_heads, num_levels, num_points)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.linear1 = nn.Linear(embed_dim, dim_feedforward)
        self.activation = nn.ReLU()
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, embed_dim)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(embed_dim)

    def forward(self, tgt, query_pos, reference_points, memory, spatial_shapes):
        q = k = tgt + query_pos
        tgt2 = self.self_attn(q, k, tgt, need_weights=False)[0]
        tgt = self.norm2(tgt + self.dropout2(tgt2))
        tgt2 = self.cross_attn(tgt + query_pos, reference_points, memory, spatial_shapes)
        tgt = self.norm1(tgt + self.dropout1(tgt2))
        tgt2 = self.linear2(self.dropout3(self.activation(self.linear1(tgt))))
        return self.norm3(tgt + self.dropout4(tgt2))


class DeformableDecoder(nn.Module):
    """Learned queries with reference points; optional iterative box refinement.

    ``query_embed`` is ``(num_queries, embed_dim)`` (the positional part, same shape as ``DetrDecoder``'s query
    table, so detector checkpoints can be identified the same way); the content part is ``tgt_embed``.
    """

    def __init__(
        self,
        embed_dim=384,
        num_queries=100,
        num_layers=6,
        num_heads=6,
        num_levels=3,
        num_points=4,
        box_refine=True,
        dropout=0.1,
    ):
        super().__init__()
        self.gradient_checkpointing = False
        self.box_refine = box_refine
        self.query_embed = nn.Embedding(num_queries, embed_dim)
        self.tgt_embed = nn.Embedding(num_queries, embed_dim)
        self.reference_points = nn.Linear(embed_dim, 2)
        nn.init.xavier_uniform_(self.reference_points.weight)
        nn.init.constant_(self.reference_points.bias, 0.0)
        self.layers = nn.ModuleList(
            [
                DeformableDecoderLayer(embed_dim, num_heads, num_levels, num_points, dropout=dropout)
                for _ in range(num_layers)
            ]
        )

    def forward(self, memory, spatial_shapes, bbox_heads):
        """Return per-layer hidden states and boxes (normalized cxcywh), each a list of ``(B, Q, ...)``.

        ``bbox_heads``: one module (shared across layers) or one per layer that maps hidden states to
        *unactivated* box deltas ``(B, Q, 4)``.
        """
        batch = memory.shape[0]
        num_levels = len(spatial_shapes)
        query_pos = self.query_embed.weight.unsqueeze(0).expand(batch, -1, -1)
        tgt = self.tgt_embed.weight.unsqueeze(0).expand(batch, -1, -1)
        reference = (
            self.reference_points(query_pos).float().sigmoid()
        )  # (B, Q, 2), refined to 4-D if box_refine; fp32 geometry

        hidden_states, boxes = [], []
        for index, layer in enumerate(self.layers):
            ref_input = reference[:, :, None, :].expand(-1, -1, num_levels, -1)
            tgt = (
                checkpoint(layer, tgt, query_pos, ref_input, memory, spatial_shapes, use_reentrant=False)
                if self.gradient_checkpointing and self.training and torch.is_grad_enabled()
                else layer(tgt, query_pos, ref_input, memory, spatial_shapes)
            )
            delta = bbox_heads[index if self.box_refine else 0](tgt).float()
            base = inverse_sigmoid(reference)
            box = (
                delta + base if reference.shape[-1] == 4 else torch.cat((delta[..., :2] + base, delta[..., 2:]), -1)
            ).sigmoid()
            hidden_states.append(tgt)
            boxes.append(box)
            if self.box_refine:
                reference = box.detach()
        return hidden_states, boxes


class DeformableDetrHead(nn.Module):
    """Shared class head plus per-layer (box refinement) or shared box-delta heads."""

    def __init__(self, num_classes, embed_dim=384, num_layers=6, box_refine=True):
        super().__init__()
        self.box_refine = box_refine
        self.class_head = nn.Linear(embed_dim, num_classes + 1)
        self.bbox_heads = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, 4))
                for _ in range(num_layers if box_refine else 1)
            ]
        )
        # Boxes start at the reference point with a small size (as in the original: bias for w/h at -2).
        for head in self.bbox_heads:
            nn.init.constant_(head[-1].weight, 0.0)
            nn.init.constant_(head[-1].bias, 0.0)
            with torch.no_grad():
                head[-1].bias[2:] = -2.0

    def classify(self, hidden_states: list[torch.Tensor]) -> list[torch.Tensor]:
        return [self.class_head(h) for h in hidden_states]
