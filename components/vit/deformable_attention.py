"""Multi-scale deformable attention (Deformable DETR, arXiv:2010.04159) in pure PyTorch.

Instead of attending to every key, each query samples ``num_points`` locations per head and feature level
around a reference point and mixes them with learned weights. The cost is linear in the number of tokens,
which is why Deformable DETR converges in far fewer epochs than dense-attention DETR and handles
high-resolution / multi-scale features. No custom CUDA kernel is needed: sampling uses ``F.grid_sample``.

Shared building blocks (used by ``components.vit.deformable_transformer`` and so by DETR):

* ``ms_deform_attn_core``  - the sampling + weighted sum.
* ``MSDeformAttn``         - the attention module (offset/weight/value/output projections).
* ``inverse_sigmoid``, ``sine_position_embedding_2d`` - small helpers.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

SpatialShapes = list[tuple[int, int]]  # [(H_l, W_l), ...] per feature level


def inverse_sigmoid(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    x = x.clamp(min=0.0, max=1.0)
    return torch.log(x.clamp(min=eps) / (1 - x).clamp(min=eps))


def sine_position_embedding_2d(
    height: int, width: int, dim: int, device=None, dtype=torch.float32, temperature: float = 10000.0
) -> torch.Tensor:
    """Normalized 2D sine/cosine embedding, returned as ``(height * width, dim)`` (row-major)."""
    if dim % 4:
        raise ValueError("dim must be divisible by 4 for a 2D sine position embedding")
    num_feats = dim // 2
    y = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) / height * 2 * math.pi
    x = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) / width * 2 * math.pi
    dim_t = torch.arange(num_feats, device=device, dtype=torch.float32)
    dim_t = temperature ** (2 * (dim_t // 2) / num_feats)
    pos_x = x[:, None] / dim_t  # (W, F)
    pos_y = y[:, None] / dim_t  # (H, F)
    pos_x = torch.stack((pos_x[:, 0::2].sin(), pos_x[:, 1::2].cos()), dim=2).flatten(1)
    pos_y = torch.stack((pos_y[:, 0::2].sin(), pos_y[:, 1::2].cos()), dim=2).flatten(1)
    pos = torch.cat(
        (pos_y[:, None, :].expand(height, width, num_feats), pos_x[None, :, :].expand(height, width, num_feats)),
        dim=-1,
    )
    return pos.reshape(height * width, dim).to(dtype)


# Upper bound for the intermediate ``(B*heads, head_dim, queries, points)`` samples of all levels. Queries are
# processed in chunks of at most this many bytes; when training, chunks are recomputed in backward instead of
# stored, which is what keeps the many-token deformable *encoder* from dominating activation memory.
MS_DEFORM_CHUNK_BYTES = 128 * 2**20


def _sample_chunk(value_levels, spatial_shapes, grids, weights):
    """grids ``(B, heads, levels, Nq, points, 2)`` in [-1, 1], weights ``(B, heads, levels, Nq, points)``."""
    batch, heads, _, num_queries, points, _ = grids.shape
    output = None
    for level in range(len(spatial_shapes)):
        sampled = F.grid_sample(
            value_levels[level],
            grids[:, :, level].reshape(batch * heads, num_queries, points, 2),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )  # (B*heads, d, Nq, points)
        weight = weights[:, :, level].reshape(batch * heads, 1, num_queries, points)
        contribution = (sampled * weight).sum(-1)  # (B*heads, d, Nq)
        output = contribution if output is None else output + contribution
    return output


def ms_deform_attn_core(
    value: torch.Tensor,
    spatial_shapes: SpatialShapes,
    sampling_locations: torch.Tensor,
    attention_weights: torch.Tensor,
    max_chunk_bytes: int | None = None,
    recompute: bool = False,
) -> torch.Tensor:
    """Bilinearly sample ``value`` at ``sampling_locations`` and sum with ``attention_weights``.

    Args:
        value: ``(B, N, heads, head_dim)`` with the ``N = sum(H_l * W_l)`` tokens of all levels concatenated.
        spatial_shapes: ``[(H_l, W_l), ...]`` of the levels, in concatenation order.
        sampling_locations: ``(B, Nq, heads, levels, points, 2)`` normalized to [0, 1] as (x, y).
            Locations outside the map contribute zero (zero padding).
        attention_weights: ``(B, Nq, heads, levels, points)``, already softmax-normalized over levels*points.
        max_chunk_bytes: memory bound for one chunk of samples (default ``MS_DEFORM_CHUNK_BYTES``).
        recompute: training only. Process queries in chunks of at most ``max_chunk_bytes`` and recompute each
            chunk in backward instead of storing it: much less activation memory for token-heavy encoders
            (e.g. 3+ levels at high resolution), at the price of one extra sampling pass and more kernel
            launches. Off by default because it is slower; without it training samples all queries at once.
            Results are identical either way. Without gradients, chunking only bounds peak memory.

    Returns:
        ``(B, Nq, heads * head_dim)``.
    """
    batch, _, heads, head_dim = value.shape
    _, num_queries, _, levels, points, _ = sampling_locations.shape
    if levels != len(spatial_shapes):
        raise ValueError("sampling_locations has a different number of levels than spatial_shapes")
    value_levels = [
        v.flatten(2).transpose(1, 2).reshape(batch * heads, head_dim, h, w).to(sampling_locations.dtype)
        for v, (h, w) in zip(value.split([h * w for h, w in spatial_shapes], dim=1), spatial_shapes)
    ]
    # one layout change for all levels: queries last, so every per-level slice is a view
    grids = (2 * sampling_locations - 1).permute(0, 2, 3, 1, 4, 5).contiguous()
    weights = attention_weights.permute(0, 2, 3, 1, 4).contiguous()

    differentiable = torch.is_grad_enabled() and (value.requires_grad or grids.requires_grad or weights.requires_grad)
    budget = MS_DEFORM_CHUNK_BYTES if max_chunk_bytes is None else max_chunk_bytes
    chunk = max(512, budget // (batch * heads * head_dim * points * levels * grids.element_size()))
    recompute = recompute and differentiable
    if chunk >= num_queries or (differentiable and not recompute):
        # training without recompute: a single pass with the largest possible kernels (fastest)
        output = _sample_chunk(value_levels, spatial_shapes, grids, weights)
    else:
        pieces = []
        for start in range(0, num_queries, chunk):
            args = (
                value_levels,
                spatial_shapes,
                grids[:, :, :, start : start + chunk],
                weights[:, :, :, start : start + chunk],
            )
            pieces.append(checkpoint(_sample_chunk, *args, use_reentrant=False) if recompute else _sample_chunk(*args))
        output = torch.cat(pieces, dim=-1)
    return output.view(batch, heads * head_dim, num_queries).transpose(1, 2).contiguous()


class MSDeformAttn(nn.Module):
    """Multi-scale deformable attention.

    ``forward(query, reference_points, value_input, spatial_shapes)``:
        query:            ``(B, Nq, D)`` (content + positional embedding)
        reference_points: ``(B, Nq, levels, 2)`` normalized (x, y), or ``(B, Nq, levels, 4)`` normalized
                          (cx, cy, w, h); with boxes the sampling offsets are scaled by the box size.
        value_input:      ``(B, N, D)`` tokens of all levels concatenated.
        spatial_shapes:   ``[(H_l, W_l), ...]``.
        padding_mask:     optional ``(B, N)`` bool, True = padding (its values are zeroed).
    """

    def __init__(self, embed_dim: int = 256, num_heads: int = 8, num_levels: int = 4, num_points: int = 4):
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        if min(num_levels, num_points) < 1:
            raise ValueError("num_levels and num_points must be positive")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.num_points = num_points
        self.low_memory = False  # set by DeTr from DetrArchConfig.low_memory
        self.sampling_offsets = nn.Linear(embed_dim, num_heads * num_levels * num_points * 2)
        self.attention_weights = nn.Linear(embed_dim, num_heads * num_levels * num_points)
        self.value_proj = nn.Linear(embed_dim, embed_dim)
        self.output_proj = nn.Linear(embed_dim, embed_dim)
        self._reset_parameters()

    def _reset_parameters(self):
        # Start with zero offsets weights and a bias that spreads each head's points in its own direction.
        nn.init.constant_(self.sampling_offsets.weight, 0.0)
        thetas = torch.arange(self.num_heads, dtype=torch.float32) * (2.0 * math.pi / self.num_heads)
        grid = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid = (grid / grid.abs().max(-1, keepdim=True)[0]).view(self.num_heads, 1, 1, 2)
        grid = grid.repeat(1, self.num_levels, self.num_points, 1)
        for point in range(self.num_points):
            grid[:, :, point, :] *= point + 1
        with torch.no_grad():
            self.sampling_offsets.bias.copy_(grid.reshape(-1))
        nn.init.constant_(self.attention_weights.weight, 0.0)
        nn.init.constant_(self.attention_weights.bias, 0.0)
        nn.init.xavier_uniform_(self.value_proj.weight)
        nn.init.constant_(self.value_proj.bias, 0.0)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.constant_(self.output_proj.bias, 0.0)

    def forward(
        self,
        query: torch.Tensor,
        reference_points: torch.Tensor,
        value_input: torch.Tensor,
        spatial_shapes: SpatialShapes,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, num_queries, _ = query.shape
        num_tokens = value_input.shape[1]
        if len(spatial_shapes) != self.num_levels:
            raise ValueError(f"Expected {self.num_levels} feature levels, got {len(spatial_shapes)}")
        if num_tokens != sum(h * w for h, w in spatial_shapes):
            raise ValueError("value_input length does not match spatial_shapes")

        value = self.value_proj(value_input)
        if padding_mask is not None:
            value = value.masked_fill(padding_mask[..., None], 0.0)
        value = value.view(batch, num_tokens, self.num_heads, self.embed_dim // self.num_heads)

        offsets = self.sampling_offsets(query).view(
            batch, num_queries, self.num_heads, self.num_levels, self.num_points, 2
        )
        weights = self.attention_weights(query).view(batch, num_queries, self.num_heads, -1)
        weights = weights.softmax(-1).view(batch, num_queries, self.num_heads, self.num_levels, self.num_points)

        # Sampling geometry stays in fp32: under bf16/fp16 autocast coordinates would be quantized to
        # roughly 0.4% / 0.05% of the image, i.e. several pixels.
        offsets = offsets.float()
        ref = reference_points.float()[:, :, None, :, None, :]  # (B, Nq, 1, L, 1, 2|4)
        if ref.shape[-1] == 2:
            # offsets are in pixels of each level: divide by (W_l, H_l) to get normalized units
            normalizer = offsets.new_tensor([[w, h] for h, w in spatial_shapes])
            locations = ref + offsets / normalizer[None, None, None, :, None, :]
        elif ref.shape[-1] == 4:
            locations = ref[..., :2] + offsets / self.num_points * ref[..., 2:] * 0.5
        else:
            raise ValueError("reference_points must end in 2 (x, y) or 4 (cx, cy, w, h) coordinates")

        output = ms_deform_attn_core(value, spatial_shapes, locations, weights, recompute=self.low_memory)
        return self.output_proj(output)


def _smoke_test():
    attn = MSDeformAttn(embed_dim=64, num_heads=4, num_levels=2, num_points=3)
    shapes = [(8, 8), (4, 4)]
    query = torch.randn(2, 10, 64)
    memory = torch.randn(2, 80, 64)
    ref2 = torch.rand(2, 10, 2, 2)
    ref4 = torch.rand(2, 10, 2, 4)
    assert attn(query, ref2, memory, shapes).shape == (2, 10, 64)
    assert attn(query, ref4, memory, shapes).shape == (2, 10, 64)
    assert sine_position_embedding_2d(5, 7, 64).shape == (35, 64)
    print("✓ MSDeformAttn smoke test passed")


if __name__ == "__main__":
    _smoke_test()
