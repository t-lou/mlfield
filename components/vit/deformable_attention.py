"""Multi-scale deformable attention (Deformable DETR, arXiv:2010.04159).

Instead of attending to every key, each query samples ``num_points`` locations per head and feature level
around a reference point and mixes them with learned weights. The cost is linear in the number of tokens,
which is why Deformable DETR converges in far fewer epochs than dense-attention DETR and handles
high-resolution / multi-scale features.

Two implementations of the sampling, chosen explicitly (``impl``), never switched automatically:

* ``"kernels"`` (default): the prebuilt CUDA kernel ``kernels-community/deformable-detr`` from the Hugging Face
  hub, loaded at first use with the ``kernels`` package (``pip install kernels``). Needs network access for the
  first download (cached afterwards), CUDA tensors and a build matching the installed torch/CUDA. It downloads
  and runs prebuilt native code from the hub. Any problem raises an error that names the alternative.
* ``"torch"``: pure PyTorch (``F.grid_sample``). Runs on any device (CPU, ONNX export), but is much slower.

Shared building blocks (used by ``components.detection.deformable_transformer`` and so by DETR):

* ``ms_deform_attn_core``  - the sampling + weighted sum (dispatches on ``impl``).
* ``MSDeformAttn``         - the attention module (offset/weight/value/output projections).
* ``inverse_sigmoid``, ``sine_position_embedding_2d`` - small helpers.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

SpatialShapes = list[tuple[int, int]]  # [(H_l, W_l), ...] per feature level

DEFORMABLE_IMPLS = ("kernels", "torch")
KERNEL_REPO = "kernels-community/deformable-detr"
KERNEL_VERSION = 1  # the hub repo's only versioned branch ("v1"); hub kernels must be pinned
_FALLBACK_HINT = "To use the pure PyTorch implementation, set deformable_impl='torch' (CLI: --deformable-impl torch)."


def check_impl(impl: str) -> str:
    if impl not in DEFORMABLE_IMPLS:
        raise ValueError(f"deformable_impl must be one of {DEFORMABLE_IMPLS}, got {impl!r}")
    return impl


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


def set_deformable_impl(module: nn.Module, impl: str) -> None:
    """Explicitly select the sampling implementation of every ``MSDeformAttn`` inside ``module``."""
    check_impl(impl)
    for child in module.modules():
        if isinstance(child, MSDeformAttn):
            child.impl = impl


_KERNEL_OPS = None


def get_kernel_ops():
    """Load the hub kernel once. Raises ``RuntimeError`` (naming the explicit torch option) on any failure."""
    global _KERNEL_OPS
    if _KERNEL_OPS is not None:
        return _KERNEL_OPS
    try:
        from kernels import get_kernel
    except ImportError as error:
        raise RuntimeError(
            "deformable_impl='kernels' needs the `kernels` package (pip install kernels). " + _FALLBACK_HINT
        ) from error
    try:
        _KERNEL_OPS = get_kernel(KERNEL_REPO, version=KERNEL_VERSION)
    except Exception as error:  # download, no matching build for this torch/CUDA/GPU, ...
        raise RuntimeError(
            f"Could not load the kernel {KERNEL_REPO} (version {KERNEL_VERSION}): {error}. " + _FALLBACK_HINT
        ) from error
    return _KERNEL_OPS


def _im2col_step(batch: int, limit: int = 64) -> int:
    """The kernel processes the batch in steps of ``im2col_step``, which must divide the batch."""
    return max(step for step in range(1, min(batch, limit) + 1) if batch % step == 0)


class _KernelAttention(torch.autograd.Function):
    """Autograd wrapper around the hub kernel's forward/backward (``ops`` is passed in, so it is testable)."""

    @staticmethod
    def forward(ctx, ops, value, shapes, level_start, locations, weights, step):
        ctx.ops, ctx.step = ops, step
        ctx.save_for_backward(value, shapes, level_start, locations, weights)
        return ops.ms_deform_attn_forward(value, shapes, level_start, locations, weights, step)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        value, shapes, level_start, locations, weights = ctx.saved_tensors
        grad_value, grad_locations, grad_weights = ctx.ops.ms_deform_attn_backward(
            value, shapes, level_start, locations, weights, grad_output.contiguous(), ctx.step
        )
        return None, grad_value, None, None, grad_locations, grad_weights, None


def _ms_deform_attn_kernel(value, spatial_shapes, sampling_locations, attention_weights, ops=None):
    """Same contract as the torch core; everything is computed in fp32 (the kernel has no bf16)."""
    if ops is None:
        if not value.is_cuda:
            raise RuntimeError(
                f"deformable_impl='kernels' runs on CUDA tensors only, got {value.device}. " + _FALLBACK_HINT
            )
        ops = get_kernel_ops()
    device = value.device
    batch, _, heads, head_dim = value.shape
    shapes = torch.tensor(spatial_shapes, dtype=torch.int64, device=device)
    level_start = torch.cat((shapes.new_zeros(1), (shapes[:, 0] * shapes[:, 1]).cumsum(0)[:-1]))
    output = _KernelAttention.apply(
        ops,
        value.float().contiguous(),
        shapes,
        level_start,
        sampling_locations.float().contiguous(),
        attention_weights.float().contiguous(),
        _im2col_step(batch),
    )
    return output.view(batch, -1, heads * head_dim)


def ms_deform_attn_core_torch(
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


def ms_deform_attn_core(
    value: torch.Tensor,
    spatial_shapes: SpatialShapes,
    sampling_locations: torch.Tensor,
    attention_weights: torch.Tensor,
    impl: str = "kernels",
    max_chunk_bytes: int | None = None,
    recompute: bool = False,
) -> torch.Tensor:
    """Sampling + weighted sum with the implementation named by ``impl`` ("kernels" or "torch"), see the module
    docstring. There is no automatic fallback: ``"kernels"`` raises if it cannot run. ``max_chunk_bytes`` and
    ``recompute`` only apply to ``"torch"`` (see ``ms_deform_attn_core_torch``)."""
    if check_impl(impl) == "kernels":
        return _ms_deform_attn_kernel(value, spatial_shapes, sampling_locations, attention_weights)
    return ms_deform_attn_core_torch(
        value, spatial_shapes, sampling_locations, attention_weights, max_chunk_bytes, recompute
    )


class MSDeformAttn(nn.Module):
    """Multi-scale deformable attention.

    ``forward(query, reference_points, value_input, spatial_shapes)``:
        query:            ``(B, Nq, D)`` (content + positional embedding)
        reference_points: ``(B, Nq, levels, 2)`` normalized (x, y), or ``(B, Nq, levels, 4)`` normalized
                          (cx, cy, w, h); with boxes the sampling offsets are scaled by the box size.
        value_input:      ``(B, N, D)`` tokens of all levels concatenated.
        spatial_shapes:   ``[(H_l, W_l), ...]``.
        padding_mask:     optional ``(B, N)`` bool, True = padding (its values are zeroed).
        value_index:      optional ``(B, N)`` positions of the ``value_input`` tokens on a single-level
                          ``H * W`` grid (``H * W`` marks a padded token). The tokens of the other grid positions
                          are holes: zero value, and the output is renormalized over the samples that land on
                          present tokens, so its scale does not depend on how many tokens are present.
    """

    def __init__(
        self, embed_dim: int = 256, num_heads: int = 8, num_levels: int = 4, num_points: int = 4, impl: str = "kernels"
    ):
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        if min(num_levels, num_points) < 1:
            raise ValueError("num_levels and num_points must be positive")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.num_points = num_points
        self.low_memory = False  # set by DeTr from DetrArchConfig.low_memory (torch impl only)
        self.impl = check_impl(impl)  # DeTr overrides it from DetrArchConfig.deformable_impl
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
        value_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, num_queries, _ = query.shape
        num_tokens = value_input.shape[1]
        if len(spatial_shapes) != self.num_levels:
            raise ValueError(f"Expected {self.num_levels} feature levels, got {len(spatial_shapes)}")
        if value_index is None and num_tokens != sum(h * w for h, w in spatial_shapes):
            raise ValueError("value_input length does not match spatial_shapes")
        if value_index is not None and (self.num_levels != 1 or value_index.shape != value_input.shape[:2]):
            raise ValueError("value_index needs one level and the shape (B, N) of value_input")

        value = self.value_proj(value_input)
        if padding_mask is not None:
            value = value.masked_fill(padding_mask[..., None], 0.0)
        present = None
        if value_index is not None:  # scatter the present tokens into the grid, the rest stays zero
            total = spatial_shapes[0][0] * spatial_shapes[0][1]
            index = value_index.long()
            grid = value.new_zeros(batch, total + 1, value.shape[-1])  # slot `total` takes the padded tokens
            value = grid.scatter(1, index[..., None].expand(-1, -1, value.shape[-1]), value)[:, :total]
            present = value.new_zeros(batch, total + 1).scatter(1, index, 1.0)[:, :total]
            num_tokens = total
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

        output = ms_deform_attn_core(
            value, spatial_shapes, locations, weights, impl=self.impl, recompute=self.low_memory
        )
        if present is not None:
            output = output * self._hole_scale(present, spatial_shapes, locations, weights).to(output.dtype)
        return self.output_proj(output)

    def _hole_scale(self, present, spatial_shapes, locations, weights):
        """Per head and query: attention weight inside the map / attention weight on present tokens (0 if none),
        so that holes do not shrink the output the way zero values would. 1 without holes."""
        batch, num_tokens = present.shape
        mask = present[:, :, None, None].expand(-1, -1, self.num_heads, 1)
        aux = torch.cat((mask, torch.ones_like(mask)), dim=-1).float()  # channels: present, inside the map
        sampled = ms_deform_attn_core_torch(aux, spatial_shapes, locations, weights.float())
        sampled = sampled.view(batch, -1, self.num_heads, 2)
        on_present, inside = sampled[..., 0], sampled[..., 1]
        scale = torch.where(on_present > 1e-6, inside / on_present.clamp_min(1e-6), torch.zeros_like(inside))
        return scale.repeat_interleave(self.embed_dim // self.num_heads, dim=-1)


def _smoke_test():
    attn = MSDeformAttn(embed_dim=64, num_heads=4, num_levels=2, num_points=3, impl="torch")  # kernels: CUDA only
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
