"""Transformer block with deformable self-attention on the 2D patch grid (the counterpart of ``VitBlock``).

Instead of attending to all N patches, every patch samples ``num_points`` locations per head around its own grid
position (bilinearly, with learned offsets and attention weights; Deformable DETR, arXiv:2010.04159, with a single
feature level). Cost and memory are linear in N, which matters for high resolutions and small patches.

Differences to ``VitBlock``:

* Patch tokens cannot see the CLS token (it has no position on the grid). The CLS token is a global query: it
  attends densely to all tokens, so it still summarizes the image. Global information reaches the patches only
  through the growing receptive field of stacked blocks.
* Token subsets (MAE-style masking, JEPA context blocks, padding) are handled as *holes* in the grid: a missing
  patch has value zero and the attention output is renormalized over the samples that fall on present patches
  (see ``MSDeformAttn``), so the activation scale does not depend on how many patches are visible.
* There is no attention matrix: no ``attn_drop`` and no ``get_attention``.
"""

from functools import lru_cache

import torch
import torch.nn as nn
import torch.nn.functional as F

from components.vit.deformable_attention import MSDeformAttn
from components.vit.vit_block import DropPath, get_act_layer, get_norm_layer


@lru_cache(maxsize=32)
def grid_centers(height: int, width: int, device: str) -> torch.Tensor:
    """Normalized (x, y) centers of the patches of a ``height x width`` grid, row-major: ``(H * W, 2)``."""
    ys, xs = torch.meshgrid(
        (torch.arange(height, dtype=torch.float32, device=device) + 0.5) / height,
        (torch.arange(width, dtype=torch.float32, device=device) + 0.5) / width,
        indexing="ij",
    )
    return torch.stack((xs, ys), dim=-1).reshape(height * width, 2)


class DeformableVitBlock(nn.Module):
    """Pre-norm block: deformable self-attention (+ dense CLS query) and an MLP, with stochastic depth.

    ``forward(x, padding_mask=None, grid_hw=..., grid_index=None)``:
        x:            ``(B, T, D)`` tokens, the CLS token first if ``has_cls``.
        padding_mask: optional ``(B, T)`` bool, True = padded token (ignored as key/value, zeroed in the output).
        grid_hw:      ``(H, W)`` patch grid of the image (required).
        grid_index:   ``(B, T - has_cls)`` patch-grid positions of the patch tokens when only a subset of the
                      patches is present; ``None`` means all ``H * W`` patches in row-major order.
    """

    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        proj_drop=0.0,
        drop_path=0.0,
        qkv_bias=False,
        norm_layer="LayerNorm",
        act_layer="GELU",
        num_points=4,
        impl="kernels",
        has_cls=True,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.has_cls = has_cls

        norm_cls = get_norm_layer(norm_layer)
        act_cls = get_act_layer(act_layer)

        self.norm1 = norm_cls(dim)
        self.attn = MSDeformAttn(dim, num_heads, num_levels=1, num_points=num_points, impl=impl)
        if has_cls:
            # dense attention of the CLS query over all tokens
            self.cls_q = nn.Linear(dim, dim, bias=qkv_bias)
            self.cls_kv = nn.Linear(dim, 2 * dim, bias=qkv_bias)
            self.cls_proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        hidden_dim = int(dim * mlp_ratio)
        self.norm2 = norm_cls(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            act_cls(),
            nn.Dropout(proj_drop),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(proj_drop),
        )

    def _cls_attention(self, h, padding_mask):
        batch, tokens, dim = h.shape
        q = self.cls_q(h[:, :1]).view(batch, 1, self.num_heads, self.head_dim).transpose(1, 2)
        k, v = self.cls_kv(h).view(batch, tokens, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        mask = ~padding_mask.to(torch.bool)[:, None, None, :] if padding_mask is not None else None
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)  # (B, heads, 1, head_dim)
        return self.cls_proj(out.transpose(1, 2).reshape(batch, 1, dim))

    def forward(self, x, padding_mask=None, grid_hw=None, grid_index=None):
        if grid_hw is None:
            raise ValueError("DeformableVitBlock needs grid_hw, the (H, W) patch grid of the image")
        height, width = grid_hw
        total = height * width
        batch = x.shape[0]
        num_cls = 1 if self.has_cls else 0

        h = self.norm1(x)
        patches = h[:, num_cls:]
        centers = grid_centers(height, width, str(x.device))
        if grid_index is None:
            if patches.shape[1] != total or padding_mask is not None:
                raise ValueError("Without grid_index all H*W patches must be present and unpadded")
            reference = centers[None, :, None, :].expand(batch, -1, -1, -1)
            value_index = None
        else:
            if grid_index.shape != patches.shape[:2]:
                raise ValueError("grid_index must have shape (B, number of patch tokens)")
            index = grid_index.long()
            reference = centers[index.clamp(0, total - 1)][:, :, None, :]
            padded = padding_mask[:, num_cls:] if padding_mask is not None else None
            value_index = index.masked_fill(padded, total) if padded is not None else index

        out = self.attn(patches, reference, patches, [(height, width)], value_index=value_index)
        if self.has_cls:
            out = torch.cat([self._cls_attention(h, padding_mask), out], dim=1)
        x = x + self.drop_path(self.proj_drop(out))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        if padding_mask is not None:
            x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        return x
