"""Global-context modules for convolutional encoder-decoders.

Three pieces, all resolution-agnostic (no fixed-size position table):

- ``GlobalContextModule``: transformer blocks over the (small) bottleneck feature map, plus a few learned
  *scene tokens* that read the whole map, reason among themselves and write a summary back. The scene
  tokens are the cheap global channel that the decoder can query at higher resolutions.
- ``SceneFusion``: injects the scene tokens into a decoder feature map (gated cross-attention + FiLM), so
  global reasoning reaches the high-resolution stages without O((HW)^2) attention there.

Every residual branch ends in a zero-initialized layer: at initialization the modules are identity
functions, so a warm-started CNN behaves exactly as before and the global path is learned on top.
"""

import torch
import torch.nn.functional as F
from torch import nn

from components.cnn.blocks import group_norm


def _split_heads(x: torch.Tensor, heads: int) -> torch.Tensor:
    b, n, c = x.shape
    return x.reshape(b, n, heads, c // heads).transpose(1, 2)  # (B, heads, N, C / heads)


class Attention(nn.Module):
    """Multi-head attention on token sequences: self-attention, or cross-attention if ``context`` is given."""

    def __init__(self, dim: int, heads: int, context_dim: int | None = None):
        super().__init__()
        if dim % heads:
            raise ValueError(f"attention dim {dim} is not divisible by {heads} heads")
        self.heads = heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(context_dim or dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        context = x if context is None else context
        k, v = self.kv(context).chunk(2, dim=-1)
        out = F.scaled_dot_product_attention(
            _split_heads(self.q(x), self.heads), _split_heads(k, self.heads), _split_heads(v, self.heads)
        )
        return self.proj(out.transpose(1, 2).flatten(2))


class TokenBlock(nn.Module):
    """Pre-norm block: [self-attention] -> [cross-attention to ``context``] -> MLP, each residual."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0, cross: bool = False, self_attn: bool = True):
        super().__init__()
        self.self_attn = Attention(dim, heads) if self_attn else None
        self.norm_self = nn.LayerNorm(dim) if self_attn else None
        self.cross_attn = Attention(dim, heads) if cross else None
        self.norm_cross = nn.LayerNorm(dim) if cross else None
        self.norm_context = nn.LayerNorm(dim) if cross else None
        self.norm_mlp = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        if self.self_attn is not None:
            x = x + self.self_attn(self.norm_self(x))
        if self.cross_attn is not None:
            x = x + self.cross_attn(self.norm_cross(x), self.norm_context(context))
        return x + self.mlp(self.norm_mlp(x))


class GlobalContextModule(nn.Module):
    """(B, C, H, W) -> (refined (B, C, H, W), scene tokens (B, K, C)).

    Per depth step: patch tokens self-attend (long-range context), the scene tokens read the patch tokens and
    reason among themselves, and the patch tokens read the scene tokens back. ``scene_tokens=0`` gives plain
    transformer blocks and returns no scene tokens.
    """

    def __init__(self, channels: int, depth: int, heads: int, scene_tokens: int, mlp_ratio: float = 4.0):
        super().__init__()
        # Depthwise conv as position information: works at any resolution and keeps local ordering.
        self.position = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        nn.init.zeros_(self.position.weight)  # residual: the module starts as an identity function
        nn.init.zeros_(self.position.bias)
        self.blocks = nn.ModuleList(TokenBlock(channels, heads, mlp_ratio) for _ in range(depth))
        self.scene = nn.Parameter(torch.randn(1, scene_tokens, channels) * 0.02) if scene_tokens else None
        if scene_tokens:
            self.read = nn.ModuleList(TokenBlock(channels, heads, mlp_ratio, cross=True) for _ in range(depth))
            self.write = nn.ModuleList(
                TokenBlock(channels, heads, mlp_ratio, cross=True, self_attn=False) for _ in range(depth)
            )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        b, c, h, w = x.shape
        tokens = (x + self.position(x)).flatten(2).transpose(1, 2)  # (B, HW, C)
        scene = self.scene.expand(b, -1, -1) if self.scene is not None else None
        for i, block in enumerate(self.blocks):
            tokens = block(tokens)
            if scene is not None:
                scene = self.read[i](scene, tokens)  # scene tokens summarize the image
                tokens = self.write[i](tokens, scene)  # and every position sees the summary
        return tokens.transpose(1, 2).reshape(b, c, h, w), scene


class SceneFusion(nn.Module):
    """Global-to-local fusion: a decoder feature map queries the scene tokens (cross-attention) and is
    modulated by the pooled scene (FiLM). Identity at initialization."""

    def __init__(self, channels: int, scene_dim: int, heads: int):
        super().__init__()
        self.norm = group_norm(channels)
        self.norm_scene = nn.LayerNorm(scene_dim)  # scene tokens come from an un-normalized residual stream
        self.cross = Attention(channels, heads, context_dim=scene_dim)  # zero-initialized output
        self.film = nn.Linear(scene_dim, channels * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, scene: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        scene = self.norm_scene(scene)
        scale, shift = self.film(scene.mean(dim=1)).chunk(2, dim=-1)
        queries = self.norm(x).flatten(2).transpose(1, 2)  # (B, HW, C)
        context = self.cross(queries, scene).transpose(1, 2).reshape(b, c, h, w)
        return x * (1 + scale[..., None, None]) + shift[..., None, None] + context
