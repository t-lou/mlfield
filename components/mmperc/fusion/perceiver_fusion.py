from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from components.definitions.mmperc_params import MmpercParams
from components.vit.position_embedding import PosEmbdCache

# =========================================================================== #
# Perceiver / Perceiver IO fusion.
#
# Reference points (Jaegle et al. 2021, "Perceiver" and "Perceiver IO"):
#   * layer norm on the inputs of every cross-attention (query AND key/value side)
#   * the first cross-attention is NOT weight-shared with later ones, later
#     cross-attentions and the latent transformers are shared
#   * latent array: truncated normal, std 0.02
#   * every attention block is followed by a (LN -> Linear -> GELU -> Linear) block
#   * Perceiver IO decoder: one query per output element (position encoding,
#     input-derived features, learned embedding), cross-attention into the latents,
#     residual from the query, then an MLP
# Deliberate deviations kept because they help here (see class docstrings):
#   * learned logit scale per attention (balances very different token counts)
#   * modality embeddings added (instead of channel padding)
#   * sin/cos grid positions added to tokens, Fourier features only for coordinates
# =========================================================================== #


# --------------------------------------------------------------------------- #
# Token containers / helpers
# --------------------------------------------------------------------------- #


@dataclass
class TokenSet:
    """A modality input that is more than a bare tensor.

    feats:  (B, N, C) token features
    coords: (B, N, D) continuous coordinates (metres, ray directions, ...), needed for "points" modalities
    mask:   (B, N) bool, True = valid token (padding is False), None = all valid
    hw:     (H, W) grid shape of the tokens, for "seq" modalities (overrides the per-call spatial hint)
    geo_valid: (B,) bool, optional. For "seq" modalities with `geo_dim > 0`: False marks samples whose `coords`
            (camera ray features) must be ignored, e.g. a rig without calibration. None = all samples valid.
    """

    feats: Tensor
    coords: Tensor | None = None
    mask: Tensor | None = None
    hw: tuple[int, int] | None = None
    geo_valid: Tensor | None = None


def pad_point_batch(
    feat: Tensor,
    coord: Tensor,
    batch: Tensor | None = None,
    offset: Tensor | None = None,
    max_points: int | None = None,
    shuffle: bool = True,
    generator: torch.Generator | None = None,
    batch_size: int | None = None,
) -> TokenSet:
    """Flat point/voxel features (N, C) + coords (N, D) -> padded TokenSet (B, Nmax, ...).

    Fits PTv3 / Pointcept style outputs: pass either `batch` (N,) sample indices or `offset` (B,) cumulative counts.

    max_points=None : pad to the largest sample (one host sync).
    With `offset` (or `batch` + `batch_size`) and max_points set, the whole call is free of host syncs.
    max_points=K    : every sample is cut / padded to exactly K tokens, no host sync. Overflow is dropped randomly
                      when shuffle=True (PTv3 order is spatially coherent, a plain cut would drop a whole region);
                      with shuffle=False the first K tokens in the given order are kept (deterministic eval).
    """
    if (batch is None) == (offset is None):
        raise ValueError("pass exactly one of `batch` or `offset`")
    n = feat.shape[0]
    device = feat.device
    if batch is None:
        # offset[-1] must equal n. bucketize + diff instead of repeat_interleave/bincount: no host sync
        offset = offset.long()
        batch = torch.bucketize(torch.arange(n, device=device), offset, right=True)
        bsz = offset.numel()
        counts = torch.diff(offset, prepend=offset.new_zeros(1))
    else:
        bsz = batch_size if batch_size is not None else int(batch.max().item()) + 1
        counts = torch.zeros(bsz, dtype=torch.long, device=device).scatter_add_(0, batch, torch.ones_like(batch))
    n_max = int(counts.max().item()) if max_points is None else int(max_points)

    if shuffle and max_points is not None:
        perm = torch.randperm(n, generator=generator, device=device)
        order = perm[torch.argsort(batch[perm], stable=True)]
    else:
        order = torch.argsort(batch, stable=True)
    b_sorted = batch[order]
    starts = torch.cumsum(counts, 0) - counts
    rank = torch.arange(n, device=device) - starts[b_sorted]
    rank = torch.where(rank < n_max, rank, torch.full_like(rank, n_max))  # overflow -> dummy slot n_max

    feats = feat.new_zeros(bsz, n_max + 1, feat.shape[-1])
    coords = coord.new_zeros(bsz, n_max + 1, coord.shape[-1])
    mask = torch.zeros(bsz, n_max + 1, dtype=torch.bool, device=device)
    feats[b_sorted, rank] = feat[order]
    coords[b_sorted, rank] = coord[order]
    mask[b_sorted, rank] = True
    mask[:, n_max] = False
    return TokenSet(feats[:, :n_max], coords[:, :n_max], mask[:, :n_max])


def scatter_points_to_bev(
    feat: Tensor,
    xy: Tensor,
    batch: Tensor,
    batch_size: int,
    grid_hw: tuple[int, int],
    extent: tuple[tuple[float, float], tuple[float, float]],
    reduce: Literal["mean", "max"] = "mean",
) -> Tensor:
    """Pillarize flat point/voxel features (N, C) onto a (B, C, H, W) BEV grid.

    xy is (N, 2) in metres, extent = ((x_min, y_min), (x_max, y_max)); x maps to W, y to H.
    Points outside the extent are dropped. Empty cells are 0. No host sync.
    """
    (x0, y0), (x1, y1) = extent
    h, w = grid_hw
    c = feat.shape[-1]
    ix = ((xy[:, 0] - x0) / (x1 - x0) * w).floor().long()
    iy = ((xy[:, 1] - y0) / (y1 - y0) * h).floor().long()
    valid = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    dummy = batch_size * h * w
    idx = torch.where(valid, (batch * h + iy) * w + ix, torch.full_like(ix, dummy))

    out = feat.new_zeros(dummy + 1, c)
    if reduce == "mean":
        out.index_add_(0, idx, feat)
        cnt = feat.new_zeros(dummy + 1, 1).index_add_(0, idx, feat.new_ones(idx.numel(), 1))
        out = out / cnt.clamp(min=1)
    elif reduce == "max":
        out.scatter_reduce_(0, idx.unsqueeze(1).expand(-1, c), feat, "amax", include_self=False)
    else:
        raise ValueError(f"unknown reduce '{reduce}'")
    return out[:dummy].view(batch_size, h, w, c).permute(0, 3, 1, 2).contiguous()


# --------------------------------------------------------------------------- #
# Generic attention / FFN building blocks
# --------------------------------------------------------------------------- #


class CrossAttention(nn.Module):
    """Multi-head cross-attention on top of F.scaled_dot_product_attention.

    Perceiver: the key/value input is layer-normed (`kv_norm`, default on). The caller layer-norms the query side.
    Deviation from the paper (kept): a learned positive logit scale on the queries (`logit_scale_init`). It lets
    the model calibrate how peaked attention is when the modalities have very different token counts. Stored as a
    log so it cannot become negative.
    """

    def __init__(self, dim, num_heads, dropout=0.0, kv_dim=None, logit_scale_init=1.0, kv_norm: bool = True):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        kv_dim = kv_dim if kv_dim is not None else dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dropout_p = dropout
        self.log_logit_scale = nn.Parameter(torch.tensor(math.log(logit_scale_init)))

        self.kv_norm = nn.LayerNorm(kv_dim) if kv_norm else nn.Identity()
        self.q_proj = nn.Linear(dim, dim)
        self.kv_proj = nn.Linear(kv_dim, 2 * dim)  # rows [0:dim] = keys, [dim:2dim] = values: one GEMM
        self.out_proj = nn.Linear(dim, dim)

    @property
    def logit_scale(self) -> Tensor:
        return self.log_logit_scale.exp()

    def project_kv(self, kv_in: Tensor) -> tuple[Tensor, Tensor]:
        """(B, N, kv_dim) -> k, v of shape (B, H, N, Dh). Reusable across calls that share these weights."""
        B, N, _ = kv_in.shape
        kv = self.kv_proj(self.kv_norm(kv_in)).view(B, N, 2, self.num_heads, self.head_dim)
        return kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)

    def forward(
        self,
        q_in: Tensor,
        kv_in: Tensor | None = None,
        training: bool | None = None,
        key_mask: Tensor | None = None,
        kv: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        """
        key_mask: (B, N) bool, True = attend. A sample without any valid key falls back to attending to all keys
                  (instead of producing NaN).
        kv:       precomputed project_kv(kv_in); kv_in is ignored when given.
        """
        if training is None:
            training = self.training
        B, Nq, _ = q_in.shape
        H, Dh = self.num_heads, self.head_dim
        if kv is None:
            if kv_in is None:
                raise ValueError("either kv_in or kv must be given")
            kv = self.project_kv(kv_in)
        k, v = kv

        # the learned logit scale is folded into the (tiny) q weights instead of scaling the (large) q activations
        s = self.logit_scale
        q = F.linear(q_in, self.q_proj.weight * s, self.q_proj.bias * s).view(B, Nq, H, Dh).transpose(1, 2)

        attn_mask = None
        if key_mask is not None:
            key_mask = key_mask | ~key_mask.any(dim=-1, keepdim=True)
            attn_mask = key_mask[:, None, None, :]

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout_p if training else 0.0
        )
        out = out.transpose(1, 2).reshape(B, Nq, H * Dh)
        return self.out_proj(out)


class FeedForward(nn.Module):
    """
    Simple 2-layer MLP with GELU activation, used in the Perceiver latent self-attention stack.
    """

    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * mult),
            nn.GELU(),
            nn.Linear(dim * mult, dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class LatentSelfAttentionLayer(nn.Module):
    """
    One pre-norm transformer layer used inside the latent self-attention stack.
    Cost is O(M^2 * C) with M = num_latents, which is negligible next to the
    O(M * N_input * C) encode cross-attention as long as M stays small (16-64).
    """

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = CrossAttention(dim, num_heads, dropout, kv_norm=False)  # q=kv=norm1(latents)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim)

    def forward(self, latents: Tensor, training: bool | None = None) -> Tensor:
        x = self.norm1(latents)
        latents = latents + self.attn(x, x, training=training)
        latents = latents + self.ffn(self.norm2(latents))
        return latents


class PerceiverCrossBlock(nn.Module):
    """latents <- latents + CrossAttn(LN(latents), LN(tokens));  latents <- latents + MLP(LN(latents))."""

    def __init__(
        self, dim: int, num_heads: int, dropout: float = 0.0, logit_scale_init: float = 1.0, ffn_mult: int = 4
    ):
        super().__init__()
        self.norm_latent = nn.LayerNorm(dim)
        self.attn = CrossAttention(dim, num_heads, dropout, logit_scale_init=logit_scale_init, kv_norm=True)
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim, ffn_mult)

    def forward(
        self,
        latents: Tensor,
        tokens: Tensor | None = None,
        key_mask: Tensor | None = None,
        kv: tuple[Tensor, Tensor] | None = None,
        training: bool | None = None,
    ) -> Tensor:
        latents = latents + self.attn(self.norm_latent(latents), tokens, training=training, key_mask=key_mask, kv=kv)
        return latents + self.ffn(self.norm_ffn(latents))


class PerceiverCore(nn.Module):
    """Latent array + `depth` x (cross-attention into all tokens, then `num_self_attends_per_block` latent layers).

    share_weights=True follows the Perceiver paper: the first cross-attention keeps its own weights, all later
    cross-attentions share one set, and the latent transformer is shared across all blocks. The key/value projection
    of the (large) token set is then computed once and reused by every shared cross-attention, which removes the
    dominant cost of the later blocks (set `cache_shared_kv=False` to disable, e.g. for A/B tests).
    """

    def __init__(
        self,
        dim: int,
        num_latents: int = 32,
        num_heads: int = 8,
        depth: int = 2,
        num_self_attends_per_block: int = 1,
        share_weights: bool = False,
        dropout: float = 0.1,
        cross_logit_scale_init: float = 1.0,
        out_norm: bool = False,
        latent_init_std: float = 0.02,
    ):
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be >= 1")
        self.dim = dim
        self.depth = depth
        self.share_weights = share_weights
        self.cache_shared_kv = True

        self.latents = nn.Parameter(torch.empty(1, num_latents, dim))
        nn.init.trunc_normal_(self.latents, std=latent_init_std, a=-2.0, b=2.0)

        n_cross = 1 if (not share_weights and depth == 1) else (2 if share_weights and depth > 1 else depth)
        self.cross_blocks = nn.ModuleList(
            [
                PerceiverCrossBlock(dim, num_heads, dropout, logit_scale_init=cross_logit_scale_init)
                for _ in range(n_cross)
            ]
        )
        n_self_sets = 1 if share_weights else depth
        self.self_blocks = nn.ModuleList(
            [
                nn.ModuleList(
                    [LatentSelfAttentionLayer(dim, num_heads, dropout) for _ in range(num_self_attends_per_block)]
                )
                for _ in range(n_self_sets)
            ]
        )
        self.norm_out = nn.LayerNorm(dim) if out_norm else None

    def _cross_idx(self, i: int) -> int:
        return min(i, 1) if self.share_weights else i

    def _self_idx(self, i: int) -> int:
        return 0 if self.share_weights else i

    def forward(self, tokens: Tensor, key_mask: Tensor | None = None) -> Tensor:
        """tokens: (B, N, dim), key_mask: (B, N) bool or None  ->  latents (B, M, dim)"""
        B = tokens.shape[0]
        latents = self.latents.expand(B, -1, -1)
        kv_cache: dict[int, tuple[Tensor, Tensor]] = {}
        for i in range(self.depth):
            ci = self._cross_idx(i)
            blk = self.cross_blocks[ci]
            kv = None
            if self.share_weights and ci == 1 and self.cache_shared_kv:
                if ci not in kv_cache:
                    kv_cache[ci] = blk.attn.project_kv(tokens)
                kv = kv_cache[ci]
            latents = blk(latents, tokens, key_mask=key_mask, kv=kv)
            for layer in self.self_blocks[self._self_idx(i)]:
                latents = layer(latents)
        if self.norm_out is not None:
            latents = self.norm_out(latents)
        return latents


# --------------------------------------------------------------------------- #
# Modality registry: this is the extensibility hook. Adding a new sensor
# (radar, lidar, future cameras, ...) is a one-line `add_modality` call plus
# passing the tensor into `forward(inputs={...})` — no other code changes.
#
#   kind="grid"   (B, C, H, W) feature map, e.g. a BEV grid
#   kind="seq"    (B, N, C) tokens, optionally on an (h, w) grid (ViT patch tokens). `num_prefix_tokens`
#                 leading tokens (CLS / registers) get a learned embedding instead of a grid position.
#   kind="points" TokenSet(feats (B,N,C), coords (B,N,D), mask) with continuous coordinates, e.g. PTv3 voxels/points
#                 (see pad_point_batch) or camera tokens with ray directions (coord_dim=6, PETR-style).
#                 Coordinates are encoded with Perceiver Fourier features, so no grid is needed.
# --------------------------------------------------------------------------- #


@dataclass
class ModalitySpec:
    name: str
    in_channels: int
    kind: Literal["grid", "seq", "points"]
    # for "seq" modalities whose tokens correspond to an (h, w) grid (e.g. a camera
    # feature map flattened to tokens), pass a fixed shape here, or leave None and
    # supply cam_hw-style spatial hints per-call via forward(spatial_hints=...).
    grid_shape: tuple[int, int] | None = None
    pool_stride: int = 1
    num_prefix_tokens: int = 0
    coord_dim: int = 3
    # ((min_0, .., min_D-1), (max_0, .., max_D-1)); coordinates are mapped to [-1, 1] before the Fourier encoding
    coord_range: tuple[tuple[float, ...], tuple[float, ...]] | None = None
    num_fourier_bands: int = 16
    # highest Fourier frequency in cycles over the normalized range; ~ range / (2 * smallest cell size)
    max_freq: float = 64.0
    # Optional geometry for "seq" modalities (e.g. camera ray features from camera_geometry.ray_features).
    # geo_dim > 0 adds a zero-initialised, gated Fourier embedding of TokenSet.coords to the grid tokens. Without
    # coords (no calibration) the modality behaves exactly like a plain grid sequence. geo_dropout randomly
    # ignores the geometry per sample while training so the model also works, and stays calibrated, without it.
    geo_dim: int = 0
    geo_num_bands: int = 8
    geo_max_freq: float = 16.0
    geo_dropout: float = 0.0
    # share the geometry -> embedding projection between all modalities with the same geo settings (a ray direction
    # means the same for every camera); each modality keeps its own gate, i.e. its own learned trust in the geometry
    geo_share: bool = True


class FourierFeatures(nn.Module):
    """Perceiver Fourier position features: [x, sin(pi f_k x), cos(pi f_k x)], f_k log-spaced in [1, max_freq]."""

    def __init__(self, coord_dim: int, num_bands: int, max_freq: float):
        super().__init__()
        freqs = torch.logspace(0.0, math.log10(max_freq), num_bands) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)
        self.out_dim = coord_dim * (2 * num_bands + 1)

    def forward(self, c: Tensor) -> Tensor:
        c = c.float().unsqueeze(-1)  # (..., D, 1)
        a = c * self.freqs
        return torch.cat([c, a.sin(), a.cos()], dim=-1).flatten(-2)


class ModalityEncoder(nn.Module):
    """Projects a single modality's raw tokens into the shared latent width,
    adds positional encoding + a learned modality-type embedding (so the
    latents can tell tokens from different sensors apart, Perceiver-IO style),
    and flattens grid modalities into a token sequence."""

    def __init__(
        self,
        spec: ModalitySpec,
        latent_dim: int,
        pos_cache: PosEmbdCache,
        modality_index: int,
        geo_proj: nn.Linear | None = None,
    ):
        super().__init__()
        self.spec = spec
        self.proj = nn.Linear(spec.in_channels, latent_dim)
        # Learned per-modality embedding, added on top of positional encoding.
        self.modality_embed = nn.Parameter(torch.randn(1, 1, latent_dim) * latent_dim**-0.5)
        self._pos_cache = pos_cache
        self._modality_index = modality_index

        if spec.kind == "points":
            self.fourier = FourierFeatures(spec.coord_dim, spec.num_fourier_bands, spec.max_freq)
            self.pos_proj = nn.Linear(self.fourier.out_dim, latent_dim)
            if spec.coord_range is not None:
                lo = torch.tensor(spec.coord_range[0], dtype=torch.float32)
                hi = torch.tensor(spec.coord_range[1], dtype=torch.float32)
                if lo.numel() != spec.coord_dim or hi.numel() != spec.coord_dim:
                    raise ValueError(f"{spec.name}: coord_range must have coord_dim={spec.coord_dim} entries")
                self.register_buffer("coord_lo", lo, persistent=False)
                self.register_buffer("coord_scale", 2.0 / (hi - lo), persistent=False)
            else:
                self.coord_lo = None
                self.coord_scale = None
        else:
            self.pos_scale = nn.Parameter(torch.tensor(1.0))
            if spec.geo_dim > 0:
                if spec.kind != "seq":
                    raise ValueError(f"{spec.name}: geo_dim only applies to 'seq' modalities")
                self.geo_fourier = FourierFeatures(spec.geo_dim, spec.geo_num_bands, spec.geo_max_freq)
                self.geo_proj = geo_proj if geo_proj is not None else nn.Linear(self.geo_fourier.out_dim, latent_dim)
                self.geo_gate = nn.Parameter(torch.zeros(()))  # identity at init, the model opts in to the geometry
            if spec.num_prefix_tokens > 0:
                if spec.kind != "seq":
                    raise ValueError(f"{spec.name}: num_prefix_tokens only applies to 'seq' modalities")
                self.prefix_embed = nn.Parameter(torch.randn(1, spec.num_prefix_tokens, latent_dim) * latent_dim**-0.5)

    def forward(self, x: Tensor | TokenSet, spatial_hint: tuple[int, int] | None = None) -> Tensor:
        return self.encode(x, spatial_hint)[0]

    def _project(self, x: Tensor) -> Tensor:
        # proj(x) + modality_embed without a full-size elementwise pass: the embedding rides on the bias
        return F.linear(x, self.proj.weight, self.proj.bias + self.modality_embed.view(-1))

    def _encode_grid(self, feats: Tensor, hw: tuple[int, int] | None, flattened: bool) -> Tensor:
        """``feats`` (B, C, H, W), or ``flattened`` (B, H*W, C) with ``hw``."""
        spec = self.spec
        if flattened:
            # pre-flattened grid (B, H*W, C) + hw, lets the caller flatten a BEV map once and reuse it
            if hw is None or feats.shape[1] != hw[0] * hw[1]:
                raise ValueError(f"{spec.name}: a flattened grid TokenSet needs hw=(H, W) with H*W tokens")
            H, W = hw
            flat = feats
            if spec.pool_stride > 1:
                grid = flat.transpose(1, 2).reshape(flat.shape[0], flat.shape[2], H, W)
                grid = F.avg_pool2d(grid, kernel_size=spec.pool_stride, stride=spec.pool_stride)
                H, W = grid.shape[-2], grid.shape[-1]
                flat = grid.flatten(2).transpose(1, 2)
        else:
            B, C, H, W = feats.shape
            if spec.pool_stride > 1:
                feats = F.avg_pool2d(feats, kernel_size=spec.pool_stride, stride=spec.pool_stride)
                H, W = feats.shape[-2], feats.shape[-1]
            flat = feats.flatten(2).transpose(1, 2)
        tokens = self._project(flat)  # (B, HW, C)
        pos = self._pos_cache.get_2d(H, W, tokens.shape[-1], tokens.device, tokens.dtype)
        return tokens + self.pos_scale * pos.unsqueeze(0)

    def _pool_seq(self, feats: Tensor, hw: tuple[int, int] | None, mask: Tensor | None):
        """Average-pool the token grid of a 'seq' modality; returns (feats, hw)."""
        spec = self.spec
        B, N, C = feats.shape
        if spec.num_prefix_tokens > 0 or mask is not None:
            raise ValueError(f"{spec.name}: pool_stride>1 is not supported with prefix tokens or masks")
        assert hw is not None, (
            f"{spec.name}: pool_stride>1 on a 'seq' modality requires a known "
            f"grid_shape or spatial_hint to reshape tokens before pooling"
        )
        assert hw[0] * hw[1] == N, f"{spec.name}: grid_shape {hw} does not match N={N}"
        grid = feats.transpose(1, 2).reshape(B, C, hw[0], hw[1])  # (B, N, C) -> (B, C, h, w)
        grid = F.avg_pool2d(grid, kernel_size=spec.pool_stride, stride=spec.pool_stride)
        return grid.flatten(2).transpose(1, 2), (grid.shape[-2], grid.shape[-1])  # (B, N', C)

    def _encode_seq(
        self,
        feats: Tensor,
        coords: Tensor | None,
        mask: Tensor | None,
        hw: tuple[int, int] | None,
        geo_valid: Tensor | None,
    ) -> Tensor:
        """``feats`` (B, k + N, C): ``k`` prefix tokens followed by the grid tokens."""
        spec = self.spec
        B, N, _ = feats.shape
        k = spec.num_prefix_tokens
        hw = hw if hw is not None else spec.grid_shape
        if spec.pool_stride > 1:
            feats, hw = self._pool_seq(feats, hw, mask)
            N = feats.shape[1]
        tokens = self._project(feats)
        n_grid = N - k
        if hw is not None:
            if hw[0] * hw[1] != n_grid:
                raise ValueError(
                    f"{spec.name}: spatial hint {tuple(hw)} does not match {n_grid} tokens "
                    f"({N} tokens - {k} prefix tokens); set num_prefix_tokens for CLS/register tokens"
                )
            pos = self._pos_cache.get_2d(hw[0], hw[1], tokens.shape[-1], feats.device, tokens.dtype)
        else:
            pos = self._pos_cache.get_1d(n_grid, tokens.shape[-1], feats.device, tokens.dtype)
        tokens_grid = tokens[:, k:] + self.pos_scale * pos.unsqueeze(0)
        if spec.geo_dim > 0:
            tokens_grid = self._add_geometry(tokens_grid, coords, geo_valid, B)
        return tokens_grid if k == 0 else torch.cat([tokens[:, :k] + self.prefix_embed, tokens_grid], dim=1)

    def _add_geometry(self, tokens_grid: Tensor, coords: Tensor | None, geo_valid: Tensor | None, B: int) -> Tensor:
        spec = self.spec
        n_grid = tokens_grid.shape[1]
        if coords is None:
            if self.training and torch.is_grad_enabled():
                # no calibration in this batch: touch the geometry parameters with an exact zero so that DDP does not
                # flag them as unused (gradient is zero, not None)
                tokens_grid = tokens_grid + 0.0 * (
                    self.geo_gate + self.geo_proj.weight.sum() + self.geo_proj.bias.sum()
                )
            return tokens_grid
        if coords.shape[-1] != spec.geo_dim or coords.shape[:2] != (B, n_grid):
            raise ValueError(
                f"{spec.name}: geometry coords {tuple(coords.shape)} must be (B={B}, {n_grid} grid tokens, "
                f"geo_dim={spec.geo_dim})"
            )
        if self.training and spec.geo_dropout > 0.0:
            keep = torch.rand(B, device=tokens_grid.device) >= spec.geo_dropout
            geo_valid = keep if geo_valid is None else (geo_valid & keep)
        geo = self.geo_proj(self.geo_fourier(coords)).to(tokens_grid.dtype)
        if geo_valid is not None:
            geo = geo * geo_valid.view(-1, 1, 1).to(geo.dtype)
        return tokens_grid + self.geo_gate * geo

    def _encode_points(self, feats: Tensor, coords: Tensor | None) -> Tensor:
        spec = self.spec
        if coords is None:
            raise ValueError(f"{spec.name}: 'points' modalities need a TokenSet with coords")
        if coords.shape[-1] != spec.coord_dim or coords.shape[:2] != feats.shape[:2]:
            raise ValueError(
                f"{spec.name}: coords {tuple(coords.shape)} do not match feats {tuple(feats.shape)} "
                f"and coord_dim={spec.coord_dim}"
            )
        c = coords.float()
        if self.coord_lo is not None:
            c = (c - self.coord_lo) * self.coord_scale - 1.0
        return self._project(feats) + self.pos_proj(self.fourier(c))

    def encode(self, x: Tensor | TokenSet, spatial_hint: tuple[int, int] | None = None) -> tuple[Tensor, Tensor | None]:
        """-> tokens (B, N, latent_dim), key mask (B, N) bool or None"""
        spec = self.spec
        mask = None
        coords = None
        hw = spatial_hint
        geo_valid = None
        if isinstance(x, TokenSet):
            feats, coords, mask, geo_valid = x.feats, x.coords, x.mask, x.geo_valid
            if x.hw is not None:
                hw = x.hw
        else:
            feats = x

        if spec.kind == "grid":
            tokens = self._encode_grid(feats, hw, flattened=isinstance(x, TokenSet))
        elif spec.kind == "seq":
            tokens = self._encode_seq(feats, coords, mask, hw, geo_valid)
        else:
            tokens = self._encode_points(feats, coords)

        if mask is not None and mask.shape != tokens.shape[:2]:
            raise ValueError(f"{spec.name}: mask {tuple(mask.shape)} does not match tokens {tuple(tokens.shape[:2])}")
        return tokens, mask


class ModalityRegistry(nn.Module):
    """Owns one ModalityEncoder per registered modality and turns a dict of inputs into one token sequence."""

    def __init__(self, modalities: list[ModalitySpec], dim: int):
        super().__init__()
        self.dim = dim
        self._pos_cache = PosEmbdCache()
        self.modality_encoders = nn.ModuleDict()
        self.geo_projs = nn.ModuleDict()  # shared geometry projections, one per (geo_dim, bands, max_freq)
        for spec in modalities:
            self.add_modality(spec)

    def add_modality(self, spec: ModalitySpec) -> None:
        """Register an additional input modality after construction."""
        if spec.name in self.modality_encoders:
            raise ValueError(f"modality '{spec.name}' is already registered")
        geo_proj = None
        if spec.geo_dim > 0 and spec.geo_share:
            key = f"d{spec.geo_dim}_b{spec.geo_num_bands}_f{str(spec.geo_max_freq).replace('.', 'p')}"
            if key not in self.geo_projs:
                self.geo_projs[key] = nn.Linear(spec.geo_dim * (2 * spec.geo_num_bands + 1), self.dim)
            geo_proj = self.geo_projs[key]
        self.modality_encoders[spec.name] = ModalityEncoder(
            spec, self.dim, self._pos_cache, len(self.modality_encoders), geo_proj=geo_proj
        )

    def encode_with_mask(
        self,
        inputs: dict[str, Tensor | TokenSet | None],
        spatial_hints: dict[str, tuple[int, int]] | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """
        Runs every registered modality present in `inputs` through its encoder and concatenates the resulting
        token sequences. Registered modalities that are absent (or None), e.g. a sensor that is temporarily
        unavailable, are skipped. Inputs that were never registered raise a KeyError instead of being dropped.

        Returns (tokens (B, N_total, dim), key mask (B, N_total) bool or None when every token is valid).
        """
        spatial_hints = spatial_hints or {}
        unknown = [n for n in inputs if n not in self.modality_encoders]
        if unknown:
            raise KeyError(f"unregistered modalities {unknown}; registered: {list(self.modality_encoders.keys())}")
        chunks, masks = [], []
        for name, encoder in self.modality_encoders.items():
            if inputs.get(name) is None:
                continue
            tok, m = encoder.encode(inputs[name], spatial_hints.get(name))
            chunks.append(tok)
            masks.append(m)
        if not chunks:
            raise ValueError("ModalityRegistry.encode: no registered modality found in `inputs`")
        tokens = torch.cat(chunks, dim=1)  # (B, N_total, dim)
        if all(m is None for m in masks):
            return tokens, None
        full = [
            torch.ones(t.shape[:2], dtype=torch.bool, device=t.device) if m is None else m
            for t, m in zip(chunks, masks)
        ]
        return tokens, torch.cat(full, dim=1)

    def encode(
        self,
        inputs: dict[str, Tensor | TokenSet | None],
        spatial_hints: dict[str, tuple[int, int]] | None = None,
    ) -> Tensor:
        return self.encode_with_mask(inputs, spatial_hints)[0]


# --------------------------------------------------------------------------- #
# Output heads (Perceiver IO decoders): the other extensibility hook. New outputs (per-camera predictions,
# auxiliary heads, ...) are additional named heads reading from the same latents.
# --------------------------------------------------------------------------- #


class OutputQueryHead(nn.Module):
    """
    Perceiver IO decoder for a small set of learned queries: LN(query) cross-attends into the latents
    (latents are layer-normed on the key/value side), residual from the query, MLP, then a linear head.
    `num_queries=1` + a linear head is the global read-out (e.g. FiLM parameters).
    """

    def __init__(
        self, dim: int, out_dim: int, num_heads: int, num_queries: int = 1, dropout: float = 0.0, logit_scale_init=1.0
    ):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, num_queries, dim) * dim**-0.5)
        self.norm_q = nn.LayerNorm(dim)
        self.attn = CrossAttention(dim, num_heads, dropout, logit_scale_init=logit_scale_init, kv_norm=True)
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim, 1)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, out_dim)

    def forward(self, latents: Tensor, training: bool | None = None) -> Tensor:
        B = latents.shape[0]
        q = self.query.expand(B, -1, -1)
        x = q + self.attn(self.norm_q(q), latents, training=training)
        x = x + self.ffn(self.norm_ffn(x))
        return self.head(self.norm(x))


class SpatialQueryDecoder(nn.Module):
    """
    Perceiver IO decoder with one query per BEV cell. Query = 2D position + learned embedding
    (+ the cell's own BEV feature when `use_input_queries`). The queries read from the latents, so camera /
    point information reaches *individual* cells instead of one global FiLM vector. The output projection is
    zero-initialised, so `bev + decoder(...)` starts as the identity.

    Cost: HW queries x M latents, i.e. cheap in attention; the per-cell MLP dominates, hence ffn_mult=1 (as in
    the Perceiver IO decoders).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        pos_cache: PosEmbdCache,
        dropout: float = 0.0,
        logit_scale_init: float = 1.0,
        ffn_mult: int = 1,
        use_input_queries: bool = True,
    ):
        super().__init__()
        self._pos_cache = pos_cache
        self.use_input_queries = use_input_queries
        self.pos_scale = nn.Parameter(torch.tensor(1.0))
        self.query_embed = nn.Parameter(torch.zeros(1, 1, dim))
        self.feat_proj = nn.Linear(dim, dim) if use_input_queries else None
        self.norm_q = nn.LayerNorm(dim)
        self.attn = CrossAttention(dim, num_heads, dropout, logit_scale_init=logit_scale_init, kv_norm=True)
        self.norm_ffn = nn.LayerNorm(dim) if ffn_mult > 0 else None
        self.ffn = FeedForward(dim, ffn_mult) if ffn_mult > 0 else None  # ffn_mult=0: attention-only decoder
        self.out_norm = nn.LayerNorm(dim)
        self.out_proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        latents: Tensor,
        hw: tuple[int, int],
        bev_tokens: Tensor | None = None,
        training: bool | None = None,
    ) -> Tensor:
        """latents (B, M, C), bev_tokens (B, HW, C) or None  ->  (B, HW, C)"""
        B, _, C = latents.shape
        pos = self._pos_cache.get_2d(hw[0], hw[1], C, latents.device, latents.dtype)
        pos = (self.pos_scale * pos).unsqueeze(0)
        if bev_tokens is not None and self.feat_proj is not None:
            # query_embed rides on the bias, so the only full-size elementwise pass is the position add
            q = F.linear(bev_tokens, self.feat_proj.weight, self.feat_proj.bias + self.query_embed.view(-1)) + pos
        else:
            q = (pos + self.query_embed).expand(B, -1, -1)
        x = q + self.attn(self.norm_q(q), latents, training=training)
        if self.ffn is not None:
            x = x + self.ffn(self.norm_ffn(x))
        return self.out_proj(self.out_norm(x))


# --------------------------------------------------------------------------- #
# Main block
# --------------------------------------------------------------------------- #


class PerceiverFusionBlock(nn.Module):
    """
    Perceiver-style multi-modal fusion, drop-in-compatible with FuTrFusionBlock
    for the (bev, camera) -> fused_bev use case, built around three extensibility seams:

      1. Modalities are registered (`modalities=[ModalitySpec(...), ...]`) and fed as a dict, so adding
         radar / lidar / extra cameras needs no architectural change. Inputs can be BEV grids, token
         sequences on a grid (ViT patch tokens, optionally with CLS/register prefix tokens), or token sets with
         continuous coordinates and padding masks (PTv3 points/voxels, see `pad_point_batch`).
      2. The core is a Perceiver stack (PerceiverCore): latents cross-attend into the concatenated tokens, then
         run through `num_self_attends_per_block` latent layers, repeated `depth` times with the paper's
         weight sharing (`share_weights=True`).
      3. Outputs are Perceiver IO decoders reading the final latents. Default `readout="spatial"`: one query per
         BEV cell, fused_bev = bev + decoder. `readout="film"` keeps the old global scale/shift read-out.

    BEV is therefore optional as an *input*: ViT and PTv3 only need to deliver tokens. If a BEV grid exists it
    is just another modality and additionally seeds the output queries (`bev_as_query`). Without one, call
    `fuse(inputs, bev_hw=(H, W))` and the output grid is decoded from position queries alone.

    Complexity, with M = num_latents, N = total input tokens (HW + camera + ...):
      encode cross-attn : O(M * N * C)   -- dominant term, K/V projection shared across shared blocks
      latent self-attn  : O(depth * k * M^2 * C) -- negligible for M in [16, 64]
      spatial decode    : O(HW * M * C + HW * C^2)
    """

    def __init__(
        self,
        params: MmpercParams,
        modalities: list[ModalitySpec] | None = None,
        num_latents: int = 32,
        num_heads: int = 4,
        depth: int = 2,
        share_weights: bool = False,
        dropout: float = 0.1,
        num_self_attends_per_block: int = 1,
        readout: Literal["spatial", "film"] = "spatial",
        bev_as_query: bool = True,
        decoder_ffn_mult: int = 1,
        decoder_dropout: float = 0.0,
        decoder_stride: int = 1,
        output_channels_last: bool = False,
    ):
        """
        decoder_ffn_mult : width of the per-cell MLP in the spatial decoder (0 removes it; it is ~1/3 of the decoder cost).
        decoder_dropout  : attention dropout inside the spatial decoder (default 0, as in Perceiver IO decoders).
        decoder_stride   : decode on a grid `stride` times coarser and upsample bilinearly (cost / stride^2, loses fine detail).
        output_channels_last : return the fused map as a zero-copy channels-last view (B, C, H, W) for conv backbones.
        """
        super().__init__()
        if readout not in ("spatial", "film"):
            raise ValueError("readout must be 'spatial' or 'film'")
        if decoder_stride < 1:
            raise ValueError("decoder_stride must be >= 1")
        self.decoder_stride = decoder_stride
        self.output_channels_last = output_channels_last

        C = params.bev_params.bev_channels
        self.latent_dim = C
        self.depth = depth
        self.dropout_p = dropout
        self.share_weights = share_weights
        self.readout = readout
        self.bev_as_query = bev_as_query

        if modalities is None:
            # Default registration matching the original FuTrFusionBlock inputs.
            modalities = [
                ModalitySpec(name="bev", in_channels=C, kind="grid", pool_stride=1),
                ModalitySpec(name="camera", in_channels=C, kind="seq", pool_stride=1),
            ]
        self._registry = ModalityRegistry(modalities, C)
        self.core = PerceiverCore(
            C,
            num_latents=num_latents,
            num_heads=num_heads,
            depth=depth,
            num_self_attends_per_block=num_self_attends_per_block,
            share_weights=share_weights,
            dropout=dropout,
            cross_logit_scale_init=4.0,
        )

        # Output heads. Registered in a dict so new ones can be added later
        # (e.g. `block.output_heads["aux_seg"] = OutputQueryHead(...)`).
        self.output_heads = nn.ModuleDict()
        if readout == "film":
            head = OutputQueryHead(
                C, out_dim=C * 2, num_heads=num_heads, num_queries=1, dropout=dropout, logit_scale_init=5.0
            )
            nn.init.zeros_(head.head.weight)  # start as identity: scale = shift = 0
            nn.init.zeros_(head.head.bias)
            self.output_heads["bev_film"] = head
        else:
            self.output_heads["bev_spatial"] = SpatialQueryDecoder(
                C,
                num_heads,
                self._registry._pos_cache,
                dropout=decoder_dropout,
                logit_scale_init=5.0,
                ffn_mult=decoder_ffn_mult,
                use_input_queries=bev_as_query,
            )

    # -- compatibility accessors ------------------------------------------------
    @property
    def modality_encoders(self) -> nn.ModuleDict:
        return self._registry.modality_encoders

    @property
    def latents(self) -> nn.Parameter:
        return self.core.latents

    @property
    def _pos_cache(self) -> PosEmbdCache:
        return self._registry._pos_cache

    def add_modality(self, spec: ModalitySpec) -> None:
        """Register an additional input modality after construction."""
        self._registry.add_modality(spec)

    def add_output_head(self, name: str, head: nn.Module) -> None:
        """Register an additional named output, decoded from the same shared latents."""
        self.output_heads[name] = head

    # -- stages ---------------------------------------------------------------------
    def encode(
        self, inputs: dict[str, Tensor | TokenSet | None], spatial_hints: dict[str, tuple[int, int]] | None = None
    ) -> tuple[Tensor, Tensor | None]:
        """Modality inputs -> (tokens (B, N_total, C), key mask or None)."""
        return self._registry.encode_with_mask(inputs, spatial_hints)

    def encode_latents(
        self, inputs: dict[str, Tensor | TokenSet | None], spatial_hints: dict[str, tuple[int, int]] | None = None
    ) -> Tensor:
        """Modality inputs -> latents (B, num_latents, C). Use this for attention-only consumers (no BEV)."""
        tokens, mask = self.encode(inputs, spatial_hints)
        return self.core(tokens, mask)

    def _to_grid(self, tokens: Tensor, hw: tuple[int, int]) -> Tensor:
        """(B, HW, C) -> (B, C, H, W); a zero-copy channels-last view or a contiguous tensor."""
        grid = tokens.transpose(1, 2).unflatten(2, hw)
        return grid if self.output_channels_last else grid.contiguous()

    def decode_bev(
        self,
        latents: Tensor,
        bev: Tensor | None = None,
        bev_hw: tuple[int, int] | None = None,
        bev_tokens: Tensor | None = None,
    ) -> Tensor:
        """latents -> (B, C, H, W). `bev` (optional) is the residual base (and the query seed if bev_as_query).

        bev_tokens: the already flattened BEV map (B, H*W, C), if the caller has it (saves one layout copy).
        """
        if bev is not None:
            B, C, H, W = bev.shape
        else:
            if bev_hw is None:
                raise ValueError("pass `bev` or `bev_hw` to say what output resolution to decode")
            B, C = latents.shape[0], self.latent_dim
            H, W = bev_hw

        if self.readout == "film":
            if bev is None:
                raise ValueError("readout='film' modulates an existing BEV grid; pass `bev`")
            film = self.output_heads["bev_film"](latents)  # (B, 1, 2C)
            scale, shift = film.squeeze(1).chunk(2, dim=-1)
            return bev * (1 + scale.view(B, C, 1, 1)) + shift.view(B, C, 1, 1)

        dec = self.output_heads["bev_spatial"]
        s = self.decoder_stride
        if s == 1:
            if bev is not None and bev_tokens is None:
                bev_tokens = bev.flatten(2).transpose(1, 2).contiguous()
            out = dec(latents, (H, W), bev_tokens if self.bev_as_query else None)  # (B, HW, C)
            fused = out if bev_tokens is None else bev_tokens + out  # residual in token space: both contiguous
            return self._to_grid(fused, (H, W))

        # coarse decode: queries on a grid `s` times coarser, bilinear upsampling of the update
        h2, w2 = -(-H // s), -(-W // s)
        seed = None
        if bev is not None and self.bev_as_query:
            seed = F.avg_pool2d(bev, kernel_size=s, stride=s, ceil_mode=True).flatten(2).transpose(1, 2)
        out = dec(latents, (h2, w2), seed).transpose(1, 2).reshape(B, C, h2, w2)
        out = F.interpolate(out, size=(H, W), mode="bilinear", align_corners=False)
        return out if bev is None else bev + out

    def fuse(
        self,
        inputs: dict[str, Tensor | TokenSet | None],
        spatial_hints: dict[str, tuple[int, int]] | None = None,
        bev: Tensor | None = None,
        bev_hw: tuple[int, int] | None = None,
    ) -> Tensor:
        """Generic entry point: any registered modalities in -> fused BEV out (with or without a BEV input)."""
        bev_tokens = None
        if bev is not None and self.readout == "spatial" and self.decoder_stride == 1:
            # flatten the BEV map once; the encoder's "bev" grid modality and the decoder both reuse it
            bev_tokens = bev.flatten(2).transpose(1, 2).contiguous()
            hw = (bev.shape[2], bev.shape[3])
            for name, val in inputs.items():
                if val is bev:
                    spec = self.modality_encoders[name].spec if name in self.modality_encoders else None
                    if spec is not None and spec.kind == "grid":
                        inputs = {**inputs, name: TokenSet(bev_tokens, hw=hw)}
        latents = self.encode_latents(inputs, spatial_hints)
        return self.decode_bev(latents, bev=bev, bev_hw=bev_hw, bev_tokens=bev_tokens)

    def forward(
        self,
        bev: Tensor,
        camera: Tensor | TokenSet,
        cam_hw: tuple[int, int] | None = None,
        extra_inputs: dict[str, Tensor | TokenSet] | None = None,
        extra_spatial_hints: dict[str, tuple[int, int]] | None = None,
    ) -> Tensor:
        """
        bev:    (B, C, H, W)
        camera: (B, N_cam, C) or a TokenSet
        cam_hw: (H_cam, W_cam) or None -- spatial hint for the camera tokens.
        extra_inputs / extra_spatial_hints: optional additional modalities
            registered via `add_modality`, keyed by name (radar, PTv3 point tokens, ...).

        Returns fused_bev: (B, C, H, W), same shape as `bev`.
        """
        inputs: dict[str, Tensor | TokenSet | None] = {"bev": bev, "camera": camera}
        if extra_inputs:
            inputs.update(extra_inputs)
        spatial_hints = {"camera": cam_hw} if cam_hw is not None else {}
        if extra_spatial_hints:
            spatial_hints.update(extra_spatial_hints)
        return self.fuse(inputs, spatial_hints, bev=bev)


def _smoke_test():
    params = MmpercParams()
    C = params.bev_params.bev_channels
    B, H, W = 2, 64, 64
    N_cam = 16
    bev_input = torch.randn(B, C, H, W)
    cam_input = torch.randn(B, N_cam, C)

    for readout in ("spatial", "film"):
        model = PerceiverFusionBlock(
            params=params, num_latents=32, num_heads=4, depth=2, share_weights=True, readout=readout
        )
        output = model(bev_input, cam_input)
        assert output.shape == (B, C, H, W), f"Expected shape (B, C, H, W), got {output.shape}"

        # Extensibility check: register a radar modality after construction and
        # pass it through `extra_inputs` without touching the class.
        model.add_modality(ModalitySpec(name="radar", in_channels=C, kind="seq"))
        output2 = model(bev_input, cam_input, extra_inputs={"radar": torch.randn(B, 8, C)})
        assert output2.shape == (B, C, H, W)

        n_params = sum(p.numel() for p in model.parameters())
        print(f"PerceiverFusionBlock[{readout}] smoke test passed. Params: {n_params:,}")

    # ViT tokens (with CLS) + PTv3-style points, no BEV input at all.
    model = PerceiverFusionBlock(
        params=params,
        modalities=[
            ModalitySpec("cam", in_channels=384, kind="seq", num_prefix_tokens=1),
            ModalitySpec(
                "lidar", in_channels=64, kind="points", coord_dim=3, coord_range=((-50, -50, -5), (50, 50, 3))
            ),
        ],
        bev_as_query=False,
    )
    flat_feat, flat_xyz = torch.randn(300, 64), torch.rand(300, 3) * 20 - 10
    offset = torch.tensor([100, 300])
    pts = pad_point_batch(flat_feat, flat_xyz, offset=offset)
    out = model.fuse({"cam": torch.randn(B, 1 + 49, 384), "lidar": pts}, {"cam": (7, 7)}, bev_hw=(H, W))
    assert out.shape == (B, C, H, W)
    print("ViT + points, BEV-less decode OK")


if __name__ == "__main__":
    _smoke_test()
