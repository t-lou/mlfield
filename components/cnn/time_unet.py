"""Time-conditioned variant of ``ContextUNet`` for diffusion / flow-matching models.

The layers of ``ContextUNet`` keep their names, so its weights can warm-start this model. Time enters through
zero-initialized FiLM layers after each stage.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from components.cnn.context_unet import ContextUNet
from components.cnn.efficient_blocks import UpsampleConv
from components.cnn.time_unet_config import TimeUNetConfig


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10_000.0) -> torch.Tensor:
    """(B,) times in [0, 1] -> (B, dim) sinusoidal embedding (``dim`` even)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * 1000 * freqs[None]
    return torch.cat((args.cos(), args.sin()), dim=1)


class TimeFiLM(nn.Module):
    def __init__(self, time_dim: int, channels: int):
        super().__init__()
        self.linear = nn.Linear(time_dim, channels * 2)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.linear(emb).chunk(2, dim=-1)
        return x * (1 + scale[..., None, None]) + shift[..., None, None]


class TimeContextUNet(ContextUNet):
    """(B, in_channels, H, W), (B,) -> (B, out_channels, H, W) for any H and W.

    Optional parts, all added after construction by the ``add_*`` helpers below and all zero-initialized, so they
    change no existing key and start as a no-op:

    - ``aux_head``: color-bin logits (``add_aux_bin_head``),
    - ``cond_proj``: dense conditioning features added at the bottleneck (``add_condition_input``),
    - ``repa_head``: projection of the bottleneck features for a representation-alignment loss (training only),
    - ``null_emb``: embedding that marks "no condition" for classifier-free guidance (``add_null_condition``).

    With ``aux_head`` or ``repa_head`` present, ``forward`` returns ``(output, aux)`` with ``aux`` a dict holding
    ``"bins"`` and / or ``"repa"``.
    """

    def __init__(self, cfg: TimeUNetConfig, in_channels: int, out_channels: int):
        super().__init__(cfg, in_channels, out_channels)
        channels = [cfg.base_channels * m for m in cfg.channel_mults]
        if cfg.time_dim % 2:
            raise ValueError(f"time_dim must be even, got {cfg.time_dim}")
        self.semantic = None  # the distillation head of ContextUNet is not used here
        self.aux_head = None  # optional second output (e.g. color-bin logits), see add_aux_bin_head
        self.cond_proj = None  # see add_condition_input
        self.repa_head = None  # see add_repa_head
        self.null_emb = None  # see add_null_condition
        self.time_dim = cfg.time_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(cfg.time_dim, cfg.time_dim), nn.SiLU(), nn.Linear(cfg.time_dim, cfg.time_dim), nn.SiLU()
        )
        self.encoder_time = nn.ModuleList(TimeFiLM(cfg.time_dim, width) for width in channels)
        self.middle_time = TimeFiLM(cfg.time_dim, channels[-1])
        self.decoder_time = nn.ModuleList(TimeFiLM(cfg.time_dim, width) for width in reversed(channels[:-1]))

    def _run(self, module: nn.Module, *inputs: torch.Tensor):
        if self.checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(module, *inputs, use_reentrant=False)
        return module(*inputs)

    def forward(
        self,
        inputs: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor | None = None,
        null: torch.Tensor | None = None,
    ):
        """``cond``: (B, cond_dim, h, w) dense features, any grid size. ``null``: (B,) bool, samples that are
        unconditional (their ``cond`` is ignored and the null embedding is added to the time embedding; the caller
        also blanks the image condition in ``inputs``)."""
        emb = self._embed_time(t, null)
        h, w = inputs.shape[-2:]
        pad_h, pad_w = -h % self.multiple, -w % self.multiple
        x = F.pad(inputs, (0, pad_w, 0, pad_h), mode="replicate")
        if self.patch > 1:
            x = F.pixel_unshuffle(x, self.patch)
        raw = x
        x, skips = self._encode(self.stem(x), emb)
        x, scene, repa = self._bottleneck(x, emb, cond, null)
        x = self._decode(x, skips, scene, emb)

        if self.refine_in is not None:
            x = x + self.refine_in(torch.cat((x, raw), dim=1))
            x = self._run(self.refine, x)
        features = x
        x = self.head(x)
        if self.patch > 1:
            x = F.interpolate(x.float(), scale_factor=self.patch, mode="bilinear", align_corners=False)
        x = x[..., :h, :w]
        if self.aux_head is None and repa is None:
            return x
        # bin logits come at the aux head's own resolution (the caller crops the padding)
        aux = {} if repa is None else {"repa": repa}
        if self.aux_head is not None:
            aux["bins"] = self.aux_head(features)
        return x, aux

    def _embed_time(self, t: torch.Tensor, null: torch.Tensor | None) -> torch.Tensor:
        emb = self.time_mlp(timestep_embedding(t, self.time_dim))
        if null is None:
            return emb
        if self.null_emb is None:
            raise ValueError("null samples need add_null_condition")
        return emb + null.to(emb.dtype)[:, None] * self.null_emb

    def _encode(self, x: torch.Tensor, emb: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        skips = []
        for i, block in enumerate(self.encoder):
            x = self.encoder_time[i](self._run(block, x), emb)
            if i < len(self.down):
                skips.append(x)
                x = self.down[i](x)
        return x, skips

    def _bottleneck(self, x: torch.Tensor, emb: torch.Tensor, cond: torch.Tensor | None, null: torch.Tensor | None):
        """Middle stage with conditioning and context. Returns ``(x, scene, repa)``; the last two may be ``None``."""
        x = self.middle_time(self._run(self.middle, x), emb)
        if self.cond_proj is not None:
            x = x + self._project_condition(cond, null, x)
        scene = None
        if self.context is not None:
            x, scene = self._run(self.context, x)
        x = self._run(self.after_context, x)
        repa = self.repa_head(x) if self.repa_head is not None and self.training else None
        return x, scene, repa

    def _project_condition(self, cond: torch.Tensor | None, null: torch.Tensor | None, x: torch.Tensor) -> torch.Tensor:
        if cond is None:
            raise ValueError("this network was built with add_condition_input: pass cond")
        cond = F.interpolate(cond.to(x.dtype), size=x.shape[-2:], mode="bilinear", align_corners=False)
        if null is not None:
            cond = cond * (~null).to(cond.dtype).view(-1, 1, 1, 1)
        return self.cond_proj(cond)

    def _decode(self, x: torch.Tensor, skips: list[torch.Tensor], scene, emb: torch.Tensor) -> torch.Tensor:
        for i, (up, block) in enumerate(zip(self.up, self.decoder)):
            x = up(x) if isinstance(up, UpsampleConv) else up(F.interpolate(x, scale_factor=2, mode="nearest"))
            x = self._run(block, torch.cat((x, skips.pop()), dim=1))
            x = self.decoder_time[i](x, emb)
            if i < len(self.fuse):
                x = self._run(self.fuse[i], x, scene)
        return x


def add_condition_input(net: TimeContextUNet, cond_dim: int) -> TimeContextUNet:
    """Dense conditioning (e.g. frozen-encoder features of the grayscale image) added at the bottleneck."""
    channels = net.middle_time.linear.out_features // 2
    conv = nn.Conv2d(cond_dim, channels, 1)
    nn.init.zeros_(conv.weight)
    nn.init.zeros_(conv.bias)
    net.cond_proj = nn.Sequential(nn.GroupNorm(1, cond_dim), conv)  # features of any scale enter normalized
    return net


def add_repa_head(net: TimeContextUNet, dim: int) -> TimeContextUNet:
    """A single 3x3 convolution from the bottleneck to the target encoder's feature size (iREPA: a convolutional
    projection keeps spatial structure better than the MLP of the original REPA)."""
    channels = net.middle_time.linear.out_features // 2
    net.repa_head = nn.Conv2d(channels, dim, 3, padding=1)
    return net


def add_null_condition(net: TimeContextUNet) -> TimeContextUNet:
    net.null_emb = nn.Parameter(torch.zeros(net.time_dim))
    return net
