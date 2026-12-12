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
    """(B, in_channels, H, W), (B,) -> (B, out_channels, H, W) for any H and W."""

    def __init__(self, cfg: TimeUNetConfig, in_channels: int, out_channels: int):
        super().__init__(cfg, in_channels, out_channels)
        channels = [cfg.base_channels * m for m in cfg.channel_mults]
        if cfg.time_dim % 2:
            raise ValueError(f"time_dim must be even, got {cfg.time_dim}")
        self.semantic = None  # the distillation head of ContextUNet is not used here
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

    def forward(self, inputs: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        emb = self.time_mlp(timestep_embedding(t, self.time_dim))
        h, w = inputs.shape[-2:]
        pad_h, pad_w = -h % self.multiple, -w % self.multiple
        x = F.pad(inputs, (0, pad_w, 0, pad_h), mode="replicate")
        if self.patch > 1:
            x = F.pixel_unshuffle(x, self.patch)
        raw = x
        x = self.stem(x)
        skips = []
        for i, block in enumerate(self.encoder):
            x = self.encoder_time[i](self._run(block, x), emb)
            if i < len(self.down):
                skips.append(x)
                x = self.down[i](x)

        x = self.middle_time(self._run(self.middle, x), emb)
        scene = None
        if self.context is not None:
            x, scene = self._run(self.context, x)
        x = self._run(self.after_context, x)

        for i, (up, block) in enumerate(zip(self.up, self.decoder)):
            x = up(x) if isinstance(up, UpsampleConv) else up(F.interpolate(x, scale_factor=2, mode="nearest"))
            x = self._run(block, torch.cat((x, skips.pop()), dim=1))
            x = self.decoder_time[i](x, emb)
            if i < len(self.fuse):
                x = self._run(self.fuse[i], x, scene)

        if self.refine_in is not None:
            x = x + self.refine_in(torch.cat((x, raw), dim=1))
            x = self._run(self.refine, x)
        x = self.head(x)
        if self.patch > 1:
            x = F.interpolate(x.float(), scale_factor=self.patch, mode="bilinear", align_corners=False)
        return x[..., :h, :w]
