"""Residual U-Net with optional bottleneck self-attention."""

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from components.cnn.blocks import ResBlock, SpatialAttention, group_norm
from components.cnn.res_unet_config import ResUNetConfig


class ResUNet(nn.Module):
    """(B, in_channels, H, W) -> (B, out_channels, H, W) for any H and W.

    The output layer is zero-initialized; ``output_activation`` is applied to it.
    """

    def __init__(
        self,
        cfg: ResUNetConfig,
        in_channels: int,
        out_channels: int,
        output_activation: nn.Module | None = None,
    ):
        super().__init__()
        channels = [cfg.base_channels * m for m in cfg.channel_mults]
        self.patch = cfg.patch_size
        self.checkpointing = cfg.activation_checkpointing
        self.multiple = self.patch * 2 ** (len(channels) - 1)
        self.stem = nn.Conv2d(in_channels * self.patch**2, channels[0], 3, padding=1)

        def stage(c_in, c_out):
            blocks = [ResBlock(c_in, c_out, cfg.dropout)]
            blocks += [ResBlock(c_out, c_out, cfg.dropout) for _ in range(cfg.blocks_per_stage - 1)]
            return nn.Sequential(*blocks)

        self.encoder = nn.ModuleList()
        self.down = nn.ModuleList()
        current = channels[0]
        for i, width in enumerate(channels):
            self.encoder.append(stage(current, width))
            current = width
            if i < len(channels) - 1:
                self.down.append(nn.Conv2d(width, width, 3, stride=2, padding=1))

        middle = [ResBlock(current, current, cfg.dropout)]
        for _ in range(cfg.attention_blocks):
            middle += [SpatialAttention(current, cfg.attention_heads), ResBlock(current, current, cfg.dropout)]
        self.middle = nn.Sequential(*middle)

        self.up = nn.ModuleList()
        self.decoder = nn.ModuleList()
        for width in reversed(channels[:-1]):
            self.up.append(nn.Conv2d(current, width, 3, padding=1))
            self.decoder.append(stage(width * 2, width))
            current = width

        self.head = nn.Sequential(group_norm(current), nn.SiLU(), nn.Conv2d(current, out_channels, 3, padding=1))
        nn.init.zeros_(self.head[-1].weight)  # start from an all-zero output
        nn.init.zeros_(self.head[-1].bias)
        self.output_activation = output_activation or nn.Identity()

    def _run(self, module: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(module, x, use_reentrant=False)
        return module(x)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        h, w = inputs.shape[-2:]
        pad_h, pad_w = -h % self.multiple, -w % self.multiple
        x = F.pad(inputs, (0, pad_w, 0, pad_h), mode="replicate")
        if self.patch > 1:
            x = F.pixel_unshuffle(x, self.patch)
        x = self.stem(x)
        skips = []
        for i, block in enumerate(self.encoder):
            x = self._run(block, x)
            if i < len(self.down):
                skips.append(x)
                x = self.down[i](x)
        x = self._run(self.middle, x)
        for up, block in zip(self.up, self.decoder):
            x = up(F.interpolate(x, scale_factor=2, mode="nearest"))
            x = self._run(block, torch.cat((x, skips.pop()), dim=1))
        x = self.head(x)
        if self.patch > 1:
            x = F.interpolate(x.float(), scale_factor=self.patch, mode="bilinear", align_corners=False)
        return self.output_activation(x)[..., :h, :w]
