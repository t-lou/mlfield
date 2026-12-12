"""Hybrid residual U-Net: CNN encoder + global context module + CNN decoder.

Layout of the layers follows ``ResUNet`` on purpose: ``stem``, ``encoder``, ``down``, ``middle`` (first block
only), ``up``, ``decoder`` and ``head`` have the same names and shapes, so the weights of a trained ``ResUNet``
load into this model with ``strict=False``. All new modules (``context``, ``after_context``, ``fuse``, ``refine*``)
are identity at initialization.

    L -> stem -> [encoder stage -> down]* -> middle ----------------------+
                                                                          v
                                         GlobalContextModule (1/16)  -> scene tokens
                                                                          |  (cross-attention + FiLM)
         head <- refine <- [up -> decoder stage -> SceneFusion]* <--------+
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from components.cnn.blocks import ResBlock as _ResBlock
from components.cnn.blocks import group_norm
from components.cnn.context_unet_config import ContextUNetConfig
from components.cnn.efficient_blocks import EfficientResBlock, UpsampleConv
from components.cnn.global_context import GlobalContextModule, SceneFusion


class ContextUNet(nn.Module):
    """(B, in_channels, H, W) -> (B, out_channels, H, W) for any H and W.

    ``forward(x, return_aux=True)`` additionally returns ``{"semantic": (B, semantic_dim, h, w)}`` (only if
    ``cfg.semantic_dim > 0``) and ``{"scene": (B, K, C)}``; the plain call returns just the prediction, so the
    model satisfies the same contract as ``ResUNet``.
    """

    def __init__(
        self,
        cfg: ContextUNetConfig,
        in_channels: int,
        out_channels: int,
        output_activation: nn.Module | None = None,
    ):
        super().__init__()
        channels = [cfg.base_channels * m for m in cfg.channel_mults]
        self.patch = cfg.patch_size
        self.checkpointing = cfg.activation_checkpointing
        self.multiple = self.patch * 2 ** (len(channels) - 1)
        input_channels = in_channels * self.patch**2
        # Whole-stage checkpointing already recomputes everything: nesting the cheaper variant would only add work.
        ResBlock = EfficientResBlock if cfg.memory_efficient and not cfg.activation_checkpointing else _ResBlock
        self.stem = nn.Conv2d(input_channels, channels[0], 3, padding=1)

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

        # Local path of the bottleneck (same key as ResUNet ``middle.0``), then the global path.
        self.middle = nn.Sequential(ResBlock(current, current, cfg.dropout))
        self.context = (
            GlobalContextModule(current, cfg.context_depth, cfg.context_heads, cfg.scene_tokens, cfg.context_mlp_ratio)
            if cfg.context_depth
            else None
        )
        self.after_context = ResBlock(current, current, cfg.dropout)
        self.semantic = nn.Conv2d(current, cfg.semantic_dim, 1) if cfg.semantic_dim else None
        scene_dim = current if self.context is not None and cfg.scene_tokens else 0

        self.up = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.fuse = nn.ModuleList()
        for i, width in enumerate(reversed(channels[:-1])):
            self.up.append((UpsampleConv if cfg.fused_upsample else nn.Conv2d)(current, width, 3, padding=1))
            self.decoder.append(stage(width * 2, width))
            if scene_dim and i < cfg.fusion_stages:
                self.fuse.append(SceneFusion(width, scene_dim, max(1, min(cfg.context_heads, width // 8))))
            current = width

        # Local strengthening: the full-resolution stage sees the raw input again (edges, exact luminance).
        self.refine_in = nn.Conv2d(current + input_channels, current, 1) if cfg.refine_blocks else None
        self.refine = nn.Sequential(*[ResBlock(current, current, cfg.dropout) for _ in range(cfg.refine_blocks)])
        if self.refine_in is not None:
            nn.init.zeros_(self.refine_in.weight)
            nn.init.zeros_(self.refine_in.bias)

        self.head = nn.Sequential(group_norm(current), nn.SiLU(), nn.Conv2d(current, out_channels, 3, padding=1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.output_activation = output_activation or nn.Identity()

    def _run(self, module: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(module, x, use_reentrant=False)
        return module(x)

    def forward(self, inputs: torch.Tensor, return_aux: bool = False):
        h, w = inputs.shape[-2:]
        pad_h, pad_w = -h % self.multiple, -w % self.multiple
        x = F.pad(inputs, (0, pad_w, 0, pad_h), mode="replicate")
        if self.patch > 1:
            x = F.pixel_unshuffle(x, self.patch)
        raw = x
        x = self.stem(x)
        skips = []
        for i, block in enumerate(self.encoder):
            x = self._run(block, x)
            if i < len(self.down):
                skips.append(x)
                x = self.down[i](x)

        x = self._run(self.middle, x)
        scene = None
        if self.context is not None:
            x, scene = self.context(x)
        x = self._run(self.after_context, x)
        aux = {"scene": scene}
        if self.semantic is not None:
            aux["semantic"] = self.semantic(x)

        for i, (up, block) in enumerate(zip(self.up, self.decoder)):
            x = up(x) if isinstance(up, UpsampleConv) else up(F.interpolate(x, scale_factor=2, mode="nearest"))
            x = self._run(block, torch.cat((x, skips.pop()), dim=1))
            if i < len(self.fuse):
                x = self.fuse[i](x, scene)

        if self.refine_in is not None:
            x = x + self.refine_in(torch.cat((x, raw), dim=1))
            x = self._run(self.refine, x)
        x = self.head(x)
        if self.patch > 1:
            x = F.interpolate(x.float(), scale_factor=self.patch, mode="bilinear", align_corners=False)
        out = self.output_activation(x)[..., :h, :w]
        return (out, aux) if return_aux else out
