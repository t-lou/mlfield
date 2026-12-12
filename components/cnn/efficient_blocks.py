"""Memory-lean drop-in variants of the blocks in ``blocks.py``.

Same parameters, same state-dict keys, same outputs (recomputation is deterministic): checkpoints and
warm starts are interchangeable with the plain blocks.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from components.cnn.blocks import ResBlock


class EfficientResBlock(ResBlock):
    """``ResBlock`` that does not keep the GroupNorm and SiLU outputs for the backward pass.

    Autograd normally stores, per block, the input, the norm output and the SiLU output of both halves. The
    norm and SiLU outputs are cheap to recompute (pointwise plus a reduction, a few percent of the convolution
    cost) but each is a full-size feature map. Here the pair is recomputed during backward, so only the
    convolution inputs stay in memory: about a third fewer saved activations per block (more under autocast,
    where the float32 norm output would otherwise be stored next to the half-precision convolution input).
    Evaluation and ``no_grad`` runs take the plain path.
    """

    def _norm_act(self, norm, x: torch.Tensor) -> torch.Tensor:
        if self.training and torch.is_grad_enabled():
            return checkpoint(self._silu_of_norm, norm, x, use_reentrant=False)
        return F.silu(norm(x))

    @staticmethod
    def _silu_of_norm(norm, x: torch.Tensor) -> torch.Tensor:
        return F.silu(norm(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self._norm_act(self.norm1, x))
        h = self.conv2(self.dropout(self._norm_act(self.norm2, h)))  # dropout stays outside: RNG is not replayed
        return self.skip(x) + h


class UpsampleConv(nn.Conv2d):
    """3x3 convolution (padding 1) of the nearest-neighbour x2 upsampling of its input, evaluated at low resolution.

    ``forward(x)`` equals ``super().forward(F.interpolate(x, scale_factor=2, mode="nearest"))`` up to float
    rounding, for any input size, with the same weights (so v1 checkpoints load). Each of the four output phases
    of the upsampled grid only sees a 2x2 neighbourhood of the original pixels, so the 3x3 kernel folds into four
    2x2 kernels: 16 instead of 36 multiply-adds per input pixel and channel pair, and the upsampled feature map
    is never stored for the backward pass (a quarter of its size is saved instead).
    """

    def _folded_kernel(self) -> torch.Tensor:
        w = self.weight  # (O, I, 3, 3)
        # Rows: output row 2i sees input rows (i-1, i) with weights (w[0], w[1] + w[2]); row 2i+1 sees (i, i+1)
        # with (w[0] + w[1], w[2]). The same folding applies to the columns.
        rows = (
            torch.stack((w[:, :, 0], w[:, :, 1] + w[:, :, 2]), dim=2),
            torch.stack((w[:, :, 0] + w[:, :, 1], w[:, :, 2]), dim=2),
        )
        phases = []
        for r in rows:  # r: (O, I, 2, 3)
            phases.append(torch.stack((r[..., 0], r[..., 1] + r[..., 2]), dim=-1))
            phases.append(torch.stack((r[..., 0] + r[..., 1], r[..., 2]), dim=-1))
        return torch.stack(phases, dim=0).reshape(4 * self.out_channels, self.in_channels, 2, 2)  # (phase, O) order

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        o = self.out_channels
        bias = self.bias.repeat(4) if self.bias is not None else None
        y = F.conv2d(F.pad(x, (1, 1, 1, 1)), self._folded_kernel(), bias).view(b, 4, o, h + 1, w + 1)
        # Phase (a, c) of output pixel (2i+a, 2j+c) lives at y[..., i+a, j+c].
        phases = [y[:, 2 * a + c, :, a : a + h, c : c + w] for a in (0, 1) for c in (0, 1)]
        return F.pixel_shuffle(torch.stack(phases, dim=2).reshape(b, o * 4, h, w), 2)
