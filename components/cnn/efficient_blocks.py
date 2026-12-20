"""Memory-lean drop-in variants of the blocks in ``blocks.py``.

Same parameters, same state-dict keys, same outputs (recomputation is deterministic): checkpoints and
warm starts are interchangeable with the plain blocks.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from components.cnn.blocks import ResBlock


def _autocast_state(device_type: str) -> tuple[bool, torch.dtype]:
    return torch.is_autocast_enabled(device_type), torch.get_autocast_dtype(device_type)


class _NormActConv(torch.autograd.Function):
    """``conv(silu(norm(x)))`` that saves only ``x`` for the backward pass.

    Plain autograd keeps the convolution input ``silu(norm(x))`` next to ``x``. Here backward recomputes the cheap
    pointwise part (norm, SiLU) from ``x`` and calls the convolution's backward directly, so the convolution is not
    run a second time: the result is the same as without the function, and no work is added compared to
    checkpointing just the norm and SiLU, but one full-size feature map less stays in memory.
    Parameters are inputs of the function, so autograd accumulates their gradients as usual. Double backward is not
    supported (it is not used in training).
    """

    @staticmethod
    def forward(ctx, x, norm, conv, *params):
        ctx.norm, ctx.conv = norm, conv
        ctx.autocast = _autocast_state(x.device.type)
        ctx.save_for_backward(x, *params)
        return conv(F.silu(norm(x)))

    @staticmethod
    def backward(ctx, grad_out):
        x, *_ = ctx.saved_tensors
        norm, conv = ctx.norm, ctx.conv
        enabled, dtype = ctx.autocast
        need_x, need_nw, need_nb, need_cw, need_cb = ctx.needs_input_grad[0], *ctx.needs_input_grad[3:7]
        with torch.enable_grad(), torch.autocast(x.device.type, dtype=dtype, enabled=enabled):
            x_in = x.detach().requires_grad_(need_x)
            activated = F.silu(norm(x_in))
        # The forward convolution ran on ``activated`` cast to the output dtype (autocast): do the same here.
        compute = grad_out.dtype
        has_bias = conv.bias is not None
        grad_a, grad_w, grad_b = torch.ops.aten.convolution_backward(
            grad_out,
            activated.detach().to(compute),
            conv.weight.to(compute),
            [conv.out_channels] if has_bias else None,
            list(conv.stride),
            list(conv.padding),
            list(conv.dilation),
            False,
            [0, 0],
            conv.groups,
            [True, need_cw, has_bias and need_cb],
        )
        wanted = [t for t, need in ((x_in, need_x), (norm.weight, need_nw), (norm.bias, need_nb)) if need]
        grad_x = grad_nw = grad_nb = None
        if wanted:
            found = iter(torch.autograd.grad(activated, wanted, grad_a.to(activated.dtype), allow_unused=True))
            grad_x = next(found) if need_x else None
            grad_nw = next(found) if need_nw else None
            grad_nb = next(found) if need_nb else None
        return (
            grad_x,
            None,
            None,
            grad_nw,
            grad_nb,
            grad_w.to(conv.weight.dtype) if need_cw else None,
            grad_b.to(conv.bias.dtype) if has_bias and need_cb else None,
        )


class EfficientResBlock(ResBlock):
    """``ResBlock`` that keeps only what the backward pass cannot recompute cheaply.

    Autograd normally stores, per block, the input, the norm output and the SiLU output of both halves. The
    norm and SiLU outputs are cheap to recompute (pointwise plus a reduction, a few percent of the convolution
    cost) but each is a full-size feature map. Each ``norm -> SiLU -> convolution`` half is therefore one function
    (``_NormActConv``) that saves just its input and recomputes the rest during backward: per block two feature
    maps stay in memory instead of four (the input of each half), more under autocast, where the float32 norm
    output would otherwise be stored next to the half-precision convolution input. Evaluation and ``no_grad`` runs
    take the plain path. With dropout between SiLU and the second convolution (training, ``p > 0``) that half
    falls back to recomputing only the norm and SiLU: the dropout mask must not be redrawn.
    """

    def _half(self, norm, conv, x: torch.Tensor, dropout: bool = False) -> torch.Tensor:
        if not (self.training and torch.is_grad_enabled()):
            return conv(self.dropout(F.silu(norm(x))) if dropout else F.silu(norm(x)))
        if dropout and self.dropout.p > 0:
            return conv(self.dropout(checkpoint(self._silu_of_norm, norm, x, use_reentrant=False)))
        return _NormActConv.apply(x, norm, conv, norm.weight, norm.bias, conv.weight, conv.bias)

    @staticmethod
    def _silu_of_norm(norm, x: torch.Tensor) -> torch.Tensor:
        return F.silu(norm(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self._half(self.norm1, self.conv1, x)
        h = self._half(self.norm2, self.conv2, h, dropout=True)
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
