"""Colorization as classification over quantized ``ab`` colors (Zhang et al., "Colorful Image Colorization").

A regression loss answers an ambiguous object with a middle color (gray or sepia). Here the network predicts a
distribution over color bins, rare colors are up-weighted in the loss, and the color is decoded from a sharpened
distribution ("annealed mean").

``ab`` is in Lab units everywhere. Each pixel is soft-encoded onto the four bins around it (bilinear weights), so
the expected value of the encoding is the original color.
"""

from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from components.utils.color_space import rgb_to_lab

AB_MAX = 110.0


class ColorBins(nn.Module):
    """The bins: grid points of spacing ``bin_size`` that surround some sRGB color (no data needed)."""

    def __init__(self, bin_size: float = 10.0):
        super().__init__()
        self.bin_size = float(bin_size)
        self.side = int(2 * AB_MAX / self.bin_size) + 2
        levels = torch.linspace(0, 1, 48)
        rgb = torch.stack(torch.meshgrid(levels, levels, levels, indexing="ij")).reshape(1, 3, -1, 1)
        ab = rgb_to_lab(rgb)[0, 1:].reshape(2, -1)
        used = torch.zeros(self.side**2, dtype=torch.bool)
        used[self._corners(ab[None, :, :, None])[0].flatten()] = True
        flat = used.nonzero().flatten()
        centers = torch.stack((flat // self.side, flat % self.side), dim=1).float() * self.bin_size - AB_MAX
        # Grid point -> bin index. Unused points (only reachable at the gamut edge) map to the nearest bin.
        axis = torch.arange(self.side) * self.bin_size - AB_MAX
        grid = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1).reshape(-1, 2)
        self.register_buffer("lookup", torch.cdist(grid, centers).argmin(dim=1), persistent=False)
        self.register_buffer("centers", centers, persistent=False)

    @property
    def size(self) -> int:
        return len(self.centers)

    def _corners(self, ab: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, 2, h, w) -> flat grid indices and bilinear weights of the 4 surrounding points, each (B, 4, h, w)."""
        position = ((ab.float() + AB_MAX) / self.bin_size).clamp(0, self.side - 1.001)
        low = position.floor()
        fa, fb = (position - low).unbind(1)
        a, b = low.long().unbind(1)
        base = a * self.side + b
        index = torch.stack((base, base + 1, base + self.side, base + self.side + 1), dim=1)
        weight = torch.stack(((1 - fa) * (1 - fb), (1 - fa) * fb, fa * (1 - fb), fa * fb), dim=1)
        return index, weight

    def encode(self, ab: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Sparse soft labels: (bin indices, weights), each (B, 4, h, w)."""
        index, weight = self._corners(ab)
        return self.lookup[index], weight

    def decode(self, logits: torch.Tensor, temperature: float) -> torch.Tensor:
        """(B, Q, h, w) -> (B, 2, h, w). ``temperature`` 1 is the mean color, towards 0 the most likely one."""
        probability = (logits.float() / temperature).softmax(dim=1)
        return torch.einsum("bqhw,qc->bchw", probability, self.centers)

    def histogram(self, ab: torch.Tensor) -> torch.Tensor:
        """(Q,) soft pixel counts of ``ab`` (B, 2, h, w)."""
        index, weight = self.encode(ab)
        return torch.zeros(self.size, device=ab.device).index_add_(0, index.flatten(), weight.flatten())


def rebalancing_weights(prior: torch.Tensor, rebalance: float) -> torch.Tensor:
    """Per-bin loss weights with expectation 1 under ``prior``. ``rebalance`` 0 = no rebalancing, 1 = inverse frequency."""
    prior = prior / prior.sum()
    mixed = (1 - rebalance) * prior + rebalance / len(prior)
    weights = 1 / mixed.clamp_min(1e-8)
    return weights / (prior * weights).sum()


def subsample(ab: torch.Tensor, stride: int) -> torch.Tensor:
    """Point samples at cell centers (averaging would wash out colors at boundaries)."""
    return ab[..., stride // 2 :: stride, stride // 2 :: stride]


class ColorBinLoss(nn.Module):
    """Rebalanced soft cross-entropy. ``forward(logits, target_ab)`` -> (loss, parts)."""

    def __init__(self, bins: ColorBins, prior: torch.Tensor, rebalance: float, stride: int, min_image_chroma: float):
        super().__init__()
        self.bins, self.stride, self.min_image_chroma = bins, stride, min_image_chroma
        self.register_buffer("weights", rebalancing_weights(prior.to(bins.centers), rebalance), persistent=False)

    def forward(self, logits: torch.Tensor, target_ab: torch.Tensor) -> tuple[torch.Tensor, dict]:
        keep = (target_ab.norm(dim=1).mean(dim=(1, 2)) >= self.min_image_chroma).float()
        target = subsample(target_ab, self.stride)
        h, w = target.shape[-2:]
        log_p = logits[..., :h, :w].float().log_softmax(dim=1)
        index, soft = self.bins.encode(target)
        cross_entropy = -(soft * log_p.gather(1, index)).sum(dim=1)
        weight = self.weights[index.gather(1, soft.argmax(dim=1, keepdim=True))[:, 0]]  # by the nearest bin
        per_image = (cross_entropy * weight).mean(dim=(1, 2))
        loss = (per_image * keep).sum() / keep.sum().clamp_min(1)
        return loss, {"color_ce": loss.detach()}


def _pool_input(stride: int, module: nn.Module, inputs: tuple) -> tuple:
    return (F.avg_pool2d(inputs[0], stride),)


def use_bin_head(net: nn.Module, num_bins: int, stride: int) -> nn.Module:
    """Turn a ``ResUNet`` / ``ContextUNet`` into a classifier, in place: logits at 1/``stride`` resolution.

    Full-resolution logits for hundreds of bins would need gigabytes. State-dict names do not change.
    """
    if net.patch != 1:
        raise ValueError("The color-bin head needs model.patch_size=1")
    old = net.head[-1]
    head = nn.Conv2d(old.in_channels, num_bins, 3, padding=1)
    nn.init.zeros_(head.weight)  # start from the uniform distribution
    nn.init.zeros_(head.bias)
    if stride > 1:
        head.register_forward_pre_hook(partial(_pool_input, stride))
    net.head[-1] = head
    net.output_activation = nn.Identity()
    return net


def add_aux_bin_head(net: nn.Module, num_bins: int, stride: int) -> nn.Module:
    """Add a color-bin classifier next to the existing head, in place (generative models: the main head stays).

    The classifier reads the features in front of ``net.head`` and returns logits at 1/``stride`` resolution as
    a second output; ``net.aux_head`` must be used by the network's ``forward`` (``TimeContextUNet`` does).
    New parameters only, zero-initialized: starts from the uniform distribution and changes no existing key.
    """
    from components.cnn.blocks import group_norm  # local: keeps this module free of the cnn package at import

    if net.patch != 1:
        raise ValueError("The color-bin head needs model.patch_size=1")
    channels = net.head[-1].in_channels
    conv = nn.Conv2d(channels, num_bins, 3, padding=1)
    nn.init.zeros_(conv.weight)
    nn.init.zeros_(conv.bias)
    if stride > 1:
        conv.register_forward_pre_hook(partial(_pool_input, stride))
    net.aux_head = nn.Sequential(group_norm(channels), nn.SiLU(), conv)
    return net


class BinnedColorizer(nn.Module):
    """Wraps a classifier into the regression contract: normalized L -> ab / AB_MAX at input resolution."""

    def __init__(self, net: nn.Module, bins: ColorBins, temperature: float, stride: int):
        super().__init__()
        self.net, self.bins = net, bins
        self.temperature, self.stride = temperature, stride

    def forward(self, l_norm: torch.Tensor) -> torch.Tensor:
        h, w = l_norm.shape[-2:]
        multiple = max(self.net.multiple, self.stride)
        padded = F.pad(l_norm, (0, -w % multiple, 0, -h % multiple), mode="replicate")
        logits = self.net(padded)[..., : padded.shape[-2] // self.stride, : padded.shape[-1] // self.stride]
        ab = self.bins.decode(logits, self.temperature)
        if self.stride > 1:
            ab = F.interpolate(ab, scale_factor=self.stride, mode="bilinear", align_corners=False)
        return (ab[..., :h, :w] / AB_MAX).clamp(-1, 1)
