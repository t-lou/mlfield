"""Luminance-only robustness augmentation, applied on the GPU to the normalized L input (never to the target)."""

import torch
import torch.nn.functional as F

from .config import AugmentConfig


class LuminanceAugment:
    """Random gamma, contrast, noise, blur and tonal quantization on L in [-1, 1].

    Deterministic given ``(seed, step)``, like the v1 sampler, so resume continues the same sequence.
    Colors are deliberately not augmented: rotating hue would destroy the semantic priors (sky is blue).
    """

    def __init__(self, cfg: AugmentConfig, seed: int):
        self.cfg, self.seed = cfg, seed

    def __call__(self, l_norm: torch.Tensor, step: int) -> torch.Tensor:
        c = self.cfg
        if not c.enabled:
            return l_norm
        g = torch.Generator(device=l_norm.device).manual_seed(self.seed * 1_000_003 + step)
        b = l_norm.shape[0]

        def uniform(low, high):
            return torch.rand(b, 1, 1, 1, device=l_norm.device, generator=g) * (high - low) + low

        def chance(p):
            return (torch.rand(b, 1, 1, 1, device=l_norm.device, generator=g) < p).float()

        x = (l_norm.clamp(-1, 1) + 1) / 2  # [0, 1]
        on = chance(c.prob)
        out = x
        out = out.clamp_min(1e-4) ** uniform(*c.gamma)
        mean = out.mean(dim=(1, 2, 3), keepdim=True)
        out = (out - mean) * uniform(*c.contrast) + mean
        out = out + torch.randn(out.shape, device=out.device, generator=g) * c.noise_std / 2
        blurred = F.avg_pool2d(F.pad(out, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
        blur = chance(c.blur_prob)
        out = blur * blurred + (1 - blur) * out
        levels = uniform(*c.levels).round()
        out = torch.round(out.clamp(0, 1) * (levels - 1)) / (levels - 1)
        return (on * out + (1 - on) * x) * 2 - 1
