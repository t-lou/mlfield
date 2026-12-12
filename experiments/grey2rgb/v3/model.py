"""Model registry and sampler.

The trained network predicts a velocity: (noisy ab, normalized L) at time t -> (B, 2, H, W). ``FlowColorizer``
wraps it into the v1/v2 contract (L -> ab / AB_SCALE), so the older evaluation and inference code works with it.
"""

import torch
from components.cnn.time_unet import TimeContextUNet
from components.generative.flow_matching import integrate
from torch import nn

from .config import FlowConfig, ModelConfig


def _flow_unet(cfg: ModelConfig) -> nn.Module:
    return TimeContextUNet(cfg, in_channels=3, out_channels=2)  # input: noisy ab (2) + L (1)


MODELS = {"flowunet": _flow_unet}


def build_model(cfg: ModelConfig) -> nn.Module:
    return MODELS[cfg.name](cfg)


def predict_velocity(
    net: nn.Module, x_t: torch.Tensor, l_norm: torch.Tensor, t: torch.Tensor, channels_last: bool = False
) -> torch.Tensor:
    inputs = torch.cat((x_t, l_norm.to(x_t.dtype)), dim=1)
    if channels_last:
        inputs = inputs.contiguous(memory_format=torch.channels_last)
    return net(inputs, t)


class FlowColorizer(nn.Module):
    def __init__(self, net: nn.Module, cfg: FlowConfig, seed: int = 0):
        super().__init__()
        self.net, self.cfg, self.seed = net, cfg, seed

    def sample(
        self, l_norm: torch.Tensor, num_samples: int, seed: int | None = None, parallel: int = 1
    ) -> torch.Tensor:
        """(N, B, 2, H, W) ab / AB_SCALE in [-1, 1]. Sample ``i`` uses seed ``seed + i``.

        ``parallel`` samples share one forward pass: more memory, better GPU use for small batches. It does not
        change which noise each sample gets.
        """
        seed = self.seed if seed is None else seed
        b, _, h, w = l_norm.shape
        parallel = max(1, parallel)
        samples = []
        for first in range(0, num_samples, parallel):
            group = range(first, min(first + parallel, num_samples))
            noise = torch.cat(
                [
                    torch.randn(
                        (b, 2, h, w),
                        device=l_norm.device,
                        generator=torch.Generator(device=l_norm.device).manual_seed(seed + i),
                    )
                    for i in group
                ]
            )
            condition = l_norm.repeat(len(group), 1, 1, 1)
            x = integrate(
                lambda x_t, t, condition=condition: predict_velocity(self.net, x_t, condition, t),
                noise,
                self.cfg.sample_steps,
                self.cfg.solver,
            )
            samples.extend((x / self.cfg.data_scale).clamp(-1, 1).split(b))
        return torch.stack(samples)

    def forward(self, l_norm: torch.Tensor) -> torch.Tensor:
        """One sample (fixed by ``self.seed``)."""
        return self.sample(l_norm, 1)[0]
