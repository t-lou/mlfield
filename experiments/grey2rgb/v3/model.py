"""Model registry and sampler.

The trained network maps (noisy ab, normalized L) at time t to a velocity, or with ``flow.prediction="x"`` to the
clean ``ab`` that ``predict`` converts into a velocity. Optional extras: color-bin logits (``loss.kind=color_bins``),
frozen-teacher features of the gray image as dense conditioning (``model.semantic_input``), a representation
alignment head (``loss.repa_weight``) and a null condition for classifier-free guidance (``flow.cond_dropout``).
``FlowColorizer`` wraps the network into the v1/v2 contract (L -> ab / AB_SCALE), so the older evaluation and
inference code works.
"""

from contextlib import contextmanager, nullcontext

import torch
import torch.nn.functional as F
from components.cnn.time_unet import (
    TimeContextUNet,
    add_condition_input,
    add_null_condition,
    add_repa_head,
)
from components.colorization.color import AB_SCALE, L_CENTER, L_SCALE
from components.colorization.color_bins import ColorBins, add_aux_bin_head
from components.generative.flow_matching import integrate
from components.utils.color_space import lab_to_rgb
from torch import nn

from .config import ColorizationConfigV3, FlowConfig, LossConfig, ModelConfig


def _flow_unet(cfg: ModelConfig) -> nn.Module:
    return TimeContextUNet(cfg, in_channels=3, out_channels=2)  # input: noisy ab (2) + L (1)


MODELS = {"flowunet": _flow_unet}


def uses_color_bins(loss_cfg: LossConfig) -> bool:
    return loss_cfg.kind == "color_bins"


def build_model(cfg: ModelConfig, loss_cfg: LossConfig | None = None, flow_cfg: FlowConfig | None = None) -> nn.Module:
    """Without ``loss_cfg`` / ``flow_cfg`` (and with ``cond_dim = repa_dim = 0``) this is the plain v3 network."""
    net = MODELS[cfg.name](cfg)
    if loss_cfg is not None and uses_color_bins(loss_cfg):
        if loss_cfg.bin_stride not in (1, 2, 4, 8):
            raise ValueError("loss.bin_stride must be 1, 2, 4 or 8")
        add_aux_bin_head(net, ColorBins(loss_cfg.bin_size).size, loss_cfg.bin_stride)
    if cfg.cond_dim > 0:
        add_condition_input(net, cfg.cond_dim)
    if cfg.repa_dim > 0:
        add_repa_head(net, cfg.repa_dim)
    if flow_cfg is not None and flow_cfg.cond_dropout > 0:
        add_null_condition(net)
    return net


def gray_features(teacher, l_norm: torch.Tensor) -> torch.Tensor:
    """Teacher features (B, D, h, w) of the gray image that belongs to normalized ``l_norm`` (no gradient).

    The color conversion runs in float32 outside autocast: under bf16 it would round the gray values, and the
    teacher's resizing is not implemented for bf16 on the CPU (the teacher applies its own mixed precision)."""
    device_type = l_norm.device.type
    with torch.autocast(device_type, enabled=False) if device_type in ("cuda", "cpu") else nullcontext():
        lightness = l_norm.float() * L_SCALE + L_CENTER
        rgb = lab_to_rgb(torch.cat((lightness, torch.zeros_like(lightness).repeat(1, 2, 1, 1)), dim=1))
        return teacher.features(rgb)


def predict(
    net: nn.Module,
    x_t: torch.Tensor,
    l_norm: torch.Tensor,
    t: torch.Tensor,
    channels_last: bool = False,
    *,
    cond: torch.Tensor | None = None,
    null: torch.Tensor | None = None,
    prediction: str = "v",
    x_floor: float = 0.05,
) -> tuple[torch.Tensor, dict]:
    """(velocity (B, 2, H, W), aux dict with "bins" logits and / or "repa" features when the network has them).

    ``null`` (B,) bool marks unconditional samples: their L is blanked (normalized 0 = mid grey).
    ``prediction="x"``: the network's output is the clean estimate; the velocity follows from the straight path.
    """
    if null is not None:
        l_norm = l_norm.masked_fill(null.view(-1, 1, 1, 1), 0.0)
    inputs = torch.cat((x_t, l_norm.to(x_t.dtype)), dim=1)
    if channels_last:
        inputs = inputs.contiguous(memory_format=torch.channels_last)
    out = net(inputs, t, cond, null)
    out, aux = out if isinstance(out, tuple) else (out, {})
    if prediction == "x":
        remaining = (1 - t.float()).clamp_min(x_floor).view(-1, 1, 1, 1)
        out = (out.float() - x_t.float()) / remaining
    return out, aux


def predict_velocity(
    net: nn.Module, x_t: torch.Tensor, l_norm: torch.Tensor, t: torch.Tensor, channels_last: bool = False, **kwargs
) -> torch.Tensor:
    return predict(net, x_t, l_norm, t, channels_last, **kwargs)[0]


@contextmanager
def cached_autocast_weights(net: nn.Module):
    """Let autocast keep its bf16 / fp16 copies of the weights for the whole ``with autocast(...)`` block.

    Autocast caches a weight's low-precision copy only for leaf tensors that require grad. A frozen network (the
    EMA copy, a checkpoint loaded for inference) does not, so every one of the ~100 forward passes of a sampling run
    converted all weights again. Marking them as requiring grad changes nothing else under ``no_grad`` /
    ``inference_mode`` (outputs are identical); it costs one low-precision copy of the weights in memory while
    sampling. The flags are restored on exit.
    """
    frozen = [p for p in net.parameters() if not p.requires_grad]
    for p in frozen:
        p.requires_grad_(True)
    try:
        yield
    finally:
        for p in frozen:
            p.requires_grad_(False)


class FlowColorizer(nn.Module):
    def __init__(
        self,
        net: nn.Module,
        cfg: FlowConfig,
        seed: int = 0,
        bins: ColorBins | None = None,
        bin_temperature: float = 0.38,
        bin_stride: int = 4,
        teacher=None,
    ):
        super().__init__()
        self.net, self.cfg, self.seed = net, cfg, seed
        self.teacher = teacher  # frozen feature extractor, only for networks with model.semantic_input
        self.bins, self.bin_temperature, self.bin_stride = bins, bin_temperature, bin_stride

    @classmethod
    def from_config(
        cls, net: nn.Module, cfg: ColorizationConfigV3, flow: FlowConfig | None = None, seed: int = 0, teacher=None
    ):
        """The sampler for a network built by ``build_model(cfg.model, cfg.loss, cfg.flow)``."""
        loss = cfg.loss
        bins = ColorBins(loss.bin_size) if uses_color_bins(loss) else None
        return cls(net, flow or cfg.flow, seed, bins, loss.temperature, loss.bin_stride, teacher)

    def _bin_estimate(self, logits: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """Sharpened color-bin estimate of the clean image, in flow units: (B, 2, H, W)."""
        # full precision: under bf16 autocast the einsum in ``decode`` would round the colors to ~0.5 Lab units
        device_type = logits.device.type
        with torch.autocast(device_type, enabled=False) if device_type in ("cuda", "cpu") else nullcontext():
            ab = self.bins.decode(logits.float(), self.bin_temperature)
        if self.bin_stride > 1:
            ab = F.interpolate(ab, scale_factor=self.bin_stride, mode="bilinear", align_corners=False)
        return ab[..., : size[0], : size[1]] / AB_SCALE * self.cfg.data_scale

    def _guided(self) -> bool:
        return self.cfg.guidance_scale != 1 and getattr(self.net, "null_emb", None) is not None

    def _velocity_fn(self, condition: torch.Tensor, cond: torch.Tensor | None = None):
        """Velocity for the solver. With a bin head and ``bin_guidance`` g > 0 the velocity is mixed with the one
        that heads straight for the bin estimate ``x1_bins``: ``(x1_bins - x_t) / (1 - t)`` (the same relation that
        links a clean-image estimate and a velocity on the straight path). g = 0 is the plain flow.

        With ``guidance_scale`` w != 1 the network runs on the conditional and the null batch and the velocity is
        ``v_null + w * (v_cond - v_null)``; the bin estimate comes from the conditional branch."""
        g = self.cfg.bin_guidance if self.bins is not None else 0.0
        floor = 1.0 / self.cfg.sample_steps  # never extrapolate past the end of the path
        options = {"prediction": self.cfg.prediction, "x_floor": self.cfg.x_floor}
        guided = self._guided()
        if guided:  # the doubled batch is the same in every step: build it once, not 2 x steps times
            n = len(condition)
            null = torch.cat((torch.zeros(n, dtype=torch.bool), torch.ones(n, dtype=torch.bool))).to(condition.device)
            condition2 = torch.cat((condition, condition))
            dense2 = None if cond is None else torch.cat((cond, cond))

        def fn(x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            if guided:
                n = len(x_t)
                both = torch.cat((x_t, x_t)), condition2, torch.cat((t, t))
                velocity, aux = predict(self.net, *both, cond=dense2, null=null, **options)
                conditional, unconditional = velocity.float().chunk(2)
                velocity = unconditional + self.cfg.guidance_scale * (conditional - unconditional)
                logits = aux["bins"][:n] if "bins" in aux else None
            else:
                velocity, aux = predict(self.net, x_t, condition, t, cond=cond, **options)
                velocity, logits = velocity.float(), aux.get("bins")
            if logits is None or g <= 0:
                return velocity
            x1_bins = self._bin_estimate(logits, x_t.shape[-2:]).to(x_t.dtype)
            remaining = (1 - t).clamp_min(floor).view(-1, 1, 1, 1)
            return (1 - g) * velocity + g * (x1_bins - x_t) / remaining

        return fn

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
        with cached_autocast_weights(self.net):
            dense_once = None
            if (
                getattr(self.net, "cond_proj", None) is not None
            ):  # the features of the gray image are shared by all samples
                if self.teacher is None:
                    raise ValueError("this model uses model.semantic_input: set FlowColorizer.teacher (--teacher ...)")
                dense_once = gray_features(self.teacher, l_norm)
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
                dense = None if dense_once is None else dense_once.repeat(len(group), 1, 1, 1)
                x = integrate(self._velocity_fn(condition, dense), noise, self.cfg.sample_steps, self.cfg.solver)
                samples.extend((x / self.cfg.data_scale).clamp(-1, 1).split(b))
        return torch.stack(samples)

    def forward(self, l_norm: torch.Tensor) -> torch.Tensor:
        """One sample (fixed by ``self.seed``)."""
        return self.sample(l_norm, 1)[0]
