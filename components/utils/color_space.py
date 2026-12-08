"""Differentiable sRGB <-> CIELAB (D65) conversion in torch. Tensors are (B, C, H, W)."""

from functools import lru_cache

import torch

_RGB2XYZ = ((0.412453, 0.357580, 0.180423), (0.212671, 0.715160, 0.072169), (0.019334, 0.119193, 0.950227))
_WHITE = (0.950456, 1.0, 1.088754)
_DELTA = 6.0 / 29.0


@lru_cache(maxsize=16)
def _constants(device: torch.device, dtype: torch.dtype):
    """(RGB->XYZ, XYZ->RGB, white point), built once per device instead of per call."""
    # Ordinary tensors even if first requested under inference_mode, so autograd can use them later.
    with torch.inference_mode(False):
        forward = torch.tensor(_RGB2XYZ, dtype=torch.float64)
        to = {"device": device, "dtype": dtype}
        return forward.to(**to), torch.linalg.inv(forward).to(**to), torch.tensor(_WHITE).view(1, 3, 1, 1).to(**to)


def _matrix(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    return torch.einsum("ij,bjhw->bihw", m, x)


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """sRGB in [0, 1] -> L in [0, 100], ab roughly in [-110, 110]."""
    rgb = rgb.float()
    linear = torch.where(rgb > 0.04045, ((rgb.clamp_min(0.04045) + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    to_xyz, _, white = _constants(linear.device, linear.dtype)
    t = _matrix(linear, to_xyz) / white
    f = torch.where(t > _DELTA**3, t.clamp_min(_DELTA**3) ** (1 / 3), t / (3 * _DELTA**2) + 4 / 29)
    fx, fy, fz = f.unbind(1)
    return torch.stack((116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)), dim=1)


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    """Inverse of ``rgb_to_lab``; out-of-gamut values are clipped to [0, 1]."""
    lab = lab.float()
    luminance, a, b = lab.unbind(1)
    fy = (luminance + 16) / 116
    f = torch.stack((fy + a / 500, fy, fy - b / 200), dim=1)
    t = torch.where(f > _DELTA, f**3, 3 * _DELTA**2 * (f - 4 / 29))
    _, to_rgb, white = _constants(t.device, t.dtype)
    linear = _matrix(t * white, to_rgb).clamp(0, 1)
    rgb = torch.where(linear > 0.0031308, 1.055 * linear.clamp_min(0.0031308) ** (1 / 2.4) - 0.055, 12.92 * linear)
    return rgb.clamp(0, 1)


def gray_to_l(gray: torch.Tensor) -> torch.Tensor:
    """sRGB-encoded gray (B, 1, H, W) in [0, 1] -> L channel."""
    return rgb_to_lab(gray.expand(-1, 3, -1, -1))[:, :1]
