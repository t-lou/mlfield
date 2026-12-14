"""Task definition: normalized L is the model input, scaled ab is the output."""

import torch

from components.utils.color_space import gray_to_l, rgb_to_lab

L_CENTER, L_SCALE, AB_SCALE = 50.0, 50.0, 110.0


def split_batch(rgb: torch.Tensor, gray_mode: str = "lab"):
    """RGB target -> (L model input, ab target), both in Lab units."""
    lab = rgb_to_lab(rgb)
    if gray_mode == "lab":
        return lab[:, :1], lab[:, 1:]
    if gray_mode == "luma":
        weights = rgb.new_tensor((0.299, 0.587, 0.114)).view(1, 3, 1, 1)
        return gray_to_l((rgb * weights).sum(1, keepdim=True)), lab[:, 1:]
    raise ValueError(f"Unknown gray_mode: {gray_mode}")


def normalize_l(l_: torch.Tensor) -> torch.Tensor:
    return (l_ - L_CENTER) / L_SCALE


def grayscale_to_l(gray: torch.Tensor, gray_mode: str) -> torch.Tensor:
    """Convert an encoded grayscale image to the L channel used by the selected training mode."""
    if gray_mode == "lab":
        return gray * 100
    if gray_mode == "luma":
        return gray_to_l(gray)
    raise ValueError(f"Unknown gray_mode: {gray_mode}")
