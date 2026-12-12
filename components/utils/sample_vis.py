"""Image grids for multi-sample predictions."""

from pathlib import Path

import torch
from torchvision.utils import save_image


def heatmap(values: torch.Tensor, vmax: float) -> torch.Tensor:
    """(B, H, W) -> (B, 3, H, W) blue (0) - green - red (>= vmax). A fixed ``vmax`` keeps images comparable."""
    x = (values.float() / vmax).clamp(0, 1)
    return torch.stack(((2 * x - 1).clamp(0, 1), 1 - (2 * x - 1).abs(), (1 - 2 * x).clamp(0, 1)), dim=1)


def save_sample_grid(path: str | Path, columns: list[torch.Tensor]) -> None:
    """``columns``: (B, 3, H, W) tensors in [0, 1]. Writes one row per image, one column per tensor."""
    rows = torch.stack([c.float().cpu() for c in columns], dim=1).flatten(0, 1)
    save_image(rows, path, nrow=len(columns))
