"""Flow-matching velocity loss."""

import torch
from torch import nn

from experiments.grey2rgb.v1.color import AB_SCALE

from .config import LossConfig


class FlowMatchingLoss(nn.Module):
    def __init__(self, cfg: LossConfig):
        super().__init__()
        self.cfg = cfg

    def keep(self, target_ab: torch.Tensor) -> torch.Tensor:
        """(B,) bool: images with enough color to train or validate on."""
        return target_ab.norm(dim=1).mean(dim=(1, 2)) >= self.cfg.min_image_chroma

    def forward(self, pred: torch.Tensor, velocity: torch.Tensor, target_ab: torch.Tensor) -> torch.Tensor:
        """``target_ab`` (Lab units) only selects and weights images / pixels."""
        chroma = target_ab.norm(dim=1, keepdim=True)
        keep = self.keep(target_ab).float()
        weight = 1 + self.cfg.chroma_weight * chroma / AB_SCALE
        weight = weight / weight.mean(dim=(2, 3), keepdim=True)
        error = ((pred.float() - velocity) ** 2 * weight).mean(dim=(1, 2, 3))
        return (error * keep).sum() / keep.sum().clamp_min(1)
