"""Regression loss on normalized ab channels."""

import torch
import torch.nn.functional as F
from components.colorization.color import AB_SCALE
from torch import nn

from .config import LossConfig


class ColorizationLoss(nn.Module):
    def __init__(self, cfg: LossConfig):
        super().__init__()
        self.cfg = cfg

    def forward(self, pred: torch.Tensor, target_ab: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """``pred`` is ab / AB_SCALE, ``target_ab`` is in Lab units."""
        pred = pred.float()
        target = target_ab / AB_SCALE
        chroma = target_ab.norm(dim=1, keepdim=True)

        keep = (chroma.mean(dim=(1, 2, 3), keepdim=True) >= self.cfg.min_image_chroma).float()
        count = keep.sum().clamp_min(1)
        weight = 1 + self.cfg.chroma_weight * chroma / AB_SCALE
        weight = weight / weight.mean(dim=(2, 3), keepdim=True)

        pixel = F.smooth_l1_loss(pred, target, reduction="none", beta=self.cfg.smooth_l1_beta)
        pixel = ((pixel * weight).mean(dim=(1, 2, 3), keepdim=True) * keep).sum() / count

        diff = pred - target
        gradient = diff.diff(dim=-1).abs().mean(dim=(1, 2, 3)) + diff.diff(dim=-2).abs().mean(dim=(1, 2, 3))
        gradient = (gradient * keep.flatten()).sum() / count

        total = pixel + self.cfg.gradient_weight * gradient
        return total, {"pixel": pixel.detach(), "gradient": gradient.detach()}
