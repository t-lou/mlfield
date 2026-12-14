"""v1 regression loss plus two semantic terms (both optional, both need the frozen teacher)."""

import torch
import torch.nn.functional as F
from components.colorization.color import AB_SCALE
from components.utils.color_space import lab_to_rgb
from torch import nn

from experiments.grey2rgb.v1.losses import ColorizationLoss

from .config import LossConfig
from .teacher import SemanticTeacher, cosine_distance


class ColorizationLossV2(nn.Module):
    def __init__(self, cfg: LossConfig, teacher: SemanticTeacher | None = None, bin_loss=None):
        super().__init__()
        self.cfg, self.teacher = cfg, teacher
        # v1 term, unchanged (LossConfig extends the v1 one), or the color-bin classification loss
        self.bin_loss = bin_loss
        self.base = bin_loss if bin_loss is not None else ColorizationLoss(cfg)

    def forward(
        self,
        pred: torch.Tensor,
        target_ab: torch.Tensor,
        input_l: torch.Tensor,
        target_rgb: torch.Tensor,
        aux: dict | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """``pred`` is ab / AB_SCALE, ``target_ab`` and ``input_l`` are in Lab units, ``target_rgb`` in [0, 1]."""
        total, parts = self.base(pred, target_ab)
        c = self.cfg
        if self.teacher is None or not (c.perceptual_weight or c.distill_weight):
            return total, parts

        # Same rule as v1: (near-)grayscale training images carry no color signal.
        keep = (target_ab.norm(dim=1).mean(dim=(1, 2)) >= c.min_image_chroma).float()
        count = keep.sum().clamp_min(1)
        reference = self.teacher.features(target_rgb)  # (B, D, h, w), no gradient

        if c.perceptual_weight:
            if self.bin_loss is None:
                pred_ab = pred.float() * AB_SCALE
            else:  # decode the logits (differentiable) and bring them to input resolution
                pred_ab = self.bin_loss.bins.decode(pred, c.temperature)
                pred_ab = F.interpolate(pred_ab, scale_factor=c.bin_stride, mode="bilinear", align_corners=False)
                pred_ab = pred_ab[..., : input_l.shape[-2], : input_l.shape[-1]]
            pred_rgb = lab_to_rgb(torch.cat((input_l, pred_ab), dim=1))
            perceptual = (cosine_distance(self.teacher.features(pred_rgb, grad=True), reference) * keep).sum() / count
            total = total + c.perceptual_weight * perceptual
            parts["perceptual"] = perceptual.detach()
        if c.distill_weight and aux is not None and "semantic" in aux:
            distill = (cosine_distance(aux["semantic"], reference) * keep).sum() / count
            total = total + c.distill_weight * distill
            parts["distill"] = distill.detach()
        return total, parts
