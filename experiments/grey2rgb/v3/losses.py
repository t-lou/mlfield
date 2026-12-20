"""Flow-matching velocity loss, plus optional terms: color-bin classification and the semantic (perceptual) teacher
loss of the v1/v2 recipes, representation alignment with the teacher (REPA / iREPA) and a colorfulness term."""

import torch
import torch.nn.functional as F
from components.colorization.color import AB_SCALE
from components.utils.color_space import lab_to_rgb
from torch import nn

from experiments.grey2rgb.v2.teacher import SemanticTeacher, cosine_distance

from .config import LossConfig


def spatial_normalize(tokens: torch.Tensor, gamma: float, eps: float = 1e-6) -> torch.Tensor:
    """iREPA: per image and channel, subtract ``gamma`` * the spatial mean and divide by the spatial std. Removes the
    global component that dominates patch tokens and keeps the local structure the alignment should transfer."""
    tokens = tokens.float()
    mean = tokens.mean(dim=(2, 3), keepdim=True)
    std = tokens.std(dim=(2, 3), keepdim=True, unbiased=False)
    return (tokens - gamma * mean) / (std + eps)


def colorfulness(rgb: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Hasler-Suesstrunk colorfulness (as components.utils.image_metrics) of (B, 3, H, W) RGB in [0, 1], on the 0-255 scale: (B,). Differentiable
    (``eps`` keeps the square roots finite for a perfectly gray image)."""
    r, g, b = (rgb[:, i].float() * 255 for i in range(3))
    rg, yb = r - g, 0.5 * (r + g) - b
    sigma = (rg.var(dim=(1, 2)) + yb.var(dim=(1, 2)) + eps).sqrt()
    mean = (rg.mean(dim=(1, 2)) ** 2 + yb.mean(dim=(1, 2)) ** 2 + eps).sqrt()
    return sigma + 0.3 * mean


class FlowMatchingLoss(nn.Module):
    def __init__(
        self,
        cfg: LossConfig,
        teacher: SemanticTeacher | None = None,
        bin_loss: nn.Module | None = None,
        data_scale: float = 5.0,
    ):
        super().__init__()
        self.cfg, self.teacher, self.bin_loss, self.data_scale = cfg, teacher, bin_loss, data_scale

    def keep(self, target_ab: torch.Tensor) -> torch.Tensor:
        """(B,) bool: images with enough color to train or validate on."""
        return target_ab.norm(dim=1).mean(dim=(1, 2)) >= self.cfg.min_image_chroma

    def flow(self, pred: torch.Tensor, velocity: torch.Tensor, target_ab: torch.Tensor) -> torch.Tensor:
        """Velocity MSE. ``target_ab`` (Lab units) only selects and weights images / pixels. This is the value
        that selects ``best.pt``: it does not depend on the optional terms, so runs stay comparable."""
        chroma = target_ab.norm(dim=1, keepdim=True)
        keep = self.keep(target_ab).float()
        weight = 1 + self.cfg.chroma_weight * chroma / AB_SCALE
        weight = weight / weight.mean(dim=(2, 3), keepdim=True)
        error = ((pred.float() - velocity) ** 2 * weight).mean(dim=(1, 2, 3))
        return (error * keep).sum() / keep.sum().clamp_min(1)

    def estimate_rgb(self, pred, x_t, t, input_l) -> torch.Tensor:
        """Decoded clean-image estimate ``x_t + (1 - t) * v`` (with gradient)."""
        estimate = x_t.float() + (1 - t.float()).view(-1, 1, 1, 1) * pred.float()
        ab = (estimate / self.data_scale).clamp(-1, 1) * AB_SCALE
        return lab_to_rgb(torch.cat((input_l, ab), dim=1))

    def perceptual(self, pred_rgb, t, keep, reference) -> torch.Tensor:
        """Teacher-feature distance between the decoded estimate and the truth (``reference`` features)."""
        distance = cosine_distance(self.teacher.features(pred_rgb, grad=True), reference)
        weight = t.float() ** self.cfg.perceptual_time_power
        return (distance * weight * keep).sum() / keep.sum().clamp_min(1)

    def repa(self, student: torch.Tensor, reference: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        """1 - cos between projected student features and spatially normalized teacher tokens, at every t."""
        target = spatial_normalize(reference, self.cfg.repa_gamma)
        student = F.interpolate(student.float(), size=target.shape[-2:], mode="bilinear", align_corners=False)
        distance = (1 - F.cosine_similarity(student, target, dim=1)).mean(dim=(1, 2))
        return (distance * keep).sum() / keep.sum().clamp_min(1)

    def colorfulness(self, pred_rgb, target_rgb, t, keep) -> torch.Tensor:
        """Colorfulness gap to the true image in units of 100 (DDColor: 1 - CF / 100)."""
        estimate = colorfulness(pred_rgb)
        if self.cfg.colorfulness_mode == "absolute":
            gap = 1 - estimate / 100
        else:
            with torch.no_grad():
                truth = colorfulness(target_rgb)
            gap = F.relu(truth - estimate) / 100
        weight = t.float() ** self.cfg.perceptual_time_power
        return (gap * weight * keep).sum() / keep.sum().clamp_min(1)

    def forward(
        self,
        pred: torch.Tensor,
        velocity: torch.Tensor,
        target_ab: torch.Tensor,
        *,
        x_t: torch.Tensor | None = None,
        t: torch.Tensor | None = None,
        input_l: torch.Tensor | None = None,
        target_rgb: torch.Tensor | None = None,
        aux: dict | None = None,
        null: torch.Tensor | None = None,
        repa_active: bool = True,
    ) -> tuple[torch.Tensor, dict]:
        """``null`` (B,) bool: samples trained without the image condition. They only count for the flow loss; the
        terms that judge the *colorization of this image* skip them. ``repa_active=False`` (HASTE) drops REPA."""
        aux = aux or {}
        total = flow = self.flow(pred, velocity, target_ab)
        parts = {"flow": flow.detach()}
        keep = self.keep(target_ab).float()
        if null is not None:
            keep = keep * (~null).float()
        logits = aux.get("bins")
        if self.bin_loss is not None and logits is not None:
            conditional = slice(None) if null is None else ~null
            if null is None or not bool(null.all()):
                cross_entropy, _ = self.bin_loss(logits[conditional], target_ab[conditional])
                total = total + self.cfg.bin_weight * cross_entropy
                parts["color_ce"] = cross_entropy.detach()
        cfg = self.cfg
        want_perceptual = self.teacher is not None and cfg.perceptual_weight > 0
        want_repa = self.teacher is not None and cfg.repa_weight > 0 and repa_active and "repa" in aux
        want_color = cfg.colorfulness_weight > 0
        if want_perceptual or want_color:
            pred_rgb = self.estimate_rgb(pred, x_t, t, input_l)
        if want_perceptual or want_repa:
            reference = self.teacher.features(target_rgb)  # no gradient; shared by both terms
        if want_perceptual:
            perceptual = self.perceptual(pred_rgb, t, keep, reference)
            total = total + cfg.perceptual_weight * perceptual
            parts["perceptual"] = perceptual.detach()
        if want_repa:
            repa = self.repa(aux["repa"], reference, keep)
            total = total + cfg.repa_weight * repa
            parts["repa"] = repa.detach()
        if want_color:
            color = self.colorfulness(pred_rgb, target_rgb, t, keep)
            total = total + cfg.colorfulness_weight * color
            parts["colorfulness"] = color.detach()
        return total, parts
