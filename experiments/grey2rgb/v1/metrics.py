"""Colorization metrics, including the predict-no-color baseline."""

import torch
from components.utils.color_space import lab_to_rgb, rgb_to_lab
from components.utils.image_metrics import colorfulness, psnr, ssim


def compute_metrics(input_l: torch.Tensor, pred_ab: torch.Tensor, target_rgb: torch.Tensor) -> dict:
    """All values are per image. ``gray_*`` is the predict-no-color baseline."""
    pred_rgb = lab_to_rgb(torch.cat((input_l, pred_ab), dim=1))
    gray_rgb = lab_to_rgb(torch.cat((input_l, torch.zeros_like(pred_ab)), dim=1))
    target_lab = rgb_to_lab(target_rgb)
    pred_lab = rgb_to_lab(pred_rgb)  # measured after gamut clipping
    delta_e = (pred_lab - target_lab).norm(dim=1)
    return {
        "delta_e": delta_e.mean(dim=(1, 2)),  # CIE76, lower is better
        "ab_mae": (pred_ab - target_lab[:, 1:]).abs().mean(dim=(1, 2, 3)),
        "ab_acc_10": ((pred_ab - target_lab[:, 1:]).norm(dim=1) < 10).float().mean(dim=(1, 2)),
        "psnr": psnr(pred_rgb, target_rgb),
        "ssim": ssim(pred_rgb, target_rgb),
        "colorfulness": colorfulness(pred_rgb),
        "colorfulness_target": colorfulness(target_rgb),
        "gray_delta_e": (rgb_to_lab(gray_rgb) - target_lab).norm(dim=1).mean(dim=(1, 2)),
        "gray_psnr": psnr(gray_rgb, target_rgb),
    }
