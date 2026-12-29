"""Validation loop with optional teacher metrics and per-image output (for paired comparisons)."""

import torch
from components.colorization.color import AB_SCALE, normalize_l, split_batch
from components.utils.color_space import lab_to_rgb
from components.utils.train_utils import autocast, to_float
from torchvision.utils import save_image

from experiments.grey2rgb.v1.engine import build_val_loader as build_val_loader  # re-export: same loader as v1

from .metrics import compute_metrics_v2
from .teacher import SemanticTeacher


@torch.inference_mode()
def evaluate_loader(
    model,
    loader,
    device,
    gray_mode: str,
    amp: str,
    teacher: SemanticTeacher | None = None,
    preview_path=None,
    preview_images: int = 8,
    keep_per_image: bool = False,
) -> tuple[dict, dict | None]:
    """Returns (mean metrics, per-image metrics or None). Works for any model with the L -> ab contract,
    including v1 models, so both versions are scored by the exact same code."""
    was_training = model.training
    model.eval()
    totals: dict[str, torch.Tensor] = {}
    per_image: dict[str, list[torch.Tensor]] = {}
    count = 0
    for i, batch in enumerate(loader):
        if batch is None:
            continue
        rgb = to_float(batch, device)
        input_l, _ = split_batch(rgb, gray_mode)
        with autocast(device, amp):
            pred = model(normalize_l(input_l))
        pred_ab = pred.float() * AB_SCALE
        for name, values in compute_metrics_v2(input_l, pred_ab, rgb, teacher).items():
            totals[name] = totals.get(name, 0.0) + values.sum()  # device tensor: no sync per batch
            if keep_per_image:
                per_image.setdefault(name, []).append(values)
        count += rgb.shape[0]

        if i == 0 and preview_path is not None and preview_images > 0:
            n = min(preview_images, rgb.shape[0])
            gray = lab_to_rgb(torch.cat((input_l[:n], torch.zeros_like(pred_ab[:n])), dim=1))
            colored = lab_to_rgb(torch.cat((input_l[:n], pred_ab[:n]), dim=1))
            save_image(torch.cat((gray, colored, rgb[:n])), preview_path, nrow=n)  # rows: input, prediction, truth
    model.train(was_training)
    if count == 0:
        raise RuntimeError("Evaluation dataset contains no readable images")
    means = {name: float(total) / count for name, total in totals.items()}
    return means, ({name: torch.cat(chunks).tolist() for name, chunks in per_image.items()} if keep_per_image else None)
