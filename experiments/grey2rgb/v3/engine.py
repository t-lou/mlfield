"""Validation: flow loss (cheap, all images) and sampling metrics (quality + diversity)."""

import math

import torch
from components.colorization.color import AB_SCALE, normalize_l, split_batch
from components.generative.flow_matching import interpolate, sample_times
from components.utils.color_space import lab_to_rgb
from components.utils.diversity_metrics import pairwise_distance, uncertainty_map
from components.utils.logger import logger
from components.utils.sample_vis import heatmap, save_sample_grid
from components.utils.train_utils import autocast, to_float

from experiments.grey2rgb.v1.engine import build_val_loader as build_val_loader  # re-export: same loader as v1
from experiments.grey2rgb.v2.metrics import compute_metrics_v2
from experiments.grey2rgb.v2.teacher import SemanticTeacher

from .config import ColorizationConfigV3
from .model import FlowColorizer, gray_features, predict_velocity

UNCERTAINTY_VMAX = 30.0  # ab units shown as full red in previews


@torch.inference_mode()
def evaluate_flow_loss(
    net, loader, device, cfg: ColorizationConfigV3, criterion, amp: str, teacher: SemanticTeacher | None = None
) -> float:
    """Same noise and times on every call, so values are comparable between validation steps."""
    was_training = net.training
    net.eval()
    total, count = 0.0, 0
    for i, batch in enumerate(loader):
        if batch is None:
            continue
        rgb = to_float(batch, device)
        input_l, target_ab = split_batch(rgb, cfg.data.gray_mode)
        generator = torch.Generator(device=device).manual_seed(i)
        x1 = target_ab / AB_SCALE * cfg.flow.data_scale
        noise = torch.randn(x1.shape, device=device, generator=generator)
        t = sample_times(len(x1), device, cfg.flow.time_sampling, generator)
        x_t, velocity = interpolate(x1, noise, t)
        with autocast(device, amp):
            l_norm = normalize_l(input_l)
            cond = gray_features(teacher, l_norm) if net.cond_proj is not None else None
            pred = predict_velocity(
                net, x_t, l_norm, t, cond=cond, prediction=cfg.flow.prediction, x_floor=cfg.flow.x_floor
            )
        colored = int(criterion.keep(target_ab).sum())
        total += float(criterion.flow(pred, velocity, target_ab)) * colored
        count += colored
    net.train(was_training)
    if count == 0:
        logger.warning("No color images in the validation set: flow_loss is undefined")
        return math.inf
    return total / count


@torch.inference_mode()
def evaluate_samples(
    model: FlowColorizer,
    loader,
    device,
    gray_mode: str,
    amp: str,
    num_samples: int,
    max_batches: int = 0,
    teacher: SemanticTeacher | None = None,
    preview_path=None,
    preview_images: int = 8,
    keep_per_image: bool = False,
    parallel: int = 1,
) -> tuple[dict, dict | None]:
    """Returns (mean metrics, per-image metrics or None).

    The v2 metric names hold the mean over samples (quality of one draw, comparable with v1/v2 runs). Added:
    ``delta_e_best`` (closest sample), ``delta_e_ensemble`` (mean of the samples), ``diversity_ab`` (mean distance
    between samples) and ``uncertainty_ab`` (mean per-pixel spread), all in Lab units.
    """
    was_training = model.training
    model.eval()
    per_image: dict[str, list[torch.Tensor]] = {}
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        if batch is None:
            continue
        rgb = to_float(batch, device)
        input_l, _ = split_batch(rgb, gray_mode)
        with autocast(device, amp):
            samples = model.sample(normalize_l(input_l), num_samples, seed=i * num_samples, parallel=parallel)
        samples_ab = samples.float() * AB_SCALE

        target_features = teacher.features(rgb) if teacher is not None else None  # once, not once per sample
        scored = [compute_metrics_v2(input_l, ab, rgb, teacher, target_features) for ab in samples_ab]
        metrics = {name: torch.stack([s[name] for s in scored]).mean(0) for name in scored[0]}
        metrics["delta_e_best"] = torch.stack([s["delta_e"] for s in scored]).amin(0)
        metrics["delta_e_ensemble"] = compute_metrics_v2(input_l, samples_ab.mean(0), rgb)["delta_e"]
        metrics["diversity_ab"] = pairwise_distance(samples_ab)
        metrics["uncertainty_ab"] = uncertainty_map(samples_ab).mean(dim=(1, 2))
        for name, values in metrics.items():
            per_image.setdefault(name, []).append(values.float().cpu())

        if preview_path is not None and preview_images > 0 and not (i > 0):
            n = min(preview_images, len(rgb))
            gray = lab_to_rgb(torch.cat((input_l[:n], torch.zeros_like(samples_ab[0, :n])), dim=1))
            colored = [lab_to_rgb(torch.cat((input_l[:n], ab[:n]), dim=1)) for ab in samples_ab]
            spread = heatmap(uncertainty_map(samples_ab[:, :n]), UNCERTAINTY_VMAX)
            # columns: input, samples, uncertainty, ground truth
            save_sample_grid(preview_path, [gray, *colored, spread, rgb[:n]])
    model.train(was_training)
    if not per_image:
        raise RuntimeError("Evaluation dataset contains no readable images")
    joined = {name: torch.cat(chunks) for name, chunks in per_image.items()}
    means = {name: float(v.mean()) for name, v in joined.items()}
    return means, ({name: v.tolist() for name, v in joined.items()} if keep_per_image else None)
