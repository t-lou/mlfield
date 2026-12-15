"""Validation loop. Metric: mean Euclidean error of the gaze point in cm (lower is better)."""

import torch
from components.gaze.itracker import euclidean_loss, mean_error_cm
from components.utils.train_utils import autocast


def batch_to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


@torch.inference_mode()
def evaluate(model, loader, device: torch.device, amp: str) -> dict:
    was_training = model.training
    model.eval()
    totals = {"loss": 0.0, "error_cm": 0.0}
    count = 0
    for batch in loader:
        batch = batch_to_device(batch, device)
        with autocast(device, amp):
            pred = model.forward_batch(batch)
        n = batch["gaze"].shape[0]
        totals["loss"] += euclidean_loss(pred.float(), batch["gaze"]).item() * n
        totals["error_cm"] += mean_error_cm(pred.float(), batch["gaze"]).item() * n
        count += n
    model.train(was_training)
    if count == 0:
        raise RuntimeError("Validation dataset is empty")
    return {name: total / count for name, total in totals.items()}
