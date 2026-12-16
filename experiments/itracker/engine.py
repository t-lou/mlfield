"""Validation loop. Metric: mean Euclidean error of the gaze point in cm (lower is better)."""

import torch
from components.gaze.itracker import euclidean_loss, mean_error_cm
from components.utils.train_utils import autocast


def batch_to_device(batch: dict, device: torch.device, channels_last: bool = False) -> dict:
    out = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            value = value.to(device, non_blocking=True)
            if channels_last and value.ndim == 4:
                value = value.contiguous(memory_format=torch.channels_last)
        out[key] = value
    return out


@torch.inference_mode()
def evaluate(model, loader, device: torch.device, amp: str, channels_last: bool = False) -> dict:
    was_training = model.training
    model.eval()
    totals = {"loss": torch.zeros((), device=device), "error_cm": torch.zeros((), device=device)}
    count = 0
    for batch in loader:
        batch = batch_to_device(batch, device, channels_last)
        with autocast(device, amp):
            pred = model.forward_batch(batch)
        n = batch["gaze"].shape[0]
        totals["loss"] += euclidean_loss(pred.float(), batch["gaze"]) * n  # no host sync per batch
        totals["error_cm"] += mean_error_cm(pred.float(), batch["gaze"]) * n
        count += n
    model.train(was_training)
    if count == 0:
        raise RuntimeError("Validation dataset is empty")
    return {name: total.item() / count for name, total in totals.items()}
