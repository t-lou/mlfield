"""Classifier evaluation."""

from __future__ import annotations

import torch

from components.classification.classifier_model import (
    preprocess,
)


@torch.inference_mode()
def evaluate(model, loader, device, max_batches: int = -1) -> dict[str, float]:
    """Top-1 / top-5 accuracy (fractions) over ``loader`` (top-5 is top-k with k = min(5, number of classes))."""
    model.eval()
    correct1 = correct5 = total = 0
    for step, (images, labels) in enumerate(loader):
        if 0 <= max_batches <= step:
            break
        logits = model(preprocess(images.to(device, non_blocking=True)))
        labels = labels.to(device)
        top = logits.topk(min(5, logits.shape[1]), dim=1).indices
        hits = top == labels[:, None]
        correct1 += int(hits[:, 0].sum())
        correct5 += int(hits.any(dim=1).sum())
        total += len(labels)
    return {"top1": correct1 / max(1, total), "top5": correct5 / max(1, total)}
