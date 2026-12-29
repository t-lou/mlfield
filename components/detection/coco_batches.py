"""Batch layout of COCO detection targets."""

from __future__ import annotations

import torch
from torch.utils.data import default_collate


def collate_coco_detection(batch):
    """Stack images and flatten the targets to one (N, 6) tensor ``[batch_index, x, y, w, h, class]``.

    ``default_collate`` stacks the images directly into shared memory inside a worker (no extra copy when the
    batch is handed to the main process); one flat target tensor is pinned and copied to the GPU in one go.
    """
    images, targets, image_ids = zip(*batch)
    rows = []
    for batch_index, image_targets in enumerate(targets):
        image_targets = image_targets.reshape(-1, 5).float()
        rows.append(torch.cat([image_targets.new_full((image_targets.shape[0], 1), batch_index), image_targets], 1))
    return default_collate(list(images)), torch.cat(rows), list(image_ids)


def split_flat_targets(targets: torch.Tensor, batch_size: int) -> list[torch.Tensor]:
    """Per-image (n_i, 5) tensors of a flat (N, 6) target tensor (rows are ordered by batch index)."""
    counts = torch.bincount(targets[:, 0].long(), minlength=batch_size).tolist()
    return list(targets[:, 1:].split(counts))
