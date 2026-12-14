"""The fixed labeled / unlabeled split of one dataset, shared by training and evaluation."""

from __future__ import annotations

import torch


def split_indices(length: int, labeled_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    """Seeded permutation of ``range(length)`` cut into (labeled, unlabeled); the labeled count rounds down."""
    count = int(length * labeled_ratio)
    if count == 0 or count == length:
        raise ValueError("labeled_ratio must produce non-empty labeled and unlabeled subsets")
    indices = torch.randperm(length, generator=torch.Generator().manual_seed(seed)).tolist()
    return indices[:count], indices[count:]
