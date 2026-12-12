"""Diversity of several sampled predictions for the same input. ``samples`` is (N, B, C, H, W)."""

import torch


def uncertainty_map(samples: torch.Tensor) -> torch.Tensor:
    """(B, H, W): per-pixel spread across samples (root of the summed channel variances)."""
    return samples.float().var(dim=0, unbiased=False).sum(dim=1).sqrt()


def pairwise_distance(samples: torch.Tensor) -> torch.Tensor:
    """(B,): mean per-pixel L2 distance over all sample pairs; 0 for a single sample."""
    n = samples.shape[0]
    total = samples.new_zeros(samples.shape[1], dtype=torch.float32)
    for i in range(n):
        for j in range(i + 1, n):
            total += (samples[i].float() - samples[j].float()).norm(dim=1).mean(dim=(1, 2))
    return total / max(1, n * (n - 1) // 2)
