"""Mask prefetching utilities for DataLoader-based mask generation (for JEPA)."""

from types import SimpleNamespace

import torch
from components.self_supervised.i_jepa_masks import sample_context_and_target_masks

# In I-JEPA training, the mask generation and processing can be a bottleneck. This module provides functions to
# prefetch masks on the CPU (or any device) in a vectorized manner, avoiding Python loops and .item() calls. The
# masks are generated in batches and can be used directly in the DataLoader's collate_fn.


def generate_masks_for_batch(
    batch_size: int,
    grid_h: int,
    grid_w: int,
    context_scale_min: float,
    context_scale_max: float,
    target_scale_min: float,
    target_scale_max: float,
    aspect_ratio_min: float,
    aspect_ratio_max: float,
    num_target_blocks: int = 4,
    device: torch.device | None = None,
    context_aspect_ratio_min: float = 1.0,
    context_aspect_ratio_max: float = 1.0,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Generate context and target masks for a batch, exactly as ``I_JEPA.forward`` samples them.

    Uses ``i_jepa_masks.sample_rect_masks``: every rectangle keeps its sampled size (the position is uniform over
    the placements that fit into the grid), target blocks are independent, and the context is the context block
    *minus all target blocks* (the encoder never sees what it predicts). Sampling runs on the CPU and the masks
    are moved to ``device``.

    Returns:
        (context_masks, target_masks): (B, H*W) bool and a list of ``num_target_blocks`` (B, H*W) bool tensors.
    """
    if grid_h != grid_w:
        raise ValueError("I-JEPA mask sampling expects a square patch grid")
    cfg = SimpleNamespace(
        image_size=grid_h,
        patch_size=1,
        num_target_blocks=num_target_blocks,
        target_scale_min=target_scale_min,
        target_scale_max=target_scale_max,
        aspect_ratio_min=aspect_ratio_min,
        aspect_ratio_max=aspect_ratio_max,
        context_scale_min=context_scale_min,
        context_scale_max=context_scale_max,
        context_aspect_ratio_min=context_aspect_ratio_min,
        context_aspect_ratio_max=context_aspect_ratio_max,
    )
    context, targets = sample_context_and_target_masks(cfg, batch_size, torch.device("cpu"))
    if device is not None:
        context, targets = context.to(device), [t.to(device) for t in targets]
    return context, targets


def collate_fn_with_masks(
    batch,
    config,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Custom collate function that prefetches masks alongside images.

    Use this as the collate_fn for DataLoader when using mask prefetching.

    Args:
        batch: List of (image_tensor,) tuples from dataset
        config: IJEPAConfig object
        device: Device to generate masks on

    Returns:
        ``(images, context_masks, target_masks_list)`` ready for model forward().
    """
    # Stack images
    images = torch.stack([item[0] if isinstance(item, tuple) else item for item in batch])
    assert images.shape[1] == 3, "Images must have 3 channels (RGB)"
    assert images.shape[2] == config.image_size and images.shape[3] == config.image_size, (
        f"Images must be of size ({config.image_size}, {config.image_size}), got {images.shape[2:]}"
    )

    # Generate masks on CPU (or specified device)
    assert config.image_size % config.patch_size == 0, "Image size must be divisible by patch size"
    grid_h = config.image_size // config.patch_size
    grid_w = config.image_size // config.patch_size

    context_masks, target_masks = generate_masks_for_batch(
        batch_size=images.shape[0],
        grid_h=grid_h,
        grid_w=grid_w,
        context_scale_min=config.context_scale_min,
        context_scale_max=config.context_scale_max,
        context_aspect_ratio_min=config.context_aspect_ratio_min,
        context_aspect_ratio_max=config.context_aspect_ratio_max,
        target_scale_min=config.target_scale_min,
        target_scale_max=config.target_scale_max,
        aspect_ratio_min=config.aspect_ratio_min,
        aspect_ratio_max=config.aspect_ratio_max,
        num_target_blocks=config.num_target_blocks,
        device=device,
    )

    return images, context_masks, target_masks
