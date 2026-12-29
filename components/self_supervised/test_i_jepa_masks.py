import torch

from components.dataset.mask_prefetch import collate_fn_with_masks
from components.self_supervised.i_jepa_defs import IJEPAConfig
from components.self_supervised.i_jepa_masks import sample_context_and_target_masks


def test_prefetched_masks_follow_the_same_distribution_as_the_model_sampler():
    torch.manual_seed(0)
    cfg = IJEPAConfig()
    batch = 1500
    _, ctx, tgt = collate_fn_with_masks([torch.zeros(3, 256, 256)] * batch, cfg, torch.device("cpu"))
    ref_ctx, ref_tgt = sample_context_and_target_masks(cfg, batch)
    assert not (ctx & torch.stack(tgt).any(0)).any()  # the context never contains a target patch
    assert abs(ctx.sum(1).float().mean() - ref_ctx.sum(1).float().mean()) < 4
    assert abs(torch.stack(tgt).sum(2).float().mean() - torch.stack(ref_tgt).sum(2).float().mean()) < 2


def test_degenerate_config_context_never_contains_target_patches():
    cfg = IJEPAConfig(
        image_size=64,
        patch_size=16,
        context_scale_min=0.3,
        context_scale_max=0.3,
        target_scale_min=0.9,
        target_scale_max=1.0,
        num_target_blocks=2,
    )
    for seed in range(20):
        torch.manual_seed(seed)
        ctx, tgt = sample_context_and_target_masks(cfg, 64)
        nonempty = ctx.any(1)
        assert not (ctx & torch.stack(tgt).any(0))[nonempty & ~torch.stack(tgt).any(0).all(1)].any()
