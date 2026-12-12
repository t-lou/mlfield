import torch
from torch import nn

from components.cnn.context_unet import ContextUNet
from components.cnn.context_unet_config import ContextUNetConfig
from components.cnn.global_context import GlobalContextModule, SceneFusion
from components.cnn.res_unet import ResUNet
from components.cnn.res_unet_config import ResUNetConfig


def small_cfg(**kwargs) -> ContextUNetConfig:
    values = dict(
        base_channels=8, channel_mults=[1, 2, 4], blocks_per_stage=1, context_depth=2, context_heads=2,
        scene_tokens=4, fusion_stages=2, refine_blocks=1,
    )  # fmt: skip
    return ContextUNetConfig(**{**values, **kwargs})


def randomize(model: nn.Module, seed: int = 0):
    """Break every zero initialization so that equivalence tests are not trivially satisfied."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=generator) * 0.1)


def test_global_context_module_is_identity_at_init_and_shapes():
    module = GlobalContextModule(16, depth=2, heads=2, scene_tokens=4).eval()
    x = torch.randn(2, 16, 5, 7)
    out, scene = module(x)
    assert out.shape == x.shape and scene.shape == (2, 4, 16)
    assert torch.allclose(out, x, atol=1e-6)


def test_global_context_without_scene_tokens():
    out, scene = GlobalContextModule(16, depth=1, heads=2, scene_tokens=0)(torch.randn(1, 16, 4, 4))
    assert out.shape == (1, 16, 4, 4) and scene is None


def test_scene_fusion_is_identity_at_init():
    fusion = SceneFusion(16, 16, 2).eval()
    x = torch.randn(2, 16, 6, 6)
    assert torch.allclose(fusion(x, torch.randn(2, 4, 16)), x, atol=1e-6)


def test_scene_fusion_ignores_the_scale_of_the_scene_tokens():
    fusion = SceneFusion(16, 16, 2).eval()
    randomize(fusion)
    x, scene = torch.randn(2, 16, 6, 6), torch.randn(2, 4, 16)
    assert torch.allclose(fusion(x, scene), fusion(x, scene * 1000), atol=1e-3)


def test_context_unet_contract_any_size_and_range():
    model = ContextUNet(small_cfg(), 1, 2, nn.Tanh())
    randomize(model)
    for h, w in [(16, 16), (37, 53)]:
        out = model(torch.randn(2, 1, h, w))
        assert out.shape == (2, 2, h, w) and out.abs().le(1).all()


def test_return_aux_and_semantic_head():
    model = ContextUNet(small_cfg(semantic_dim=5), 1, 2, nn.Tanh())
    out, aux = model(torch.randn(1, 1, 32, 32), return_aux=True)
    assert out.shape == (1, 2, 32, 32)
    assert aux["semantic"].shape == (1, 5, 8, 8) and aux["scene"].shape == (1, 4, 32)


def test_patch_size_two():
    model = ContextUNet(small_cfg(patch_size=2), 1, 2, nn.Tanh())
    randomize(model)
    assert model(torch.randn(1, 1, 33, 47)).shape == (1, 2, 33, 47)


def test_v1_weights_reproduce_v1_function():
    """The core migration claim: loading a ResUNet (no attention) into ContextUNet gives the same output."""
    res_cfg = ResUNetConfig(base_channels=8, channel_mults=[1, 2, 4], blocks_per_stage=1, attention_blocks=0)
    res = ResUNet(res_cfg, 1, 2, nn.Tanh())
    randomize(res)
    ctx = ContextUNet(small_cfg(), 1, 2, nn.Tanh())
    result = ctx.load_state_dict(res.state_dict(), strict=False)
    assert not result.unexpected_keys
    assert all(
        k.split(".")[0] in {"context", "after_context", "fuse", "refine_in", "refine"} for k in result.missing_keys
    )
    x = torch.randn(2, 1, 32, 32)
    assert torch.allclose(res.eval()(x), ctx.eval()(x), atol=1e-5)


def test_all_new_parameters_receive_gradient_after_one_step():
    """Zero-initialized residual branches must not deadlock each other."""
    model = ContextUNet(small_cfg(semantic_dim=3), 1, 2, nn.Tanh())
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    x = torch.randn(2, 1, 32, 32)
    for _ in range(12):  # chained zero-initialized layers wake up one after another
        optimizer.zero_grad()
        out, aux = model(x, return_aux=True)
        (out.square().mean() + aux["semantic"].square().mean() + (out - 0.3).abs().mean()).backward()
        grads = {n: p.grad for n, p in model.named_parameters()}
        optimizer.step()
    dead = [n for n, g in grads.items() if g is None or g.abs().max() == 0]
    assert not dead, dead


def test_context_depth_zero_and_no_refine():
    model = ContextUNet(small_cfg(context_depth=0, refine_blocks=0), 1, 2, nn.Tanh())
    randomize(model)
    assert model.context is None and model.refine_in is None and len(model.fuse) == 0
    assert model(torch.randn(1, 1, 16, 16)).shape == (1, 2, 16, 16)
