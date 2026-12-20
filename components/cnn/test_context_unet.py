import pytest
import torch
import torch.nn.functional as F
from torch import nn

from components.cnn.blocks import ResBlock
from components.cnn.context_unet import ContextUNet
from components.cnn.context_unet_config import ContextUNetConfig
from components.cnn.efficient_blocks import EfficientResBlock, UpsampleConv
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


# --- performance variants must not change results ----------------------------------------------------------


def grads(model, x):
    out = model(x)
    return out.detach(), torch.autograd.grad(out.square().sum() + out.abs().sum(), [x, *model.parameters()])


def test_efficient_res_block_matches_res_block_exactly():
    torch.manual_seed(0)
    plain, lean = ResBlock(8, 16, dropout=0.0), EfficientResBlock(8, 16, dropout=0.0)
    randomize(plain)
    lean.load_state_dict(plain.state_dict())  # same keys
    assert list(plain.state_dict()) == list(lean.state_dict())
    x = torch.randn(2, 8, 12, 12, requires_grad=True)
    (y0, g0), (y1, g1) = grads(plain.train(), x), grads(lean.train(), x)
    assert torch.equal(y0, y1) and all(torch.equal(a, b) for a, b in zip(g0, g1))
    assert torch.equal(plain.eval()(x), lean.eval()(x))


def test_efficient_res_block_keeps_dropout_rng_semantics():
    torch.manual_seed(1)
    plain, lean = ResBlock(8, 8, dropout=0.5), EfficientResBlock(8, 8, dropout=0.5)
    randomize(plain)
    lean.load_state_dict(plain.state_dict())
    x = torch.randn(2, 8, 6, 6, requires_grad=True)
    torch.manual_seed(5)
    y0 = plain.train()(x)
    torch.manual_seed(5)
    y1 = lean.train()(x)
    assert torch.equal(y0, y1)


def saved_feature_maps(model, x) -> float:
    """Bytes autograd keeps for backward (parameters excluded, shared storage counted once), in input-sized maps."""
    params = {p.data_ptr() for p in model.parameters()}
    seen, total = set(), [0]

    def pack(t):
        key = t.untyped_storage().data_ptr()
        if t.data_ptr() not in params and key not in seen:
            seen.add(key)
            total[0] += t.untyped_storage().nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        model.train()(x)
    return total[0] / (x.numel() * x.element_size())


def test_efficient_res_block_saves_two_feature_maps_instead_of_six():
    x = torch.randn(2, 16, 16, 16, requires_grad=True)
    assert saved_feature_maps(ResBlock(16, 16), x) == pytest.approx(6, abs=0.01)
    assert saved_feature_maps(EfficientResBlock(16, 16), x) == pytest.approx(2, abs=0.01)  # the inputs of both halves


@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize("channels_last", [False, True])
@pytest.mark.parametrize("frozen", [False, True])  # warm starts freeze parts of a block for a while
@pytest.mark.parametrize("input_grad", [False, True])
@pytest.mark.parametrize("sizes", [(8, 8), (8, 16)])
def test_efficient_res_block_gradients_equal_res_block(sizes, input_grad, frozen, channels_last, autocast):
    torch.manual_seed(0)
    plain, lean = ResBlock(*sizes), EfficientResBlock(*sizes)
    randomize(plain)
    lean.load_state_dict(plain.state_dict())
    x = torch.randn(2, sizes[0], 10, 10)
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
        plain, lean = plain.to(memory_format=torch.channels_last), lean.to(memory_format=torch.channels_last)
    x.requires_grad_(input_grad)
    results = []
    for block in (plain, lean):
        if frozen:
            block.norm1.weight.requires_grad_(False)
            block.conv1.weight.requires_grad_(False)
            block.conv2.bias.requires_grad_(False)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
            y = block.train()(x)
        trainable = [p for p in block.parameters() if p.requires_grad]
        grads = torch.autograd.grad(
            y.float().square().sum() + y.float().abs().sum(), [*([x] if input_grad else []), *trainable]
        )
        results.append((y.detach(), grads))
    (y0, g0), (y1, g1) = results
    torch.testing.assert_close(y1, y0, atol=0, rtol=0)  # same kernels, same inputs: the recomputation is exact
    for a, b in zip(g0, g1):
        torch.testing.assert_close(b, a, atol=1e-6 if not autocast else 1e-2, rtol=1e-5 if not autocast else 1e-2)


def test_efficient_res_block_trains_like_res_block_for_several_steps():
    torch.manual_seed(0)
    plain, lean = ResBlock(8, 16), EfficientResBlock(8, 16)
    randomize(plain)
    lean.load_state_dict(plain.state_dict())
    optimizers = [torch.optim.SGD(m.parameters(), lr=0.05) for m in (plain, lean)]
    x = torch.randn(4, 8, 8, 8)
    for _ in range(5):
        for model, optimizer in zip((plain, lean), optimizers):
            optimizer.zero_grad()
            model.train()(x).square().mean().backward()
            optimizer.step()
    for a, b in zip(plain.parameters(), lean.parameters()):
        torch.testing.assert_close(b, a, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("size", [(8, 8), (7, 5), (1, 1), (3, 10)])
@pytest.mark.parametrize("bias", [True, False])
def test_upsample_conv_equals_upsample_then_conv(size, bias):
    torch.manual_seed(0)
    reference = nn.Conv2d(6, 4, 3, padding=1, bias=bias)
    fused = UpsampleConv(6, 4, 3, padding=1, bias=bias)
    fused.load_state_dict(reference.state_dict())  # plain Conv2d weights load
    x = torch.randn(2, 6, *size, requires_grad=True)
    expected = reference(F.interpolate(x, scale_factor=2, mode="nearest"))
    actual = fused(x)
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    g0 = torch.autograd.grad(expected.square().sum(), [x, reference.weight])
    g1 = torch.autograd.grad(actual.square().sum(), [x, fused.weight])
    for a, b in zip(g0, g1):
        torch.testing.assert_close(b, a, atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize("flags", [dict(memory_efficient=False, fused_upsample=False)])
def test_context_unet_fast_paths_equal_reference_paths(flags):
    torch.manual_seed(0)
    fast = ContextUNet(small_cfg(), 1, 2, nn.Tanh()).train()
    slow = ContextUNet(small_cfg(**flags), 1, 2, nn.Tanh()).train()
    randomize(fast)
    slow.load_state_dict(fast.state_dict())  # identical keys and shapes
    x = torch.randn(2, 1, 24, 40, requires_grad=True)
    (y0, g0), (y1, g1) = grads(slow, x), grads(fast, x)
    torch.testing.assert_close(y1, y0, atol=1e-5, rtol=1e-5)
    for a, b in zip(g0, g1):
        torch.testing.assert_close(b, a, atol=1e-3, rtol=1e-3)


def test_efficient_block_is_skipped_under_stage_checkpointing():
    model = ContextUNet(small_cfg(activation_checkpointing=True), 1, 2, nn.Tanh())
    assert not any(isinstance(m, EfficientResBlock) for m in model.modules())
    assert any(isinstance(m, EfficientResBlock) for m in ContextUNet(small_cfg(), 1, 2, nn.Tanh()).modules())
