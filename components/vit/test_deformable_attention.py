import pytest
import torch

from components.detection.deformable_transformer import DeformableEncoder, SimpleFeaturePyramid
from components.detection.detr import (
    DeTr,
    DetrArchConfig,
    DetrVariant,
    HungarianMatcher,
    SetCriterion,
    _outputs_to_float,
)
from components.vit.deformable_attention import (
    MSDeformAttn,
    ms_deform_attn_core,
    set_deformable_impl,
    sine_position_embedding_2d,
)


def _naive_core(value, shapes, locations, weights):
    """Per-sample bilinear interpolation with explicit loops (zero padding outside the map)."""
    B, _, H, d = value.shape
    _, Nq, _, L, P, _ = locations.shape
    out = torch.zeros(B, Nq, H, d)
    start = 0
    for lvl, (h, w) in enumerate(shapes):
        v = value[:, start : start + h * w].reshape(B, h, w, H, d)
        start += h * w
        for b in range(B):
            for q in range(Nq):
                for hd in range(H):
                    for p in range(P):
                        x = locations[b, q, hd, lvl, p, 0] * w - 0.5
                        y = locations[b, q, hd, lvl, p, 1] * h - 0.5
                        x0, y0 = int(torch.floor(x)), int(torch.floor(y))
                        acc = torch.zeros(d)
                        for yy, wy in ((y0, 1 - (y - y0)), (y0 + 1, y - y0)):
                            for xx, wx in ((x0, 1 - (x - x0)), (x0 + 1, x - x0)):
                                if 0 <= yy < h and 0 <= xx < w:
                                    acc += v[b, yy, xx, hd] * wy * wx
                        out[b, q, hd] += weights[b, q, hd, lvl, p] * acc
    return out.reshape(B, Nq, H * d)


def test_core_matches_naive_bilinear_sampling_including_out_of_bounds():
    torch.manual_seed(0)
    shapes = [(5, 6), (3, 3)]
    value = torch.randn(2, 30 + 9, 2, 4)
    locations = torch.rand(2, 3, 2, 2, 3, 2) * 1.4 - 0.2  # some points fall outside [0, 1]
    weights = torch.rand(2, 3, 2, 2, 3).softmax(-1)
    torch.testing.assert_close(
        ms_deform_attn_core(value, shapes, locations, weights, impl="torch"),
        _naive_core(value, shapes, locations, weights),
        atol=1e-5,
        rtol=1e-5,
    )


def test_pixel_center_sample_returns_that_pixel():
    value = torch.arange(12.0).view(1, 12, 1, 1)
    loc = torch.tensor([[[[[[(2 + 0.5) / 4, (1 + 0.5) / 3]]]]]])  # x=2, y=1 of a 3x4 map
    out = ms_deform_attn_core(value, [(3, 4)], loc, torch.ones(1, 1, 1, 1, 1), impl="torch")
    assert out.item() == pytest.approx(6.0)  # row 1, col 2


@pytest.mark.parametrize("ref_dim", [2, 4])
def test_attention_shapes_and_gradients(ref_dim):
    attn = MSDeformAttn(64, 4, 2, 3, impl="torch")
    # offsets/weights start at zero (as in the paper), which blocks the query gradient; perturb them
    torch.nn.init.normal_(attn.sampling_offsets.weight, std=0.1)
    torch.nn.init.normal_(attn.attention_weights.weight, std=0.1)
    shapes = [(8, 8), (4, 4)]
    query = torch.randn(2, 10, 64, requires_grad=True)
    memory = torch.randn(2, 80, 64, requires_grad=True)
    ref = torch.rand(2, 10, 2, ref_dim)
    out = attn(query, ref, memory, shapes)
    assert out.shape == (2, 10, 64)
    out.square().mean().backward()
    assert query.grad.abs().sum() > 0 and memory.grad.abs().sum() > 0
    assert attn.sampling_offsets.weight.grad is not None


def test_sine_embedding_shape_and_pyramid_levels():
    assert sine_position_embedding_2d(5, 7, 64).shape == (35, 64)
    feats = torch.randn(2, 64, 5, 7)
    shapes = [tuple(f.shape[-2:]) for f in SimpleFeaturePyramid(64, 64, 3)(feats)]
    assert shapes == [(10, 14), (5, 7), (3, 4)]
    encoder = DeformableEncoder(64, 2, 4, 3, 2)
    set_deformable_impl(encoder, "torch")
    memory, spatial = encoder(feats)
    assert spatial == shapes and memory.shape == (2, 140 + 35 + 12, 64)


@pytest.mark.parametrize("levels,refine", [(1, False), (3, True)])
def test_deformable_detr_forward_backward_and_aux_loss(levels, refine):
    torch.manual_seed(1)
    arch = DetrArchConfig(
        variant=DetrVariant.S,
        deformable_impl="torch",
        attention="deformable",
        deformable_levels=levels,
        box_refine=refine,
    )
    model = DeTr(num_classes=3, arch=arch).train()
    images = torch.randn(2, 3, 64, 96)
    out, distill = model(images)
    queries = arch.num_queries
    assert out["pred_logits"].shape == (2, queries, 4) and out["pred_boxes"].shape == (2, queries, 4)
    assert len(out["aux_outputs"]) == arch.num_layers - 1
    assert ((out["pred_boxes"] >= 0) & (out["pred_boxes"] <= 1)).all() and distill == 0
    targets = [
        {"boxes": torch.tensor([[0.5, 0.5, 0.2, 0.3]]), "labels": torch.tensor([1])},
        {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)},
    ]
    criterion = SetCriterion(3, HungarianMatcher())
    result = criterion(_outputs_to_float(out), targets)
    assert "loss_aux" in result and result["loss"] > result["loss_aux"]
    result["loss"].backward()
    assert all(p.grad is not None for p in model.decoder.layers[0].cross_attn.parameters())
    assert model.encoder.layers[0].self_attn.sampling_offsets.weight.grad is not None
    # evaluation returns the final layer only
    assert "aux_outputs" not in model.eval()(images)[0]


def test_standard_detr_unchanged_and_decode_matches_forward():
    model = DeTr(num_classes=2).eval()
    images = torch.randn(1, 3, 32, 32)
    out, _ = model(images)
    decoded, hs = model.decode(model.backbone.forward_detr(images))
    torch.testing.assert_close(out["pred_logits"], decoded["pred_logits"])
    assert hs.shape == (1, 50, 192) and "aux_outputs" not in out


def test_gradient_checkpointing_matches_plain_backward():
    grads = []
    for checkpointed in (False, True):
        torch.manual_seed(1)
        model = DeTr(
            3, DetrArchConfig(deformable_impl="torch", attention="deformable"), gradient_checkpointing=checkpointed
        ).train()
        torch.manual_seed(2)
        out, _ = model(torch.randn(2, 3, 64, 64))
        (out["pred_logits"].square().mean() + sum(a["pred_boxes"].mean() for a in out["aux_outputs"])).backward()
        grads.append(model.decoder.layers[0].cross_attn.value_proj.weight.grad.clone())
    torch.testing.assert_close(grads[0], grads[1])


def test_sampling_geometry_and_boxes_stay_fp32_under_autocast():
    model = DeTr(3, DetrArchConfig(deformable_impl="torch", attention="deformable")).eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        out, _ = model(torch.randn(1, 3, 64, 64))
    assert out["pred_boxes"].dtype == torch.float32


def test_chunked_recomputed_core_matches_unchunked_values_and_gradients():
    torch.manual_seed(0)
    shapes = [(6, 7), (3, 4)]
    results = []
    for max_bytes in (None, 1):  # 1 byte -> minimum chunk size, forces chunking + recomputation
        torch.manual_seed(1)
        value = torch.randn(2, 54, 2, 4, requires_grad=True)
        loc = (torch.rand(2, 700, 2, 2, 3, 2) * 1.2 - 0.1).requires_grad_()
        weights = torch.rand(2, 700, 2, 2, 3).softmax(-1).requires_grad_()
        out = ms_deform_attn_core(
            value, shapes, loc, weights, impl="torch", max_chunk_bytes=max_bytes, recompute=max_bytes is not None
        )
        out.square().sum().backward()
        results.append((out, value.grad, loc.grad, weights.grad))
    for plain, chunked in zip(*results):
        torch.testing.assert_close(plain, chunked, atol=1e-5, rtol=1e-5)


def test_defaults_are_the_fast_configuration_and_low_memory_is_plumbed_to_attention():
    arch = DetrArchConfig(deformable_impl="torch", attention="deformable")
    assert arch.deformable_levels == 2 and not arch.low_memory
    model = DeTr(3, DetrArchConfig(deformable_impl="torch", attention="deformable", low_memory=True))
    attention_modules = [m for m in model.modules() if isinstance(m, MSDeformAttn)]
    assert attention_modules and all(m.low_memory for m in attention_modules)
    assert not any(m.low_memory for m in DeTr(3, arch).modules() if isinstance(m, MSDeformAttn))


def test_low_memory_training_matches_default_training():
    grads = []
    for low_memory in (False, True):
        torch.manual_seed(1)
        model = DeTr(
            3,
            DetrArchConfig(deformable_impl="torch", attention="deformable", deformable_levels=2, low_memory=low_memory),
        ).train()
        torch.manual_seed(2)
        out, _ = model(torch.randn(2, 3, 64, 64))
        out["pred_logits"].square().mean().backward()
        grads.append(model.encoder.layers[0].self_attn.value_proj.weight.grad.clone())
    torch.testing.assert_close(grads[0], grads[1])


# --------------------------------------------------------------------------- #
# Implementation choice: "kernels" is the default, "torch" is explicit, nothing falls back automatically
# --------------------------------------------------------------------------- #
class _FakeKernelOps:
    """Stands in for the hub package with the same call contract, computed with the torch implementation."""

    def __init__(self):
        self.forward_calls = 0
        self.backward_calls = 0
        self.steps = []

    @staticmethod
    def _core(value, shapes, locations, weights):
        return ms_deform_attn_core(
            value, [tuple(map(int, s)) for s in shapes.tolist()], locations, weights, impl="torch"
        )

    def ms_deform_attn_forward(self, value, shapes, level_start, locations, weights, step):
        assert shapes.dtype == torch.int64 and level_start.dtype == torch.int64
        assert level_start.tolist() == [0, int(shapes[0, 0] * shapes[0, 1])]
        assert value.dtype == locations.dtype == weights.dtype == torch.float32
        self.forward_calls += 1
        self.steps.append(step)
        return self._core(value, shapes, locations, weights)

    def ms_deform_attn_backward(self, value, shapes, level_start, locations, weights, grad_output, step):
        self.backward_calls += 1
        value, locations, weights = (t.detach().requires_grad_() for t in (value, locations, weights))
        with torch.enable_grad():
            out = self._core(value, shapes, locations, weights)
        return torch.autograd.grad(out, (value, locations, weights), grad_output)


def test_kernel_wrapper_forward_and_backward_match_torch_core():
    from components.vit.deformable_attention import _ms_deform_attn_kernel

    torch.manual_seed(0)
    shapes = [(5, 6), (3, 3)]
    value = torch.randn(3, 39, 2, 4, requires_grad=True)
    locations = (torch.rand(3, 5, 2, 2, 3, 2) * 1.2 - 0.1).requires_grad_()
    weights = torch.rand(3, 5, 2, 2, 3).softmax(-1).requires_grad_()
    expected = ms_deform_attn_core(value, shapes, locations, weights, impl="torch")
    expected_grads = torch.autograd.grad(expected.square().sum(), (value, locations, weights))

    ops = _FakeKernelOps()
    out = _ms_deform_attn_kernel(value, shapes, locations, weights, ops=ops)
    grads = torch.autograd.grad(out.square().sum(), (value, locations, weights))
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)
    for got, want in zip(grads, expected_grads):
        torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)
    assert (ops.forward_calls, ops.backward_calls, ops.steps) == (1, 1, [3])


def test_kernel_wrapper_casts_low_precision_inputs_to_fp32():
    from components.vit.deformable_attention import _ms_deform_attn_kernel

    shapes = [(2, 2), (1, 1)]
    value = torch.randn(1, 5, 1, 2, dtype=torch.bfloat16)
    locations = torch.rand(1, 2, 1, 2, 1, 2, dtype=torch.bfloat16)
    weights = torch.ones(1, 2, 1, 2, 1, dtype=torch.bfloat16) / 2
    out = _ms_deform_attn_kernel(value, shapes, locations, weights, ops=_FakeKernelOps())
    assert out.dtype == torch.float32 and out.shape == (1, 2, 2)


def test_im2col_step_divides_the_batch():
    from components.vit.deformable_attention import _im2col_step

    assert [_im2col_step(b) for b in (1, 2, 7, 32, 64, 96, 128)] == [1, 2, 7, 32, 64, 48, 64]


def test_default_is_kernels_and_cpu_raises_instead_of_falling_back():
    assert DetrArchConfig(attention="deformable").deformable_impl == "kernels"
    assert DetrArchConfig(attention="deformable").to_dict()["deformable_impl"] == "kernels"
    assert MSDeformAttn(32, 4, 1, 2).impl == "kernels"
    model = DeTr(3, DetrArchConfig(attention="deformable", deformable_levels=1)).eval()
    assert all(m.impl == "kernels" for m in model.modules() if isinstance(m, MSDeformAttn))
    with pytest.raises(RuntimeError, match="CUDA.*deformable_impl='torch'"):
        model(torch.randn(1, 3, 64, 64))


def test_missing_kernels_package_raises_with_hint(monkeypatch):
    import sys

    from components.vit import deformable_attention as da

    monkeypatch.setattr(da, "_KERNEL_OPS", None)
    monkeypatch.setitem(sys.modules, "kernels", None)  # makes `import kernels` raise ImportError
    with pytest.raises(RuntimeError, match=r"pip install kernels.*--deformable-impl torch"):
        da.get_kernel_ops()


def test_kernel_load_failure_raises_with_hint(monkeypatch):
    import sys
    import types

    from components.vit import deformable_attention as da

    def broken(repo, version=None):
        assert (repo, version) == (da.KERNEL_REPO, da.KERNEL_VERSION)
        raise OSError("no network")

    monkeypatch.setattr(da, "_KERNEL_OPS", None)
    monkeypatch.setitem(sys.modules, "kernels", types.SimpleNamespace(get_kernel=broken))
    with pytest.raises(RuntimeError, match="no network.*deformable_impl='torch'"):
        da.get_kernel_ops()
    assert da._KERNEL_OPS is None  # nothing cached after a failure


def test_explicit_torch_runs_on_cpu_and_unknown_impl_is_rejected():
    model = DeTr(3, DetrArchConfig(attention="deformable", deformable_levels=1, deformable_impl="torch")).eval()
    out, _ = model(torch.randn(1, 3, 64, 64))
    assert out["pred_boxes"].shape[-1] == 4
    with pytest.raises(ValueError, match="deformable_impl"):
        DetrArchConfig(attention="deformable", deformable_impl="auto")
    with pytest.raises(ValueError, match="deformable_impl"):
        ms_deform_attn_core(
            torch.zeros(1, 1, 1, 1), [(1, 1)], torch.zeros(1, 1, 1, 1, 1, 2), torch.ones(1, 1, 1, 1, 1), impl="auto"
        )
