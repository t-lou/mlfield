import pytest
import torch

import components.mmperc.encoder.point_transformer_v3 as ptv3
from components.mmperc.encoder.point_transformer_v3 import (
    DeformablePointAttention,
    Point,
    PointTransformerV3Config,
    PointTransformerV3Encoder,
    SerializedAttention,
    deform_gather,
)


def _cloud(n=200, side=8, clouds=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    gc = torch.randint(0, side, (n, 3), generator=g)
    batch = torch.randint(0, clouds, (n,), generator=g)
    key = ((batch * 64 + gc[:, 0]) * 64 + gc[:, 1]) * 64 + gc[:, 2]
    keep, seen = [], set()
    for i, k in enumerate(key.tolist()):
        if k not in seen:
            seen.add(k)
            keep.append(i)
    keep = torch.tensor(keep)
    gc, batch = gc[keep], batch[keep]
    order = batch.sort(stable=True).indices
    gc, batch = gc[order], batch[order]
    return gc, batch


def _attn(dim=16, heads=2, points=3, scale=0.3, seed=0):
    torch.manual_seed(seed)
    a = DeformablePointAttention(dim, heads, num_points=points)
    with torch.no_grad():
        a.sampling_offsets.weight.normal_(0, scale)
        a.attention_weights.weight.normal_(0, scale)
    return a


def _naive(a, x, gc, batch):
    N, C = x.shape
    H, K, d = a.heads, a.num_points, C // a.heads
    v = a.value_proj(x).reshape(N, H, d)
    off = a.sampling_offsets(x).reshape(N, H, K, 3)
    w = a.attention_weights(x).reshape(N, H, K).softmax(-1)
    table = {(int(batch[i]), *map(int, gc[i])): i for i in range(N)}
    out = torch.zeros(N, H, d)
    for n in range(N):
        for h in range(H):
            num, mass = torch.zeros(d), 0.0
            for k in range(K):
                p = gc[n].float() + off[n, h, k]
                f = p.floor()
                fr = p - f
                for c in range(8):
                    bits = [(c >> 2) & 1, (c >> 1) & 1, c & 1]
                    wt = 1.0
                    for j in range(3):
                        wt = wt * (fr[j] if bits[j] else 1 - fr[j])
                    key = (int(batch[n]), *[int(f[j]) + bits[j] for j in range(3)])
                    if key in table:
                        cf = w[n, h, k] * wt
                        num = num + cf * v[table[key], h]
                        mass = mass + cf
            out[n, h] = num / max(float(mass), ptv3.MIN_VALID_MASS)
    return a.output_proj(out.reshape(N, C))


def test_matches_naive_reference_with_holes_and_two_clouds():
    gc, batch = _cloud()
    a = _attn()
    x = torch.randn(len(gc), 16)
    with torch.no_grad():
        out = a(x, Point(grid_coord=gc, batch=batch, grid_bound=64))
        ref = _naive(a, x, gc, batch)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)


def test_chunked_gather_matches_plain_values_and_gradients(monkeypatch):
    monkeypatch.setattr(ptv3, "_DEFORM_ELEMS", 3 * 2 * 6 * 8)  # three rows per chunk
    torch.manual_seed(1)
    N, H, M, d = 17, 2, 6, 8
    idx = torch.randint(0, N + 1, (N, H, M))
    value = torch.randn(N, H, d, requires_grad=True)
    coef = torch.rand(N, H, M, requires_grad=True)
    out = deform_gather(value, idx, coef)
    ref = ptv3._weighted_gather_plain(value, idx, coef)
    torch.testing.assert_close(out, ref)
    go = torch.randn_like(out)
    g1 = torch.autograd.grad(out, (value, coef), go)
    g2 = torch.autograd.grad(ref, (value, coef), go)
    for a, b in zip(g1, g2, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


def test_holes_are_renormalised_and_isolated_voxels_stay_finite():
    side = 5
    gc = torch.cartesian_prod(*(torch.arange(side),) * 3)
    batch = torch.zeros(len(gc), dtype=torch.long)
    a = _attn(scale=0.0)
    with torch.no_grad():
        a.sampling_offsets.bias.uniform_(-0.4, 0.4)  # the own voxel always carries >= 0.2 of the weight
        a.value_proj.weight.zero_()
        a.value_proj.bias.fill_(0.7)  # constant values
    out = a(torch.randn(len(gc), 16), Point(grid_coord=gc, batch=batch, grid_bound=64))
    expected = a.output_proj(torch.full((1, 16), 0.7))
    torch.testing.assert_close(out, expected.expand_as(out), rtol=1e-5, atol=1e-5)
    # a single voxel whose samples all miss: no NaNs, output is the projection of zero
    lone = _attn()
    out = lone(
        torch.randn(1, 16),
        Point(grid_coord=torch.zeros(1, 3, dtype=torch.long), batch=torch.zeros(1, dtype=torch.long), grid_bound=64),
    )
    assert torch.isfinite(out).all()


def test_clouds_do_not_see_each_other():
    gc, batch = _cloud()
    a = _attn()
    x = torch.randn(len(gc), 16)
    point = Point(grid_coord=gc, batch=batch, grid_bound=64)
    base = a(x, point)
    x2 = x.clone()
    x2[batch == 1] = torch.randn(int((batch == 1).sum()), 16)
    other = a(x2, point)
    torch.testing.assert_close(base[batch == 0], other[batch == 0])
    assert not torch.allclose(base[batch == 1], other[batch == 1])


def test_all_parameters_receive_gradients():
    gc, batch = _cloud()
    a = _attn()
    x = torch.randn(len(gc), 16, requires_grad=True)
    a(x, Point(grid_coord=gc, batch=batch, grid_bound=64)).square().sum().backward()
    for name, p in a.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_offsets_gradient_matches_finite_difference():
    gc, batch = _cloud(n=60)
    a = _attn(dim=8, heads=2, points=2).double()
    x = torch.randn(len(gc), 8, dtype=torch.double)
    point = Point(grid_coord=gc, batch=batch, grid_bound=64)
    # the module casts offsets to fp32, so compare against a fp32 central difference with a loose bound
    a.float()
    x = x.float()
    loss = lambda: a(x, point).square().sum()  # noqa: E731
    loss().backward()
    bias = a.sampling_offsets.bias
    analytic = bias.grad.clone()
    j = int(analytic.abs().argmax())
    eps = 1e-3
    with torch.no_grad():
        bias[j] += eps
        up = loss()
        bias[j] -= 2 * eps
        down = loss()
        bias[j] += eps
    numeric = (up - down) / (2 * eps)
    assert abs(float(numeric) - float(analytic[j])) <= 0.05 * abs(float(numeric)) + 1e-3


def test_default_encoder_is_serialized_and_deformable_option_swaps_attention():
    base = PointTransformerV3Config(
        enc_depths=(1, 1), enc_channels=(8, 16), enc_num_head=(2, 2), enc_patch_size=(8, 8), enc_mode=True
    )
    assert base.attention == "serialized"
    enc = PointTransformerV3Encoder(base)
    assert all(isinstance(b.attn, SerializedAttention) for st in enc.enc for b in st)
    from dataclasses import replace

    deform = PointTransformerV3Encoder(replace(base, attention="deformable", deformable_points=2))
    assert all(isinstance(b.attn, DeformablePointAttention) for st in deform.enc for b in st)
    # the generic Linear init must not destroy the offset init
    for st in deform.enc:
        for b in st:
            assert b.attn.sampling_offsets.weight.abs().sum() == 0
            assert b.attn.sampling_offsets.bias.abs().sum() > 0


def test_config_validation():
    with pytest.raises(ValueError):
        PointTransformerV3Config(attention="nope")
    with pytest.raises(ValueError):
        PointTransformerV3Config(attention="deformable", qk_norm=True)
    with pytest.raises(ValueError):
        PointTransformerV3Config(attention="deformable", attn_drop=0.1)
    with pytest.raises(ValueError):
        PointTransformerV3Config(deformable_points=0)


def test_full_encoder_with_decoder_runs_and_backpropagates():
    cfg = PointTransformerV3Config(
        in_channels=3,
        enc_depths=(1, 1),
        enc_channels=(8, 16),
        enc_num_head=(2, 2),
        enc_patch_size=(8, 8),
        dec_depths=(1,),
        dec_channels=(8,),
        dec_num_head=(2,),
        dec_patch_size=(8,),
        stride=(2,),
        stem_kernel=3,
        serial_depth=6,
        drop_path=0.0,
        attention="deformable",
        deformable_points=2,
    )
    enc = PointTransformerV3Encoder(cfg)
    gc, batch = _cloud(n=150, side=16)
    data = dict(coord=gc.float(), feat=torch.randn(len(gc), 3), grid_coord=gc, batch=batch)
    out = enc(data)
    assert out.feat.shape == (len(gc), 8)
    out.feat.square().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in enc.parameters())


def test_bf16_autocast_forward_is_finite():
    gc, batch = _cloud()
    a = _attn()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = a(torch.randn(len(gc), 16), Point(grid_coord=gc, batch=batch, grid_bound=64))
    assert torch.isfinite(out.float()).all()
