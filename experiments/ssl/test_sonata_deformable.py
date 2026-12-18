from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from components.mmperc.encoder.point_transformer_v3 import DeformablePointAttention, PointTransformerV3Config
from components.utils.onnx_export import export_onnx
from experiments.ssl.sonata import (
    Sonata,
    SonataBackboneExport,
    SonataConfig,
    SonataNet,
    apply_attention_overrides,
)


def _config(**backbone_kwargs) -> SonataConfig:
    return SonataConfig(
        backbone=PointTransformerV3Config(
            in_channels=1,
            order=("z",),
            enc_depths=(1, 1),
            enc_channels=(8, 16),
            enc_num_head=(2, 2),
            enc_patch_size=(8, 8),
            stride=(2,),
            stem_kernel=3,
            serial_depth=6,
            drop_path=0.0,
            **backbone_kwargs,
        ),
        input_grid=None,
        up_cast_level=1,
        num_prototypes=8,
        head_hidden=8,
        head_bottleneck=4,
        mask_ratio=0.5,
        mask_size=1.0,
        match_radius=4.0,
    )


def _view(seed: int, side: int = 6):
    g = torch.Generator().manual_seed(seed)
    grid = torch.cartesian_prod(*(torch.arange(side),) * 3)
    keep = torch.randperm(len(grid), generator=g)[:120]
    grid = grid[keep]
    return dict(
        coord=grid.float(),
        grid_coord=grid,
        origin_coord=grid.float(),
        feat=torch.randn(len(grid), 1, generator=g),
        batch=torch.zeros(len(grid), dtype=torch.long),
    )


def test_overrides_keep_default_and_switch_backbone():
    cfg = _config()
    assert cfg.backbone.attention == "serialized"
    assert apply_attention_overrides(cfg) is cfg
    out = apply_attention_overrides(cfg, "deformable", 2)
    assert (out.backbone.attention, out.backbone.deformable_points) == ("deformable", 2)
    assert cfg.backbone.attention == "serialized"


def test_deformable_backbone_trains_a_sonata_step_with_student_gradients():
    model = Sonata(_config(attention="deformable", deformable_points=2))
    assert any(isinstance(m, DeformablePointAttention) for m in model.student.backbone.modules())
    out = model({"global_views": [_view(0), _view(1)]}, teacher_temp=0.07)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    attn = [p for n, p in model.student.named_parameters() if "attn.sampling_offsets" in n]
    assert attn and all(p.grad is not None and torch.isfinite(p.grad).all() for p in attn)
    assert all(p.grad is None for p in model.teacher.parameters())


def test_deformable_backbone_onnx_export_matches_eager():
    model = SonataBackboneExport(SonataNet(_config(attention="deformable", deformable_points=2)).backbone).eval()
    view = _view(3)
    feat, grid, batch = view["feat"], view["grid_coord"], view["batch"]
    with TemporaryDirectory() as temp_dir:
        path = export_onnx(
            model,
            (feat, grid, batch),
            Path(temp_dir) / "sonata_deformable.onnx",
            input_names=("features", "grid_coord", "batch"),
            output_names=("encoded_features",),
            dynamic_axes={},
        )
        ort = __import__("onnxruntime")
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            eager = model(feat, grid, batch)
        exported = torch.as_tensor(
            session.run(
                ["encoded_features"],
                {"features": feat.numpy(), "grid_coord": grid.numpy(), "batch": batch.numpy()},
            )[0]
        )
    torch.testing.assert_close(eager, exported, rtol=1e-3, atol=1e-4)


def test_serialized_and_deformable_checkpoints_do_not_mix():
    serialized = SonataNet(_config()).state_dict()
    deformable = SonataNet(_config(attention="deformable")).state_dict()
    assert any("sampling_offsets" in k for k in deformable) and not any("sampling_offsets" in k for k in serialized)
    net = SonataNet(replace(_config(), up_cast_level=1))
    try:
        net.load_state_dict(deformable)
    except RuntimeError:
        return
    raise AssertionError("loading a deformable state dict into a serialized net must fail")
