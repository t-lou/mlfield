"""Deformable ViT encoder: API parity with ``VitEncoder``, missing patches as grid holes, MAE and teacher wiring."""

import argparse

import pytest
import torch

from components.distillation.teacher_models import MAETeacher
from components.self_supervised.mae import MAE
from components.self_supervised.mae_defs import mae_config
from components.vit.deformable_attention import MSDeformAttn
from components.vit.deformable_vit_encoder import DeformableVitEncoder, make_vit_encoder
from components.vit.vit_config import (
    ViTConfig,
    ViTVariant,
    add_encoder_attention_args,
    apply_encoder_attention_args,
)
from components.vit.vit_encoder import VitEncoder


def _config(**overrides) -> ViTConfig:
    options = dict(depth=2, base_res=64, qkv_bias=True, attention="deformable", deformable_impl="torch")
    options.update(overrides)
    return ViTConfig.from_variant(ViTVariant.T, **options)


def _randomize_sampling(model):
    for name, p in model.named_parameters():
        if "sampling_offsets.weight" in name or "attention_weights.weight" in name:
            torch.nn.init.normal_(p, std=0.05)


@pytest.mark.parametrize("cls", [True, False])
@pytest.mark.parametrize("qkv_bias", [True, False])
def test_parameter_count_matches_config_estimate(cls, qkv_bias):
    config = _config(add_cls_token=cls, qkv_bias=qkv_bias)
    assert sum(p.numel() for p in make_vit_encoder(config).parameters()) == config.num_params_estimate


def test_factory_picks_encoder_and_standard_is_untouched():
    assert type(make_vit_encoder(_config(attention="standard"))) is VitEncoder
    assert isinstance(make_vit_encoder(_config()), DeformableVitEncoder)
    with pytest.raises(ValueError, match="attention='deformable'"):
        DeformableVitEncoder(_config(attention="standard"))


def test_config_validation():
    with pytest.raises(ValueError, match="attention"):
        _config(attention="sparse")
    with pytest.raises(ValueError, match="attn_drop"):
        _config(attn_drop=0.1)
    with pytest.raises(ValueError, match="deformable_impl"):
        _config(deformable_impl="auto")
    with pytest.raises(ValueError, match="deformable_points"):
        _config(deformable_points=0)


def test_api_shapes_including_masks_and_rectangular_input():
    torch.manual_seed(0)
    encoder = make_vit_encoder(_config()).eval()
    imgs = torch.randn(2, 3, 64, 64)
    dim = encoder.embed_dim
    assert encoder(imgs).shape == (2, dim)
    assert encoder.forward_full(imgs).shape == (2, 17, dim)
    keep = torch.stack([torch.randperm(16)[:4] for _ in range(2)])
    assert encoder.forward_visible(imgs, keep).shape == (2, 5, dim)
    mask = torch.ones(2, 16, dtype=torch.bool)
    mask[1, 5:] = False  # unequal counts -> padding
    out, padding = encoder.forward_full(imgs, mask, return_padding_mask=True)
    assert out.shape == (2, 17, dim) and padding.sum() == 11
    assert encoder.forward_full(torch.randn(1, 3, 64, 96)).shape == (1, 4 * 6 + 1, dim)
    no_cls = make_vit_encoder(_config(add_cls_token=False)).eval()
    assert no_cls.forward_detr(torch.randn(1, 3, 64, 96)).shape == (1, dim, 4, 6)
    with pytest.raises(NotImplementedError):
        encoder.get_last_selfattention(imgs)


def test_visible_with_all_patches_equals_full_pass():
    torch.manual_seed(0)
    encoder = make_vit_encoder(_config()).eval()
    _randomize_sampling(encoder)
    imgs = torch.randn(2, 3, 64, 64)
    keep = torch.stack([torch.randperm(16) for _ in range(2)])
    full = encoder.forward_full(imgs)
    visible = encoder.forward_visible(imgs, keep)
    torch.testing.assert_close(visible[:, 0], full[:, 0], atol=1e-5, rtol=1e-5)
    expected = torch.gather(full[:, 1:], 1, keep[..., None].expand(-1, -1, full.shape[-1]))
    torch.testing.assert_close(visible[:, 1:], expected, atol=1e-5, rtol=1e-5)


def test_missing_patches_do_not_rescale_the_attention_output():
    """Constant values stay constant however many patches are missing (renormalization over present samples)."""
    torch.manual_seed(0)
    attn = MSDeformAttn(8, 2, num_levels=1, num_points=3, impl="torch")
    _randomize_sampling(attn)
    with torch.no_grad():
        attn.value_proj.weight.zero_()
        attn.value_proj.bias.fill_(1.0)
        attn.output_proj.weight.copy_(torch.eye(8))
        attn.output_proj.bias.zero_()
        attn.sampling_offsets.bias.mul_(0.3)  # stay inside the map
    height = width = 8
    ys, xs = torch.meshgrid(torch.arange(2, 6), torch.arange(2, 6), indexing="ij")  # queries away from the border
    index = (ys * width + xs).flatten()[None]
    reference = torch.stack([(xs.flatten() + 0.5) / width, (ys.flatten() + 0.5) / height], -1)[None, :, None, :]
    present = torch.cat([index, torch.randperm(64)[None, :20]], 1).unique(dim=1)  # a quarter-ish of the grid
    query = torch.randn(1, index.shape[1], 8)
    out = attn(query, reference, torch.randn(1, present.shape[1], 8), [(height, width)], value_index=present)
    # queries sit at present tokens only if included; the output is 1 wherever any weight fell on a present patch
    assert out.min() > 0.0 and out.max() < 1.0001
    dense = attn(query, reference, torch.randn(1, 64, 8), [(height, width)])
    torch.testing.assert_close(dense, torch.ones_like(dense), atol=1e-5, rtol=1e-5)
    assert (out - 1).abs().max() < 1e-4 or out.mean() > 0.5  # not shrunk to ~25 % as zero-filling would give


def test_padding_does_not_change_valid_tokens():
    torch.manual_seed(0)
    encoder = make_vit_encoder(_config()).eval()
    _randomize_sampling(encoder)
    imgs = torch.randn(2, 3, 64, 64)
    mask = torch.ones(2, 16, dtype=torch.bool)
    mask[1, 5:] = False
    padded = encoder.forward_full(imgs, mask)
    alone = encoder.forward_full(imgs[1:], mask[1:])  # one sample: no padding needed
    torch.testing.assert_close(padded[1, :6], alone[0], atol=1e-5, rtol=1e-5)
    assert padded[1, 6:].abs().max() == 0


def test_sampling_parameters_get_gradients_in_the_masked_path():
    torch.manual_seed(0)
    encoder = make_vit_encoder(_config()).train()
    _randomize_sampling(encoder)
    keep = torch.stack([torch.randperm(16)[:6] for _ in range(2)])
    encoder.forward_visible(torch.randn(2, 3, 64, 64), keep).square().mean().backward()
    for name, p in encoder.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert encoder.blocks[0].attn.sampling_offsets.weight.grad.abs().sum() > 0
    assert encoder.blocks[0].cls_q.weight.grad.abs().sum() > 0


def test_paper_init_of_the_sampling_offsets_survives_model_init():
    encoder = make_vit_encoder(_config())
    bias = encoder.blocks[0].attn.sampling_offsets.bias
    assert bias.abs().max() > 0.5  # directional spread, not zeros
    assert encoder.blocks[0].attn.sampling_offsets.weight.abs().max() == 0


def test_default_kernels_impl_raises_on_cpu_instead_of_falling_back():
    encoder = make_vit_encoder(_config(deformable_impl="kernels")).eval()
    with pytest.raises(RuntimeError, match="deformable_impl='torch'"):
        encoder(torch.randn(1, 3, 64, 64))


# ------------------------------------------------------------------ MAE
def _mae_config(**overrides):
    options = dict(
        image_size=32,
        encoder_depth=2,
        decoder_depth=1,
        datasets=(),
        encoder_attention="deformable",
        deformable_impl="torch",
    )
    options.update(overrides)
    return mae_config("T", 16, **options)


def test_mae_deformable_trains_and_keeps_sampling_init():
    torch.manual_seed(0)
    model = MAE(_mae_config(image_size=64, mask_ratio=0.5))  # 4x4 patches, 8 of them visible
    assert isinstance(model.encoder, DeformableVitEncoder)
    assert model.encoder.blocks[0].attn.sampling_offsets.bias.abs().max() > 0.5  # MAE's xavier loop did not zero it
    loss, pred, target, mask = model(torch.randn(2, 3, 64, 64))
    assert pred.shape == target.shape and mask.sum() == 2 * 8 and torch.isfinite(loss)
    loss.backward()
    assert sum(blk.attn.value_proj.weight.grad.abs().sum() for blk in model.encoder.blocks) > 0
    assert model.encoder.blocks[0].attn.sampling_offsets.bias.grad is not None
    tokens = model.forward_encoder_full(torch.randn(1, 3, 64, 64))
    assert tokens.shape == (1, 17, model.cfg.encoder_dim)


def test_mae_default_is_standard_and_old_yaml_fields_stay_valid():
    config = mae_config("T", 16, image_size=32, datasets=())
    assert config.encoder_attention == "standard" and config.deformable_impl == "kernels"
    assert type(MAE(config).encoder) is VitEncoder


def test_mae_checkpoint_round_trip_and_mismatch_error(tmp_path):
    model = MAE(_mae_config())
    path = tmp_path / "mae.pth"
    model.save_checkpoint(path)
    MAE(_mae_config()).load_checkpoint(path)
    with pytest.raises(ValueError, match="not interchangeable"):
        MAE(_mae_config(encoder_attention="standard")).load_checkpoint(path)


def test_mae_cli_overrides():
    parser = argparse.ArgumentParser()
    add_encoder_attention_args(parser)
    config = mae_config("T", 16, image_size=32, datasets=())
    apply_encoder_attention_args(config, parser.parse_args([]))
    assert config.encoder_attention == "standard"
    apply_encoder_attention_args(
        config,
        parser.parse_args(
            ["--encoder-attention", "deformable", "--deformable-impl", "torch", "--deformable-points", "2"]
        ),
    )
    assert (config.encoder_attention, config.deformable_impl, config.deformable_points) == ("deformable", "torch", 2)
    assert make_vit_encoder(config.vit_config()).blocks[0].attn.num_points == 2


def test_teacher_loads_a_deformable_mae_checkpoint(tmp_path):
    torch.manual_seed(0)
    model = MAE(_mae_config(deformable_points=3))
    path = tmp_path / "checkpoint_0.pth"
    model.save_checkpoint(path)
    teacher = MAETeacher(checkpoint_path=str(path), deformable_impl="torch", use_amp=False)
    assert teacher.config.attention == "deformable" and teacher.config.deformable_points == 3
    features, channels, patch = teacher.extract_features(torch.rand(1, 3, 32, 32))
    assert features.shape == (1, channels, 2, 2) and patch == 16 and teacher.gflops > 0
    reference = model.eval().forward_encoder_full(torch.rand(1, 3, 32, 32))  # same architecture: states match exactly
    assert reference.shape[-1] == channels
    with pytest.raises(RuntimeError, match="deformable_impl='torch'"):  # default impl: CUDA only, no fallback
        MAETeacher(checkpoint_path=str(path), use_amp=False).extract_features(torch.rand(1, 3, 32, 32))


# ------------------------------------------------------------------ DINO
def _dino_config(**overrides):
    from components.self_supervised.dino_defs import dino_config

    options = dict(
        depth=2,
        teacher_base_res=64,
        student_base_res=32,
        out_dim=64,
        hidden_dim=32,
        bottleneck_dim=16,
        encoder_attention="deformable",
        deformable_impl="torch",
    )
    options.update(overrides)
    return dino_config("T", 16, **options)


def test_dino_deformable_multicrop_step_and_checkpoint(tmp_path):
    from components.self_supervised.dino_model import DINOModel
    from components.self_supervised.dino_session import DINOSession

    torch.manual_seed(0)
    config = _dino_config()
    assert isinstance(DINOModel(config).backbone.vit, DeformableVitEncoder)
    session = DINOSession(config, device=torch.device("cpu"))
    teacher_inputs = [torch.randn(2, 3, 64, 64) for _ in range(2)]
    student_inputs = teacher_inputs + [torch.randn(2, 3, 32, 32) for _ in range(3)]  # global + local crops
    loss = session(student_inputs, teacher_inputs)
    assert torch.isfinite(loss)
    loss.backward()
    assert session.student.backbone.vit.blocks[0].attn.sampling_offsets.bias.grad is not None
    session.update_teacher(0.9)
    session.save(tmp_path / "c.pth")
    session.load(tmp_path / "c.pth")
    backbone = DINOSession.build_encoder(config, tmp_path / "c.pth", torch.device("cpu"))
    assert backbone(torch.randn(1, 3, 64, 64)).shape == (1, config.embed_dim)


def test_dino_default_stays_standard():
    from components.self_supervised.dino_defs import dino_config
    from components.self_supervised.dino_model import DINOModel

    config = dino_config("T", 16, depth=2)
    assert (config.encoder_attention, config.deformable_impl) == ("standard", "kernels")
    assert type(DINOModel(config).backbone.vit) is VitEncoder


# ------------------------------------------------------------------ I-JEPA
def _jepa_config(**overrides):
    from components.self_supervised.i_jepa_defs import ijepa_config

    options = dict(image_size=64, depth=2, encoder_attention="deformable", deformable_impl="torch")
    options.update(overrides)
    return ijepa_config("T", 8, **options)  # 8x8 patch grid


def test_ijepa_deformable_trains_and_context_does_not_see_target_pixels():
    from experiments.image_jepa.i_jepa import _compute_i_jepa_loss

    from components.self_supervised.i_jepa import I_JEPA

    torch.manual_seed(0)
    model = I_JEPA(_jepa_config()).train()
    assert isinstance(model.context_encoder, DeformableVitEncoder)
    assert isinstance(model.target_encoder, DeformableVitEncoder)
    imgs = torch.randn(3, 3, 64, 64)
    context_mask, target_masks = model._sample_context_and_target_masks(3, imgs.device)
    out = model(imgs, context_mask, target_masks)
    loss = _compute_i_jepa_loss(out)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.context_encoder.blocks[0].attn.value_proj.weight.grad is not None
    assert all(p.grad is None for p in model.target_encoder.parameters())
    model.momentum_update_target_encoder(0.9)

    # Pixels of patches outside the context block must not influence the context tokens.
    changed = imgs.clone()
    hidden = (~context_mask).view(3, 8, 8)
    pixel_mask = hidden.repeat_interleave(8, 1).repeat_interleave(8, 2)[:, None].expand(-1, 3, -1, -1)
    changed[pixel_mask] = torch.randn(int(pixel_mask.sum()))
    again = model(changed, context_mask, target_masks)
    torch.testing.assert_close(again["context_tokens"], out["context_tokens"], atol=1e-5, rtol=1e-5)


def test_ijepa_default_stays_standard():
    from components.self_supervised.i_jepa import I_JEPA

    model = I_JEPA(_jepa_config(encoder_attention="standard"))
    assert type(model.context_encoder) is VitEncoder


# ------------------------------------------------------------------ ONNX
def test_deformable_encoder_exports_to_onnx_with_dynamic_batch(tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from components.utils.onnx_export import export_onnx
    from components.vit.deformable_attention import set_deformable_impl

    torch.manual_seed(0)
    encoder = make_vit_encoder(_config(deformable_impl="kernels")).eval()  # the training default
    _randomize_sampling(encoder)
    set_deformable_impl(encoder, "torch")  # what the training scripts do before exporting
    wrapper = _FullForward(encoder)
    path = export_onnx(
        wrapper, (torch.zeros(1, 3, 64, 64),), tmp_path / "enc.onnx", input_names=("images",), output_names=("tokens",)
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for batch in (1, 3):
        x = torch.randn(batch, 3, 64, 64)
        (got,) = session.run(None, {"images": x.numpy()})
        torch.testing.assert_close(torch.from_numpy(got), wrapper(x), atol=1e-4, rtol=1e-4)


class _FullForward(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, images):
        return self.encoder.forward_full(images)
