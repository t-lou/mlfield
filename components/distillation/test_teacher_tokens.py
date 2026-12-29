"""``extract_tokens`` of the teachers (CLS + patch map), input normalisation and the DINOv2 ``registers`` switch."""

import types

import pytest
import torch
import torch.nn as nn

from components.distillation import teacher_models
from components.distillation.teacher_models import OfficialDINOTeacher, create_teacher_model
from components.vit.vit_config import ViTConfig, ViTVariant
from components.vit.vit_encoder import VitEncoder

DIM, PATCH, SIZE = 16, 14, 28  # 2x2 patch grid


class _StubDinoV2(nn.Module):
    """The parts of the torch.hub DINOv2 backbone the teacher wrapper touches."""

    embed_dim = DIM

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(3, DIM)
        block = nn.Module()
        block.attn = types.SimpleNamespace(num_heads=2)
        self.blocks = nn.ModuleList([block])
        self.seen = None

    def forward_features(self, x):
        self.seen = x
        tokens = self.lin(x.mean((2, 3)))[:, None, :] + torch.arange(5.0).view(1, 5, 1)
        return {"x_norm_clstoken": tokens[:, 0], "x_norm_patchtokens": tokens[:, 1:]}


class _StubDinoV1(_StubDinoV2):
    def get_intermediate_layers(self, x, n=1):
        self.seen = x
        return [self.lin(x.mean((2, 3)))[:, None, :] + torch.arange(5.0).view(1, 5, 1)]


def _patch_hub(monkeypatch, stub_cls, record):
    def fake_load(repo, name, **kwargs):
        record.update(repo=repo, name=name, **kwargs)
        return stub_cls()

    monkeypatch.setattr(teacher_models.torch.hub, "load", fake_load)


@pytest.mark.parametrize(("name", "stub", "patch"), [("dino-v2", _StubDinoV2, 14), ("dino-v1", _StubDinoV1, 16)])
def test_official_teacher_returns_cls_and_patch_map_and_leaves_normalised_input_alone(monkeypatch, name, stub, patch):
    _patch_hub(monkeypatch, stub, {})
    size = 2 * patch
    teacher = create_teacher_model(name, variant="s", input_size=size, input_norm="none", use_amp=False)
    images = torch.randn(3, 3, size, size)
    cls, fmap = teacher.extract_tokens(images)
    assert cls.shape == (3, DIM) and fmap.shape == (3, DIM, 2, 2)
    torch.testing.assert_close(teacher.encoder.seen, images)  # input_norm="none": exactly what the loader delivered
    # consistent with extract_features (patch part) and the CLS token is the first token
    torch.testing.assert_close(fmap, teacher.extract_features(images)[0])
    torch.testing.assert_close(cls, teacher.encoder.lin(images.mean((2, 3))) + 0.0)

    # the old setting of the experiment: "denormalize" hands the model [0, 1] images instead
    old = create_teacher_model(name, variant="s", input_size=size, input_norm="denormalize", use_amp=False)
    old.extract_tokens(images)
    assert not torch.allclose(old.encoder.seen, images)


def test_registers_switch_selects_the_reg_hub_model(monkeypatch):
    record = {}
    _patch_hub(monkeypatch, _StubDinoV2, record)
    create_teacher_model("dino-v2", variant="l", input_size=SIZE, use_amp=False, registers=True)
    assert record["name"] == "dinov2_vitl14_reg"
    create_teacher_model("dino-v2", variant="l", input_size=SIZE, use_amp=False)
    assert record["name"] == "dinov2_vitl14"
    with pytest.raises(ValueError):
        OfficialDINOTeacher("v1", registers=True)


def test_in_house_teacher_extract_tokens_splits_cls_and_matches_extract_features(tmp_path):
    config = ViTConfig.from_variant(ViTVariant.T, patch_size=8, base_res=16, add_cls_token=True)
    encoder = VitEncoder(config=config).eval()
    path = tmp_path / "checkpoint_1.pth"
    torch.save({"model_state_dict": {f"encoder.{k}": v for k, v in encoder.state_dict().items()}}, path)
    teacher = create_teacher_model("mae", checkpoint_path=str(path), input_norm="none", use_amp=False)
    images = torch.randn(2, 3, 16, 16)
    cls, fmap = teacher.extract_tokens(images)
    with torch.no_grad():
        tokens = encoder.eval().forward_full(images)
    torch.testing.assert_close(cls, tokens[:, 0])
    torch.testing.assert_close(fmap, teacher.extract_features(images)[0])
    assert fmap.shape == (2, config.embed_dim, 2, 2)
