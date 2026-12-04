import math
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from components.vit.dino_defs import DINOConfig
from components.vit.dino_model import DINOModel
from components.vit.teacher_models import IMAGENET_MEAN, IMAGENET_STD, create_teacher_model
from experiments.image_mae.yolo import YOLOArchConfig, YOLOv8, YOLOVariant, _load_teacher_model, decode_predictions
from experiments.image_mae.yolo_inference import YOLOInference, inference_and_draw
from PIL import Image


class _OfficialBackbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_dim = 16
        self.blocks = torch.nn.ModuleList([torch.nn.Identity()])
        self.blocks[0].attn = SimpleNamespace(num_heads=2)
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.last_input = None

    def get_intermediate_layers(self, x, n):
        self.last_input = x.detach()
        return [torch.cat((torch.full((len(x), 1, 16), -100.0), torch.ones(len(x), 4, 16)), dim=1)]

    def forward_features(self, x):
        self.last_input = x.detach()
        return {"x_norm_patchtokens": torch.full((len(x), 4, 16), 2.0)}


@pytest.mark.parametrize(("name", "patch", "expected"), [("dino-v1", 16, 1.0), ("dino-v2", 14, 2.0)])
def test_official_teacher_features_are_frozen_spatial_tokens(name, patch, expected):
    backbone = _OfficialBackbone()
    with patch_hub(backbone) as hub:
        teacher = create_teacher_model(name, input_size=patch * 2)
    assert hub.call_args.kwargs["pretrained"] is True
    assert hub.call_args.args[1] == ("dino_vits16" if patch == 16 else "dinov2_vits14")
    assert teacher.feature_dim == 16
    assert teacher.gflops > 0
    assert not backbone.training and not backbone.weight.requires_grad
    image = torch.randn(2, 3, patch * 2, patch * 2)
    features, dim, stride = teacher.extract_features(image)
    assert features.shape == (2, 16, 2, 2)
    assert (dim, stride) == (16, patch)
    torch.testing.assert_close(features, torch.full_like(features, expected))
    torch.testing.assert_close(backbone.last_input, image)


def patch_hub(backbone):
    return patch("torch.hub.load", return_value=backbone)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_decode_predictions_cpu_nms_for_cuda_predictions():
    prediction = torch.full((2, 8, 2, 2), -30.0)
    prediction[0, :4, 0, 1] = torch.tensor([0, 0, -math.log(4), -math.log(4)])
    prediction[0, 4, 0, 1] = 10
    prediction[0, 7, 0, 1] = 10
    expected = decode_predictions([prediction], num_classes=3, conf_threshold=0.5)
    actual = decode_predictions([prediction.cuda()], num_classes=3, conf_threshold=0.5, nms_on_cpu=True)
    for actual_image, expected_image in zip(actual, expected):
        for actual_tensor, expected_tensor in zip(actual_image, expected_image):
            assert actual_tensor.device.type == "cpu"
            torch.testing.assert_close(actual_tensor, expected_tensor)


def test_official_local_weights_and_random_control(tmp_path):
    path = tmp_path / "weights.pth"
    torch.save({"weight": torch.tensor(7.0)}, path)
    with patch_hub(_OfficialBackbone()) as hub:
        teacher = create_teacher_model("dino-v2", checkpoint_path=str(path), input_size=28)
    assert hub.call_args.kwargs["pretrained"] is False
    assert teacher.encoder.weight.item() == 7
    with patch_hub(_OfficialBackbone()) as hub:
        teacher = create_teacher_model("dino-v1", random_init=True, input_size=32)
    assert hub.call_args.kwargs["pretrained"] is False
    assert teacher.random_init
    with pytest.raises(ValueError, match="multiple of 14"):
        create_teacher_model("dino-v2", input_size=640)
    with pytest.raises(ValueError, match="Unsupported"):
        create_teacher_model("dino-v1", variant="large")


@pytest.mark.parametrize(("name", "expected"), [("dino", "denormalize"), ("dino-v1", "none"), ("dino-v2", "none")])
def test_yolo_selects_dino_training_normalization(name, expected):
    fake = SimpleNamespace(
        to=lambda device: SimpleNamespace(model_name=name, feature_dim=16),
    )
    with patch("experiments.image_mae.yolo.create_teacher_model", return_value=fake) as factory:
        _load_teacher_model(name, None, "auto", "cpu", input_norm=None)
    assert factory.call_args.kwargs["input_norm"] == expected


def test_teacher_can_undo_detection_dataset_normalization():
    backbone = _OfficialBackbone()
    with patch_hub(backbone):
        teacher = create_teacher_model("dino-v1", input_size=32, input_norm="denormalize")
    image = torch.rand(1, 3, 32, 32)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    teacher.extract_features((image - mean) / std)
    torch.testing.assert_close(backbone.last_input, image)


def test_inhouse_dino_checkpoint_features_match_original_encoder(tmp_path):
    config = DINOConfig(
        embed_dim=192,
        depth=1,
        num_heads=3,
        teacher_base_res=32,
        out_dim=4,
        hidden_dim=8,
        bottleneck_dim=4,
    )
    model = DINOModel(config).eval()
    path = tmp_path / "dino.pth"
    torch.save({"teacher": model.state_dict()}, path)
    teacher = _load_teacher_model("dino", str(path), "auto", "cpu")
    image = torch.rand(1, 3, 32, 32)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    features, _, _ = teacher.extract_features((image - mean) / std)
    with torch.no_grad():
        expected = model.backbone.forward_full(image)[:, 1:].transpose(1, 2).reshape(1, 192, 2, 2)
    torch.testing.assert_close(features, expected)


def _checkpoint(tmp_path, loss_type="v2", variant=YOLOVariant.S, old_head=False):
    model = YOLOv8(num_classes=3, arch=YOLOArchConfig(variant=variant))
    if old_head:
        for head in (model.head.head3, model.head.head4, model.head.head5):
            head[1] = torch.nn.Conv2d(head[1].in_channels, 24, 1)
    state = model.state_dict()
    state["backbone.teacher_adapter.0.weight"] = torch.zeros(1)
    path = tmp_path / "checkpoint.pth"
    torch.save({"model_state_dict": state, "loss_type": loss_type, "num_classes": 3}, path)
    return path, state


def test_inference_loads_current_checkpoint_ema_and_variant(tmp_path):
    path, state = _checkpoint(tmp_path, variant=YOLOVariant.M)
    ema = {key: value.clone() for key, value in state.items()}
    ema["backbone.stem.conv.weight"].fill_(0.123)
    torch.save({"model_state_dict": state, "ema_state_dict": ema, "loss_type": "v2", "num_classes": 3}, path)
    engine = YOLOInference(str(path), device="cpu")
    assert engine.model.arch.variant == YOLOVariant.M
    assert engine.num_classes == 3 and engine.loss_type == "v2"
    torch.testing.assert_close(engine.model.backbone.stem.conv.weight, ema["backbone.stem.conv.weight"])
    image = tmp_path / "image.png"
    Image.fromarray(np.full((40, 80, 3), 128, dtype=np.uint8)).save(image)
    tensor, size = engine.preprocess(str(image), 64)
    assert tensor.shape == (1, 3, 64, 64) and size == (80, 40)
    assert engine.infer(str(image), image_size=64) == []
    del state["backbone.stem.bn.running_mean"]
    torch.save({"model_state_dict": state, "loss_type": "v2", "num_classes": 3}, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        YOLOInference(str(path), device="cpu")


def test_v2_inference_uses_training_decoder_and_original_image_scale(tmp_path):
    path, _ = _checkpoint(tmp_path)
    engine = YOLOInference(str(path), device="cpu", conf_threshold=0.5)
    prediction = torch.full((1, 8, 2, 2), -30.0)
    prediction[0, :4, 0, 1] = torch.tensor([0, 0, -math.log(4), -math.log(4)])
    prediction[0, 4, 0, 1] = 10
    prediction[0, 7, 0, 1] = 10
    empty = torch.full((1, 8, 1, 1), -30.0)
    detections = engine.postprocess((prediction, empty, empty), (200, 100))
    assert len(detections) == 1
    assert detections[0]["bbox"] == (100, 0, 200, 50)
    assert detections[0]["class_id"] == 2
    assert detections[0]["confidence"] > 0.99


def test_raw_checkpoint_decoder_can_be_selected_explicitly(tmp_path):
    path, state = _checkpoint(tmp_path)
    torch.save(state, path)
    engine = YOLOInference(str(path), device="cpu")
    assert engine.loss_type == "legacy"
    engine = YOLOInference(str(path), device="cpu", loss_type="v2")
    assert engine.loss_type == "v2" and engine.num_classes == 3


@pytest.mark.parametrize("old_head", [False, True])
def test_legacy_decoder_supports_both_head_sizes_and_ignores_untrained_anchors(tmp_path, old_head):
    path, _ = _checkpoint(tmp_path, loss_type="legacy", old_head=old_head)
    engine = YOLOInference(str(path), device="cpu", conf_threshold=0.5)
    channels = 24 if old_head else 8
    prediction = torch.full((1, channels, 1, 1), -30.0)
    prediction[0, :4, 0, 0] = 0
    prediction[0, 4, 0, 0] = 10
    prediction[0, 6, 0, 0] = 10
    if old_head:
        prediction[0, 8:, 0, 0] = 10
    empty = torch.full_like(prediction, -30.0)
    detections = engine.postprocess((prediction, empty, empty), (200, 100))
    assert len(detections) == 1
    assert detections[0]["bbox"] == (50, 25, 150, 75)
    assert detections[0]["class_id"] == 1


def test_inference_and_draw_forwards_requested_resolution():
    with patch("experiments.image_mae.yolo_inference.YOLOInference") as inference:
        inference_and_draw("checkpoint.pth", "input.png", "out.png", image_size=320)
    inference.return_value.infer.assert_called_once_with("input.png", image_size=320)
