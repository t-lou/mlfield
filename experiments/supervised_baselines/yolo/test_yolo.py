import json
import math
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from components.detection.yolo import YOLOv8 as SharedYOLOv8
from components.detection.yolo_training import YOLOConfig, write_training_report
from components.distillation.teacher_models import IMAGENET_MEAN, IMAGENET_STD, create_teacher_model
from components.self_supervised.dino_defs import DINOConfig
from components.self_supervised.dino_model import DINOModel
from experiments.supervised_baselines.yolo.yolo import (
    YOLOArchConfig,
    YOLOTrainingAugmentation,
    YOLOv8,
    YOLOVariant,
    _create_detection_loaders,
    _evaluate,
    _foreground_mask,
    _load_teacher_model,
    _should_save_checkpoint,
    _teacher_report_metadata,
    decode_predictions,
)
from experiments.supervised_baselines.yolo.yolo_inference import YOLOInference, inference_and_draw
from PIL import Image
from torchvision.transforms import v2


def test_training_and_inference_use_shared_cnn_detector():
    assert YOLOv8 is SharedYOLOv8
    inference = YOLOInference(device="cpu", num_classes=3)
    assert type(inference.model) is SharedYOLOv8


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


@pytest.mark.parametrize("loss_type", ["mse", "cosine", "cosine_mse"])
def test_yolo_distillation_loss_modes_return_finite_losses(loss_type):
    with patch_hub(_OfficialBackbone()):
        teacher = create_teacher_model("dino-v1", input_size=32)
    model = YOLOv8(num_classes=1, teacher_model=teacher)
    model.distill_loss_type = loss_type

    _, distill_loss = model(torch.randn(2, 3, 32, 32))

    assert torch.isfinite(distill_loss)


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


def test_augmentation_transforms_and_sanitizes_boxes():
    augmentation = YOLOTrainingAugmentation(8)
    augmentation.transform = v2.Compose(
        [
            v2.CenterCrop(8),
            v2.RandomAffine(degrees=0),
            v2.RandomHorizontalFlip(p=1),
            v2.SanitizeBoundingBoxes(),
        ]
    )
    image = torch.zeros(3, 10, 10)
    image[:, 2:6, 2:6] = 1
    targets = torch.tensor([[0.4, 0.4, 0.4, 0.4, 2], [0.05, 0.05, 0.1, 0.1, 7], [0.15, 0.5, 0.3, 0.4, 4]])
    params = {"angle": 0.0, "translate": (2, 0), "scale": 1.0, "shear": (0.0, 0.0)}
    with (
        patch.object(v2.RandomAffine, "make_params", return_value=params),
        patch("torch.rand", return_value=torch.tensor(0.5)),
    ):
        transformed, result = augmentation(image, targets)
    torch.testing.assert_close(result, torch.tensor([[0.375, 0.375, 0.5, 0.5, 2.0], [0.625, 0.5, 0.25, 0.5, 4.0]]))
    expected = torch.zeros(3, 8, 8)
    expected[:, 1:5, 1:5] = 1
    torch.testing.assert_close(transformed, expected, atol=0.08, rtol=0)


def test_augmentation_noise_and_empty_targets():
    augmentation = YOLOTrainingAugmentation(8)
    augmentation.transform = v2.Compose([v2.SanitizeBoundingBoxes()])
    image = torch.full((3, 8, 8), 0.99)
    with (
        patch("torch.rand", return_value=torch.tensor(0.0)),
        patch("torch.randn_like", return_value=torch.ones_like(image)),
    ):
        transformed, targets = augmentation(image, torch.empty(0, 5))
    torch.testing.assert_close(transformed, torch.ones_like(image))
    assert targets.shape == (0, 5)


def test_augmentation_rotated_box_matches_image():
    augmentation = YOLOTrainingAugmentation(64)
    image = torch.zeros(3, 64, 64)
    image[:, 18:42, 16:32] = 1
    targets = torch.tensor([[24 / 64, 30 / 64, 16 / 64, 24 / 64, 2]])
    affine = {"angle": 20.0, "translate": (3, -2), "scale": 1.05, "shear": (0.0, 0.0)}
    draws = [torch.tensor(value) for value in (1.0, 0.0, 1.0, 1.0, 1.0)]
    with patch.object(v2.RandomAffine, "make_params", return_value=affine), patch("torch.rand", side_effect=draws):
        transformed, result = augmentation(image, targets)
    positions = torch.nonzero(transformed[0] > 0.5)
    pixel_bounds = torch.tensor(
        [positions[:, 1].min(), positions[:, 0].min(), positions[:, 1].max() + 1, positions[:, 0].max() + 1]
    ).float()
    center, size = result[0, :2] * 64, result[0, 2:4] * 64
    box_bounds = torch.cat((center - size / 2, center + size / 2))
    torch.testing.assert_close(box_bounds, pixel_bounds, atol=1.5, rtol=0)
    assert result[0, 4] == 2


def test_augmentation_is_opt_in_and_only_used_for_training(tmp_path):
    (tmp_path / "annotations").mkdir()
    for split in ("train", "val"):
        (tmp_path / f"{split}2017").mkdir()
        pixels = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
        Image.fromarray(pixels).save(tmp_path / f"{split}2017" / "image.png")
        annotations = {
            "images": [{"id": 1, "file_name": "image.png", "width": 32, "height": 32}],
            "categories": [{"id": 3, "name": "object"}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 3, "bbox": [8, 8, 16, 16], "area": 256}],
        }
        (tmp_path / "annotations" / f"instances_{split}2017.json").write_text(json.dumps(annotations))
    config = YOLOConfig(image_size=32, batch_size=1)
    baseline, _ = _create_detection_loaders(str(tmp_path), config, 0, 42)
    augmented, validation = _create_detection_loaders(str(tmp_path), config, 0, 42, augment=True)
    baseline_image, baseline_targets, _ = next(iter(baseline))
    val_image, val_targets, _ = next(iter(validation))
    torch.testing.assert_close(baseline_image, val_image)
    torch.testing.assert_close(baseline_targets[0], val_targets[0])
    assert baseline.dataset.yolo_transform is None
    assert validation.dataset.yolo_transform is None
    assert isinstance(augmented.dataset.yolo_transform, YOLOTrainingAugmentation)
    torch.manual_seed(42)
    train_image, train_targets, _ = next(iter(augmented))
    assert train_image.shape == baseline_image.shape
    assert not torch.equal(train_image, baseline_image)
    boxes = train_targets[:, 1:5]
    assert ((boxes[:, :2] - boxes[:, 2:] / 2) >= -1e-6).all()
    assert ((boxes[:, :2] + boxes[:, 2:] / 2) <= 1 + 1e-6).all()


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


@pytest.mark.parametrize(
    ("name", "expected"),
    [("dino", "denormalize"), ("dino-v1", "none"), ("dino-v2", "none"), ("mae", "none"), ("ijepa", "none")],
)
def test_yolo_selects_teacher_training_normalization(name, expected):
    fake = SimpleNamespace(
        to=lambda device: SimpleNamespace(model_name=name, feature_dim=16),
    )
    with patch("experiments.supervised_baselines.yolo.yolo.create_teacher_model", return_value=fake) as factory:
        _load_teacher_model(name, None, "auto", "cpu", input_norm=None)
    assert factory.call_args.kwargs["input_norm"] == expected


def test_yolo_preserves_explicit_teacher_normalization():
    fake = SimpleNamespace(to=lambda device: SimpleNamespace(model_name="mae", feature_dim=16))
    with patch("experiments.supervised_baselines.yolo.yolo.create_teacher_model", return_value=fake) as factory:
        _load_teacher_model("mae", None, "auto", "cpu", input_norm="imagenet")
    assert factory.call_args.kwargs["input_norm"] == "imagenet"


def test_yolo_teacher_report_metadata_and_json_export(tmp_path):
    assert _teacher_report_metadata("none", None) is None

    checkpoint_path = tmp_path / "mae.pth"
    local_teacher = SimpleNamespace(
        model_name="MAE-S",
        checkpoint_path=checkpoint_path,
        random_init=False,
    )
    assert _teacher_report_metadata("mae", local_teacher) == {
        "type": "mae",
        "model_name": "MAE-S",
        "source": "local_checkpoint",
        "checkpoint_path": str(checkpoint_path),
        "random_init": False,
    }

    downloaded_teacher = SimpleNamespace(model_name="Official-DINOv2-S", checkpoint_path=None)
    assert _teacher_report_metadata("dino-v2", downloaded_teacher)["source"] == "downloaded"

    report_path = tmp_path / "reports" / "training_report.json"
    report = {"metadata": {"augmentation": True}, "epochs": [{"epoch": 1, "validation": {"map": 0.25}}]}
    write_training_report(report_path, report)
    assert json.loads(report_path.read_text(encoding="utf-8")) == report
    assert not report_path.with_name(report_path.name + ".tmp").exists()


def test_yolo_saves_checkpoints_every_ten_epochs_and_at_final_epoch():
    assert not _should_save_checkpoint(9, 23)
    assert _should_save_checkpoint(10, 23)
    assert _should_save_checkpoint(20, 23)
    assert _should_save_checkpoint(23, 23)


@pytest.mark.parametrize("input_norm", ["none", "denormalize"])
def test_augmented_dataset_boxes_and_teacher_share_the_image(tmp_path, input_norm):
    (tmp_path / "annotations").mkdir()
    (tmp_path / "train2017").mkdir()
    pixels = np.zeros((64, 96, 3), dtype=np.uint8)
    pixels[16:48, 24:72] = 255
    Image.fromarray(pixels).save(tmp_path / "train2017" / "image.png")
    annotations = {
        "images": [{"id": 1, "file_name": "image.png", "width": 96, "height": 64}],
        "categories": [{"id": 3, "name": "object"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 3, "bbox": [24, 16, 48, 32], "area": 1536}],
    }
    (tmp_path / "annotations" / "instances_train2017.json").write_text(json.dumps(annotations))
    from components.dataset.coco_like_detection_dataset import COCOLikeDetectionDataset

    dataset = COCOLikeDetectionDataset(str(tmp_path), image_size=64, yolo_transform=YOLOTrainingAugmentation(64))
    crop = {"top": 8, "left": 8, "height": 48, "width": 48}
    affine = {"angle": 0.0, "translate": (4, -4), "scale": 1.0, "shear": (0.0, 0.0)}
    draws = [torch.tensor(value) for value in (0.0, 0.0, 0.0, 1.0, 1.0)]
    with (
        patch.object(v2.RandomResizedCrop, "make_params", return_value=crop),
        patch.object(v2.RandomAffine, "make_params", return_value=affine),
        patch("torch.rand", side_effect=draws),
    ):
        image, targets, _ = dataset[0]
    torch.testing.assert_close(targets, torch.tensor([[0.4375, 0.4375, 2 / 3, 2 / 3, 0.0]]))
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    raw_image = image * std + mean
    foreground_pixels = torch.nonzero(raw_image[0] > 0.5)
    torch.testing.assert_close(foreground_pixels.amin(0).float(), torch.tensor([7.0, 7.0]), atol=1, rtol=0)
    torch.testing.assert_close(foreground_pixels.amax(0).float(), torch.tensor([48.0, 48.0]), atol=1, rtol=0)
    mask = _foreground_mask([targets], 1, 4, 4, "cpu")
    expected_mask = torch.zeros(1, 1, 4, 4)
    expected_mask[:, :, :3, :3] = 1
    torch.testing.assert_close(mask, expected_mask)

    backbone = _OfficialBackbone()
    with patch_hub(backbone):
        teacher = create_teacher_model("dino-v1", input_size=32, input_norm=input_norm)
    model = YOLOv8(num_classes=1, teacher_model=teacher).train()
    model.distill_fraction = 0.5
    model.distill_fg_floor = 0.25
    images = torch.stack((image, torch.zeros_like(image)))
    with torch.no_grad():
        _, loss = model(images, fg_mask=mask.expand(2, -1, -1, -1))
    expected_input = torch.nn.functional.interpolate(
        image.unsqueeze(0), size=(32, 32), mode="bilinear", align_corners=False, antialias=True
    )
    if input_norm == "denormalize":
        expected_input = expected_input * std.unsqueeze(0) + mean.unsqueeze(0)
    torch.testing.assert_close(backbone.last_input, expected_input)
    assert torch.isfinite(loss)
    assert not backbone.training and not backbone.weight.requires_grad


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
    with patch("experiments.supervised_baselines.yolo.yolo_inference.YOLOInference") as inference:
        inference_and_draw("checkpoint.pth", "input.png", "out.png", image_size=320)
    inference.return_value.infer.assert_called_once_with("input.png", image_size=320)


@pytest.mark.parametrize("flat_targets", [False, True])
@pytest.mark.parametrize("has_detection", [False, True])
def test_evaluate_ap_with_both_collations_and_uint8_images(flat_targets, has_detection):
    class FixedDetector(torch.nn.Module):
        def forward(self, images, with_teacher=True):
            mean = images.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
            std = images.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
            torch.testing.assert_close(images, ((torch.full_like(images, 128 / 255) - mean) / std))
            assert not with_teacher and not torch.is_grad_enabled()
            prediction = torch.full((1, 8, 2, 2), -30.0)
            if has_detection:
                prediction[0, :4, 0, 1] = torch.tensor([0, 0, -math.log(4), -math.log(4)])
                prediction[0, 4, 0, 1] = 10
                prediction[0, 7, 0, 1] = 10
            return [prediction], torch.tensor(0.0)

    targets = torch.tensor([[0.75, 0.25, 0.5, 0.5, 2]])
    targets = torch.cat((torch.zeros(1, 1), targets), dim=1) if flat_targets else [targets]
    loader = [(torch.full((1, 3, 32, 32), 128, dtype=torch.uint8), targets, [1])]
    result = _evaluate(
        FixedDetector(),
        loader,
        torch.device("cpu"),
        distill_weight=0,
        num_classes=3,
        with_teacher=False,
        nms_on_cpu=True,
    )
    assert math.isfinite(result["loss"])
    assert result["ap50"] == pytest.approx(float(has_detection))
    assert result["ap"] == pytest.approx(float(has_detection))


def test_yolo_draw_saves_image_and_reports_write_failure(tmp_path):
    image = tmp_path / "input.png"
    Image.new("RGB", (200, 100)).save(image)
    detections = [{"bbox": (50, 25, 150, 75), "class_id": 1, "class_name": "object", "confidence": 0.9}]
    output = tmp_path / "nested" / "output.png"
    YOLOInference.draw_detections(str(image), detections, str(output))
    with Image.open(output) as drawn:
        assert drawn.size == (200, 100)
        assert drawn.getpixel((50, 25)) != (0, 0, 0)
    with (
        patch("experiments.supervised_baselines.yolo.yolo_inference.cv2.imwrite", return_value=False),
        pytest.raises(OSError, match="Could not save"),
    ):
        YOLOInference.draw_detections(str(image), detections, str(output))
