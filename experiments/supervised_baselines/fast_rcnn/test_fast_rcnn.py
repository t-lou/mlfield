import json
from dataclasses import asdict

import numpy as np
import pytest
import torch
from experiments.supervised_baselines.fast_rcnn import fast_rcnn
from experiments.supervised_baselines.fast_rcnn.fast_rcnn_model import (
    FastRCNNConfig,
    build_fast_rcnn,
    load_fast_rcnn,
    predict,
    to_torchvision_targets,
)
from experiments.supervised_baselines.training_utils import epoch_checkpoint_path, latest_epoch_checkpoint
from PIL import Image

SIZE = 64


def _tiny_config(**overrides) -> FastRCNNConfig:
    options = dict(num_classes=3, backbone="resnet18", image_size=SIZE, trainable_layers=5)
    options.update(overrides)
    return FastRCNNConfig(**options)


def _make_coco(root, images_per_split: int = 4) -> None:
    """A COCO-like tree with sparse category ids (1, 3, 7) and one box per image (one extra crowd box in image 0)."""
    (root / "annotations").mkdir(parents=True)
    for split in ("train", "val"):
        (root / f"{split}2017").mkdir()
        images, annotations = [], []
        for i in range(images_per_split):
            name = f"{i:06d}.jpg"
            Image.new("RGB", (96, 72), color=(40 * i, 90, 160)).save(root / f"{split}2017" / name)
            images.append({"id": 100 + i, "file_name": name, "width": 96, "height": 72})
            annotations.append(
                {
                    "id": 1000 + i,
                    "image_id": 100 + i,
                    "category_id": (1, 3, 7)[i % 3],
                    "bbox": [10, 8, 40, 30],
                    "area": 1200.0,
                    "iscrowd": 0,
                }
            )
        annotations.append(
            {"id": 2000, "image_id": 100, "category_id": 1, "bbox": [0, 0, 20, 20], "area": 400.0, "iscrowd": 1}
        )
        categories = [{"id": c, "name": f"c{c}"} for c in (1, 3, 7)]
        payload = {"images": images, "annotations": annotations, "categories": categories}
        (root / "annotations" / f"instances_{split}2017.json").write_text(json.dumps(payload))


def test_config_validation():
    with pytest.raises(ValueError):
        FastRCNNConfig(backbone="vgg16")
    with pytest.raises(ValueError):
        FastRCNNConfig(trainable_layers=6)


def test_targets_are_converted_to_the_torchvision_format():
    target = {
        "boxes": torch.tensor([[10.0, 20.0, 30.0, 40.0], [0.0, 0.0, 50.0, 50.0], [5.0, 5.0, 0.5, 9.0]]),
        "labels": torch.tensor([4, 2, 1]),
        "iscrowd": torch.tensor([0, 1, 0]),
    }
    (converted,) = to_torchvision_targets([target])
    torch.testing.assert_close(converted["boxes"], torch.tensor([[10.0, 20.0, 40.0, 60.0]]))  # XYXY
    assert converted["labels"].tolist() == [5]  # shifted by the background; crowd and sub-pixel boxes are gone

    empty = {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long), "iscrowd": torch.zeros(0)}
    (converted,) = to_torchvision_targets([empty])
    assert converted["boxes"].shape == (0, 4) and converted["labels"].shape == (0,)


def test_train_loss_and_predictions_with_background_only_image():
    torch.manual_seed(0)
    model = build_fast_rcnn(_tiny_config())
    images = [torch.rand(3, SIZE, SIZE) for _ in range(2)]
    targets = [
        {"boxes": torch.tensor([[8.0, 8.0, 40.0, 44.0]]), "labels": torch.tensor([2])},
        {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)},
    ]
    model.train()
    losses = model(images, targets)
    assert set(losses) == {"loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"}
    total = sum(losses.values())
    assert torch.isfinite(total)
    total.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())

    detections = predict(model, torch.stack(images), score_threshold=0.0)
    assert len(detections) == 2
    for boxes, scores, labels in detections:
        assert boxes.shape == (len(scores), 4) and labels.shape == scores.shape
        assert bool(((labels >= 0) & (labels < 3)).all())  # 0-based class indices again


def test_predict_applies_score_threshold():
    torch.manual_seed(0)
    model = build_fast_rcnn(_tiny_config(box_score_thresh=0.0))
    images = torch.rand(1, 3, SIZE, SIZE)
    (everything,) = predict(model, images, score_threshold=0.0)
    (filtered,) = predict(model, images, score_threshold=float(everything[1].median()))
    assert 0 < len(filtered[1]) <= len(everything[1]) and bool((filtered[1] >= everything[1].median()).all())


def test_train_evaluate_checkpoint_and_resume(tmp_path):
    data_root, save_dir = tmp_path / "coco", tmp_path / "run"
    _make_coco(data_root)
    cfg = _tiny_config()
    kwargs = dict(
        data_root=str(data_root),
        save_dir=str(save_dir),
        cfg=cfg,
        batch_size=2,
        warmup_iters=1,
        use_amp=False,
        num_workers=0,
        eval_ap_interval=1,
        seed=0,
    )
    fast_rcnn.train(epochs=1, **kwargs)
    assert latest_epoch_checkpoint(save_dir) == (1, epoch_checkpoint_path(save_dir, 1))

    with pytest.raises(FileExistsError):  # a fresh run does not continue in an used directory
        fast_rcnn.train(epochs=1, **kwargs)

    fast_rcnn.train(epochs=2, resume=True, **kwargs)
    assert latest_epoch_checkpoint(save_dir)[0] == 2

    with pytest.raises(ValueError, match="different model config"):
        fast_rcnn.train(epochs=3, resume=True, **{**kwargs, "cfg": _tiny_config(num_classes=4)})

    model, loaded_cfg = load_fast_rcnn(epoch_checkpoint_path(save_dir, 2))
    assert asdict(loaded_cfg) == asdict(cfg) and not model.training


def test_evaluate_scores_a_perfect_detector_with_one():
    class Perfect(torch.nn.Module):
        """Returns the ground truth (the batch below has one box of class 1 per image) with score 1."""

        def forward(self, images):
            return [
                {"boxes": torch.tensor([[10.0, 8.0, 50.0, 38.0]]), "scores": torch.ones(1), "labels": torch.tensor([2])}
                for _ in images
            ]

    target = {
        "boxes": torch.tensor([[10.0, 8.0, 40.0, 30.0]]),
        "labels": torch.tensor([1]),
        "iscrowd": torch.tensor([0]),
    }
    loader = [(torch.zeros(2, 3, SIZE, SIZE, dtype=torch.uint8), [target, target], [1, 2])]
    metrics = fast_rcnn.evaluate(Perfect(), loader, torch.device("cpu"), SIZE, num_classes=3)
    assert metrics["ap"] == pytest.approx(1.0) and metrics["ap50"] == pytest.approx(1.0)


def _make_box_dataset(root, count: int = 8) -> None:
    """Non-square images (stretched to a square on load) with one white box on black, and its exact annotation."""
    (root / "annotations").mkdir(parents=True)
    for split in ("train", "val"):
        (root / f"{split}2017").mkdir()
        images, annotations = [], []
        for i in range(count):
            width, height = 200 + 20 * i, 120 + 10 * i
            x, y, box_w, box_h = 30 + 5 * i, 20 + 3 * i, 70, 50
            pixels = np.zeros((height, width, 3), np.uint8)
            pixels[y : y + box_h, x : x + box_w] = 255
            Image.fromarray(pixels).save(root / f"{split}2017" / f"{i}.png")
            images.append({"id": i, "file_name": f"{i}.png", "width": width, "height": height})
            annotations.append(
                {"id": i, "image_id": i, "category_id": 5, "bbox": [x, y, box_w, box_h], "area": 3500.0, "iscrowd": 0}
            )
        payload = {"images": images, "annotations": annotations, "categories": [{"id": 5, "name": "a"}]}
        (root / "annotations" / f"instances_{split}2017.json").write_text(json.dumps(payload))


def _iou(a, b) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union


@pytest.mark.parametrize("augment", [False, True])
def test_boxes_stay_aligned_with_the_object_through_resize_and_augmentation(tmp_path, augment):
    """The annotation must keep covering the white box after the stretch to a square, crops, affines and flips."""
    _make_box_dataset(tmp_path / "coco")
    torch.manual_seed(0)
    train_loader, _ = fast_rcnn._create_detection_loaders(str(tmp_path / "coco"), 4, 0, 0, 128, augment=augment)
    ious = []
    for _ in range(12 if augment else 1):
        for images, targets, _ in train_loader:
            for image, target in zip(images, targets):
                assert image.dtype == torch.uint8 and image.shape == (3, 128, 128)
                if len(target["boxes"]) == 0:
                    continue  # the augmentation may crop the only object away
                ys, xs = torch.where(image[0] > 128)
                x, y, w, h = target["boxes"][0].tolist()
                ious.append(
                    _iou(
                        (x, y, x + w, y + h),
                        (xs.min().item(), ys.min().item(), xs.max().item() + 1, ys.max().item() + 1),
                    )
                )
    assert len(ious) >= 8 and min(ious) > 0.85 and np.mean(ious) > 0.93


def test_gpu_color_jitter_keeps_range_and_shape_and_changes_pixels():
    images = torch.rand(4, 3, 16, 16)
    (first, *_) = fast_rcnn._to_float((images * 255).to(torch.uint8), torch.device("cpu"), color_jitter=True)
    assert first.shape == (3, 16, 16) and first.min() >= 0 and first.max() <= 1
    plain = fast_rcnn._to_float((images * 255).to(torch.uint8), torch.device("cpu"))
    assert not torch.equal(
        torch.stack(plain), torch.stack(fast_rcnn._to_float((images * 255).to(torch.uint8), torch.device("cpu"), True))
    )


def test_training_with_augmentation_and_resume_uses_a_new_shuffle(tmp_path):
    data_root, save_dir = tmp_path / "coco", tmp_path / "run"
    _make_coco(data_root)
    kwargs = dict(
        data_root=str(data_root),
        save_dir=str(save_dir),
        cfg=_tiny_config(),
        batch_size=2,
        warmup_iters=1,
        use_amp=False,
        num_workers=0,
        eval_ap_interval=0,
        seed=0,
        augment=True,
    )
    fast_rcnn.train(epochs=1, **kwargs)
    fast_rcnn.train(epochs=2, resume=True, **kwargs)
    first_run, _ = fast_rcnn._create_detection_loaders(str(data_root), 2, 0, 0, 64)
    resumed, _ = fast_rcnn._create_detection_loaders(str(data_root), 2, 0, 1, 64)
    assert [ids for _, _, ids in first_run] != [ids for _, _, ids in resumed]


def _classifier_checkpoint(path, arch="resnet18", with_ema=True):
    from components.utils.checkpoint_io import save_checkpoint
    from experiments.supervised_baselines.classifier.classifier_model import ClassifierConfig
    from experiments.supervised_baselines.classifier.classifier_model import build_classifier as build_classifier_model

    cfg = ClassifierConfig(arch=arch, num_classes=5, image_size=224)
    model, ema = build_classifier_model(cfg), build_classifier_model(cfg)
    extra = {"ema": {"module": ema.state_dict(), "updates": 1}} if with_ema else {}
    save_checkpoint(path, asdict(cfg), model=model.state_dict(), **extra)
    return model, ema


def test_backbone_starts_from_a_classifier_checkpoint(tmp_path):
    raw, ema = _classifier_checkpoint(tmp_path / "cls.pth")
    cfg = _tiny_config(backbone_checkpoint=str(tmp_path / "cls.pth"), trainable_layers=3)
    model = build_fast_rcnn(cfg)
    body = model.backbone.body.state_dict()
    for key, value in ema.state_dict().items():  # the EMA weights, as load_classifier uses them
        if not key.startswith("fc.") and "num_batches_tracked" not in key:
            assert torch.equal(body[key], value), key
    assert not torch.equal(body["conv1.weight"], raw.state_dict()["conv1.weight"])
    assert type(model.backbone.body.layer2[0].bn1).__name__ == "FrozenBatchNorm2d"  # statistics are not re-estimated
    # a detector checkpoint carries the weights: rebuilding for it does not read the classifier file any more
    (tmp_path / "cls.pth").unlink()
    assert build_fast_rcnn(cfg, load_pretrained=False).backbone.body.conv1.weight.shape[0] == 64


def test_backbone_checkpoint_must_match_the_detector(tmp_path):
    _classifier_checkpoint(tmp_path / "r34.pth", arch="resnet34")
    with pytest.raises(ValueError, match="resnet34"):
        build_fast_rcnn(_tiny_config(backbone_checkpoint=str(tmp_path / "r34.pth")))
    with pytest.raises(ValueError, match="either"):
        _tiny_config(pretrained_backbone=True, backbone_checkpoint="x.pth")


def test_training_from_a_classifier_backbone_keeps_the_frozen_statistics_and_loads_without_it(tmp_path):
    _classifier_checkpoint(tmp_path / "cls.pth")
    _make_coco(tmp_path / "coco")
    cfg = _tiny_config(backbone_checkpoint=str(tmp_path / "cls.pth"), trainable_layers=3)
    start = build_fast_rcnn(cfg).backbone.body.state_dict()
    fast_rcnn.train(
        str(tmp_path / "coco"), str(tmp_path / "run"), cfg, epochs=1, batch_size=2, warmup_iters=1, use_amp=False,
        num_workers=0, eval_ap_interval=0, seed=0,
    )  # fmt: skip
    (tmp_path / "cls.pth").unlink()
    model, loaded = load_fast_rcnn(epoch_checkpoint_path(tmp_path / "run", 1))  # needs only the detector checkpoint
    trained = model.backbone.body.state_dict()
    assert loaded.backbone_checkpoint == cfg.backbone_checkpoint
    assert torch.equal(trained["layer1.0.bn1.running_mean"], start["layer1.0.bn1.running_mean"])  # frozen BatchNorm
    assert torch.equal(
        trained["layer1.0.conv1.weight"], start["layer1.0.conv1.weight"]
    )  # stage frozen by trainable_layers=3
    assert not torch.equal(trained["layer4.0.conv1.weight"], start["layer4.0.conv1.weight"])  # trained stage moved


def test_boxes_stay_float32_under_autocast():
    from experiments.supervised_baselines.fast_rcnn.fast_rcnn_model import FastRCNNConfig, build_fast_rcnn

    model = build_fast_rcnn(FastRCNNConfig(num_classes=3, backbone="resnet18", image_size=128)).eval()
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        out = model([torch.rand(3, 128, 128)])
    assert out[0]["boxes"].dtype == torch.float32


def test_fixed_size_transform_matches_torchvision_resize():
    from experiments.supervised_baselines.fast_rcnn.fast_rcnn_model import FastRCNNConfig, build_fast_rcnn
    from torchvision.models.detection.transform import GeneralizedRCNNTransform

    model = build_fast_rcnn(FastRCNNConfig(num_classes=3, backbone="resnet18", image_size=128))
    t = model.transform
    ref = GeneralizedRCNNTransform(t.min_size[0], t.max_size, t.image_mean, t.image_std)
    imgs = [torch.rand(3, 128, 128)]
    a, _ = t(imgs)
    b, _ = ref(imgs)
    assert torch.allclose(a.tensors, b.tensors, atol=1e-5)
    small, _ = t([torch.rand(3, 64, 64)])  # other sizes still get resized
    assert small.tensors.shape[-2:] == (128, 128)
