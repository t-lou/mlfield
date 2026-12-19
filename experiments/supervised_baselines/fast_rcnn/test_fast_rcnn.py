import json
from dataclasses import asdict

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
