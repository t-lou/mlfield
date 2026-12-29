"""The optional seg / pose tasks of DETR V2."""

import json

import pytest
import torch
from components.detection.detr_v2 import DetrV2, DetrV2Config
from experiments.supervised_baselines.detr_v2.data import DetrTransform, make_loaders, stride_masks
from experiments.supervised_baselines.detr_v2.detr_v2 import evaluate, train
from experiments.supervised_baselines.detr_v2.losses import _among, detr_v2_loss, uncertain_points
from PIL import Image

SMALL = {
    "backbone": "resnet18",
    "backbone_weights": "none",
    "num_queries": 10,
    "encoder_layers": 1,
    "decoder_layers": 2,
    "deformable_impl": "torch",
}
ALL_TASKS = ("det", "seg", "pose")


def _targets(height, width):
    """One person with a mask and two annotated keypoints."""
    masks = torch.zeros(1, height, width, dtype=torch.uint8)
    masks[:, 8:40, 8:32] = 1
    keypoints = torch.zeros(1, 17, 3)
    keypoints[0, 1] = torch.tensor([0.3, 0.3, 2])  # left eye
    keypoints[0, 2] = torch.tensor([0.4, 0.3, 1])  # right eye
    return {
        "labels": torch.tensor([0]),
        "boxes": torch.tensor([[0.3, 0.4, 0.4, 0.5]]),
        "masks": stride_masks(masks),
        "keypoints": keypoints,
        "keypoint_scale": torch.tensor([[0.3, 0.35]]),
    }


def _model(tasks, **extra):
    torch.manual_seed(0)
    return DetrV2(DetrV2Config(tasks=tasks, **SMALL, **extra))


def test_det_weights_do_not_depend_on_the_tasks():
    plain, multi = _model(("det",)).state_dict(), _model(("pose", "det", "seg")).state_dict()
    assert not any(key.startswith(("mask_head", "keypoint_decoder", "keypoint_head")) for key in plain)
    assert all(torch.equal(value, multi[key]) for key, value in plain.items())
    with pytest.raises(ValueError):
        DetrV2Config(tasks=("seg",))


@pytest.mark.parametrize("tasks", [("det", "seg"), ("det", "pose"), ALL_TASKS])
def test_extra_losses_reach_their_heads(tasks):
    model = _model(tasks)
    images = torch.randn(2, 3, 67, 93)
    output = model(images)
    if "seg" in tasks:
        assert output["pixel_embed"].shape == (2, 256, 17, 24)  # ceil(H / 4), ceil(W / 4)
    if "pose" in tasks:
        assert output["keypoints"].shape == (5, 2, 10, 17, 3)  # initial + 4 layers
    empty = {
        "labels": torch.zeros(0, dtype=torch.long),
        "boxes": torch.zeros(0, 4),
        "masks": torch.zeros(0, 17, 24, dtype=torch.uint8),
        "keypoints": torch.zeros(0, 17, 3),
        "keypoint_scale": torch.zeros(0, 2),
    }
    total, parts = detr_v2_loss(output, [_targets(67, 93), empty])
    total.backward()
    assert torch.isfinite(total)
    assert ("mask_dice" in parts) == ("seg" in tasks) and ("kpt_oks" in parts) == ("pose" in tasks)
    groups = model.task_parameters()
    assert len(groups) == len(tasks)
    assert sum(len(group) for group in groups) == len(list(model.parameters()))
    for group in groups[1:]:
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in group)
    # batches without any object keep a finite loss
    total, _ = detr_v2_loss(model(images), [empty, empty])
    assert torch.isfinite(total)


def test_query_pose_head():
    model = _model(("det", "pose"), pose_head="query")
    output = model(torch.randn(1, 3, 67, 93))
    assert output["keypoints"].shape == (2, 1, 10, 17, 3)  # one per decoder layer
    total, parts = detr_v2_loss(output, [_targets(67, 93)])
    total.backward()
    assert "kpt_oks" in parts and all(p.grad is not None for p in model.task_parameters()[1])
    assert not hasattr(model, "keypoint_decoder")


def test_pose_decoder_runs_on_the_best_person_queries():
    model = _model(("det", "pose"), keypoint_queries=4)
    output = model(torch.randn(2, 3, 67, 93))
    assert output["keypoints"].shape == (5, 2, 4, 17, 3)
    scores = output["logits"][-1, ..., 0]
    assert torch.equal(output["keypoint_queries"], scores.topk(4, dim=1).indices)
    selected = torch.tensor([[7, 2, 5, 0]])
    indices = [(torch.tensor([2, 3, 7]), torch.tensor([0, 1, 2]))]  # query 3 was not decoded
    rows, columns = _among(indices, selected, 10)[0]
    assert rows.tolist() == [1, 0] and columns.tolist() == [0, 2]


class _Flipper(DetrTransform):
    def __init__(self):
        super().__init__(augment=True, scales=(64,), max_size=1000)


def test_masks_and_keypoints_follow_the_pixels(monkeypatch):
    image = torch.zeros(3, 64, 96, dtype=torch.uint8)
    image[:, 16:48, 8:40] = 255
    masks = (image[:1] > 0).to(torch.uint8)
    keypoints = torch.zeros(1, 17, 3)
    keypoints[0, 1] = torch.tensor([12.0, 20.0, 2])  # left eye near the left edge of the box
    keypoints[0, 2] = torch.tensor([36.0, 20.0, 2])
    targets = {
        "boxes": torch.tensor([[8.0, 16.0, 32.0, 32.0]]),
        "labels": torch.tensor([0]),
        "iscrowd": torch.tensor([0]),
        "masks": masks,
        "keypoints": keypoints,
        "image_id": torch.tensor([1]),
    }
    draws = iter([0.0, 1.0])  # flip, no crop
    monkeypatch.setattr("random.random", lambda: next(draws))
    flipped, out = _Flipper()(image, targets)
    assert out["masks"].shape == (1, 16, 24)
    assert torch.equal(out["masks"][0].bool(), stride_masks(flipped[:1] > 127)[0])
    # the eye that was on the right is now the left one, on the left
    assert out["keypoints"][0, 1].tolist() == pytest.approx([(96 - 36) / 96, 20 / 64, 2])
    assert out["keypoints"][0, 2].tolist() == pytest.approx([(96 - 12) / 96, 20 / 64, 2])
    assert (out["keypoints"][0, 3:] == 0).all()


def test_crop_drops_outside_keypoints(monkeypatch):
    transform = DetrTransform(augment=True)
    values = iter([32, 32, 0, 32])  # crop width, height, top, left
    monkeypatch.setattr("random.randint", lambda a, b: next(values))
    extras = {
        "masks": torch.ones(1, 64, 96, dtype=torch.uint8),
        "keypoints": torch.tensor([[[10.0, 10, 2], [40, 10, 2]]]),
    }
    transform._crop(torch.zeros(3, 64, 96), torch.tensor([[0.0, 0, 96, 64]]), extras)
    assert extras["masks"].shape == (1, 32, 32)
    assert extras["keypoints"].tolist() == [[[0, 0, 0], [8, 10, 2]]]


def _write_coco(root):
    """One image per split with a person (mask, keypoints) and another object."""
    keypoints = [0] * 51
    for index, (x, y) in enumerate([(16, 20), (30, 20), (24, 36)]):
        keypoints[3 * index : 3 * index + 3] = [x, y, 2]
    for split in ("train", "val"):
        (root / f"{split}2017").mkdir(parents=True)
        (root / "annotations").mkdir(exist_ok=True)
        Image.new("RGB", (96, 64), (90, 0, 0)).save(root / f"{split}2017" / "1.jpg")
        annotations = [
            {"id": i, "image_id": 1, "category_id": category, "bbox": [x, 12, 32, 40], "area": 1280, "iscrowd": 0,
             "segmentation": [[x, 12, x + 32, 12, x + 32, 52, x, 52]]}
            for i, category, x in ((1, 1, 8), (2, 3, 56))
        ]  # fmt: skip
        content = {
            "images": [{"id": 1, "file_name": "1.jpg", "width": 96, "height": 64}],
            "annotations": annotations,
            "categories": [{"id": 1, "name": "person"}, {"id": 3, "name": "car"}],
        }
        (root / "annotations" / f"instances_{split}2017.json").write_text(json.dumps(content))
        content["annotations"] = [{**annotations[0], "keypoints": keypoints, "num_keypoints": 3}]
        content["categories"] = content["categories"][:1]
        (root / "annotations" / f"person_keypoints_{split}2017.json").write_text(json.dumps(content))


class _Oracle(torch.nn.Module):
    """Predicts the person of ``_write_coco`` (input scale 2: 128 x 192)."""

    def forward(self, images, mask):
        height, width = images.shape[-2:]
        box = torch.tensor([24 / 96, 32 / 64, 32 / 96, 40 / 64])
        points = torch.zeros(17, 3)
        for index, (x, y) in enumerate([(16, 20), (30, 20), (24, 36)]):
            points[index] = torch.tensor([x / 96, y / 64, 10.0])
        pixel = torch.full((1, 1, height // 4, width // 4), -10.0)
        pixel[..., 6:26, 4:20] = 10.0  # x 8..40, y 12..52 at scale 2 / stride 4
        return {
            "logits": torch.tensor([10.0, -10.0]).view(1, 1, 1, 2),
            "boxes": box.view(1, 1, 1, 4),
            "keypoints": points.view(1, 1, 1, 17, 3),
            "mask_embed": torch.ones(1, 1, 1, 1),
            "pixel_embed": pixel,
            "mask_bias": torch.zeros(1),
        }


def test_evaluation_reports_all_tasks(tmp_path):
    _write_coco(tmp_path)
    _, loader = make_loaders(tmp_path, 1, 0, 0, False, (128,), 200, tasks=ALL_TASKS)
    annotations = tmp_path / "annotations/instances_val2017.json"
    metrics = evaluate(_Oracle(), loader, annotations, torch.device("cpu"), amp=False)
    # one of the two objects is found: the person class is perfect, the car class is missed
    assert metrics["ap"] == pytest.approx(0.5, abs=0.01)
    assert metrics["segm_ap"] == pytest.approx(0.5, abs=0.01)
    assert metrics["kpt_ap"] == pytest.approx(1.0)


@pytest.mark.parametrize("num_workers", [0, 2])
def test_train_resume_and_eval_with_all_tasks(tmp_path, num_workers):
    _write_coco(tmp_path / "data")
    options = {
        "data_root": str(tmp_path / "data"),
        "save_dir": str(tmp_path / "run"),
        "scales": [96],
        "max_size": 160,
        "batch_size": 1,
        "num_workers": num_workers,
        "tasks": list(ALL_TASKS),
        **SMALL,
    }
    train(epochs=1, **options)
    last = str(tmp_path / "run" / "last.pth")
    metrics = train(epochs=2, resume=last, **options)
    assert {"ap", "segm_ap", "kpt_ap"} <= set(metrics)
    report = json.loads((tmp_path / "run" / "training_report.json").read_text())
    assert {"mask_bce", "mask_dice", "kpt_l1", "kpt_oks", "kpt_vis"} <= set(report["epochs"][-1]["train"])
    assert "segm_ap" in train(eval_only=True, resume=last, **options)


def test_oks_scale_follows_the_segment_area():
    """``keypoint_scale`` gives the OKS of pycocotools: exp(-d^2 / (2 * area * (2 sigma)^2)), in pixels."""
    keypoints = torch.zeros(1, 17, 3)
    keypoints[0, 0] = torch.tensor([20.0, 20.0, 2])
    targets = {
        "boxes": torch.tensor([[10.0, 10, 40, 20]]),
        "labels": torch.tensor([0]),
        "iscrowd": torch.tensor([0]),
        "area": torch.tensor([400.0]),  # half of the box
        "keypoints": keypoints,
        "image_id": torch.tensor([1]),
    }
    _, out = DetrTransform(augment=False, scales=(128,), max_size=1000)(torch.zeros(3, 64, 96), targets)
    # twice the size: area 1600 px^2 in a 192 x 128 image
    assert out["keypoint_scale"][0].tolist() == pytest.approx([40 / 192, 40 / 128])


def test_uncertain_points_prefer_the_boundary():
    torch.manual_seed(0)
    logits = (torch.arange(32.0) - 15.5).expand(1, 32, 32)  # the boundary is the middle column
    points = uncertain_points(logits, 200)
    assert points.shape == (1, 200, 2)
    near = ((points[0, :, 0] - 0.5).abs() < 0.15).float().mean()
    assert near > 0.75  # uniform points: 0.3
