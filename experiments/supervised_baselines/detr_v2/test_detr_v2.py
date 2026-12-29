import json
import random

import pytest
import torch
from components.detection.detr_v2 import DetrV2, DetrV2Config, decode_detr_v2, position_embedding
from experiments.supervised_baselines.detr_v2 import detr_v2 as trainer
from experiments.supervised_baselines.detr_v2.data import (
    AspectGroupedBatchSampler,
    DetrTransform,
    collate,
    landscape_flags,
    make_loaders,
    normalize,
    resized_size,
)
from experiments.supervised_baselines.detr_v2.detr_v2 import build_optimizer, evaluate, lr_factor, train
from experiments.supervised_baselines.detr_v2.losses import detr_v2_loss, match
from PIL import Image

SMALL = {
    "num_classes": 3,
    "backbone": "resnet18",
    "backbone_weights": "none",
    "num_queries": 20,
    "encoder_layers": 2,
    "decoder_layers": 2,
    "deformable_impl": "torch",
}
TARGETS = [
    {"labels": torch.tensor([0, 2]), "boxes": torch.tensor([[0.3, 0.3, 0.2, 0.4], [0.7, 0.6, 0.3, 0.2]])},
    {"labels": torch.zeros(0, dtype=torch.long), "boxes": torch.zeros(0, 4)},
]
VARIANTS = [(False, False), (True, False), (True, True)]


@pytest.mark.parametrize(("box_refine", "two_stage"), VARIANTS)
def test_shapes_and_gradients(box_refine, two_stage):
    torch.manual_seed(0)
    model = DetrV2(DetrV2Config(**SMALL, box_refine=box_refine, two_stage=two_stage))
    output = model(torch.randn(2, 3, 128, 96))
    assert output["logits"].shape == (2, 2, 20, 3) and output["boxes"].shape == (2, 2, 20, 4)
    assert ("enc_logits" in output) == two_stage
    loss, parts = detr_v2_loss(output, TARGETS)
    loss.backward()
    assert torch.isfinite(loss) and parts["class"] > 0
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing


def test_padding_does_not_change_the_prediction_much():
    """Masks must keep padded pixels out of the attention: same image, padded or not."""
    torch.manual_seed(0)
    model = DetrV2(DetrV2Config(**SMALL, two_stage=False)).eval()
    image = torch.randn(1, 3, 128, 128)
    padded = torch.zeros(1, 3, 256, 192)
    padded[..., :128, :128] = image
    mask = torch.ones(1, 256, 192, dtype=torch.bool)
    mask[:, :128, :128] = False
    with torch.no_grad():
        alone, with_padding = model(image), model(padded, mask)
    # not exact: convolutions see the zero border and level sizes are rounded
    assert (alone["boxes"] - with_padding["boxes"]).abs().max() < 0.05


def test_position_embedding_ignores_padding():
    mask = torch.ones(1, 6, 8, dtype=torch.bool)
    mask[:, :3, :4] = False
    padded = position_embedding(mask, 16).reshape(6, 8, 32)[:3, :4]
    alone = position_embedding(torch.zeros(1, 3, 4, dtype=torch.bool), 16).reshape(3, 4, 32)
    torch.testing.assert_close(padded, alone)


def test_frozen_parts_of_the_imagenet_backbone():
    model = DetrV2(DetrV2Config(**{**SMALL, "backbone_weights": "imagenet"}), load_pretrained=False)
    trainable = {n for n, p in model.backbone.named_parameters() if p.requires_grad}
    assert trainable and all(n.split(".")[1].startswith(("layer2", "layer3", "layer4")) for n in trainable)


def test_match_and_perfect_prediction():
    boxes = torch.tensor([[[0.9, 0.9, 0.1, 0.1], [0.3, 0.3, 0.2, 0.4], [0.7, 0.6, 0.3, 0.2]]])
    logits = torch.full((1, 3, 3), -12.0)
    logits[0, 1, 0] = logits[0, 2, 2] = 12.0
    rows, columns = match(logits, boxes, TARGETS[:1])[0]
    assert dict(zip(rows.tolist(), columns.tolist())) == {1: 0, 2: 1}
    loss, _ = detr_v2_loss({"logits": logits[None], "boxes": boxes[None]}, TARGETS[:1])
    assert loss < 1e-4


def test_optimizer_groups_and_schedule():
    model = DetrV2(DetrV2Config(**SMALL, two_stage=False))
    optimizer = build_optimizer(model, 2e-4, 2e-5, 1e-4)
    assert sorted(g["base_lr"] for g in optimizer.param_groups) == pytest.approx([2e-5, 2e-5, 2e-4])
    assert lr_factor(39, 10**6, 40, 0) == 1.0
    assert lr_factor(40, 10**6, 40, 0) == pytest.approx(0.1)
    assert lr_factor(0, 4, 40, 10) == pytest.approx(0.5)


def test_resized_size_keeps_aspect_ratio_and_long_side():
    assert resized_size(480, 640, 800, 1333) == (800, 1066)
    assert max(resized_size(300, 1200, 800, 1333)) <= 1333


def test_augmentation_moves_boxes_with_the_pixels():
    transform = DetrTransform(augment=True, scales=(96, 128), max_size=200)
    for seed in range(40):
        random.seed(seed)
        image = torch.zeros(3, 120, 160)
        image[:, 30:80, 20:70] = 1.0  # object, XYWH (20, 30, 50, 50)
        targets = {
            "boxes": torch.tensor([[20.0, 30.0, 50.0, 50.0], [0.0, 0.0, 10.0, 10.0]]),
            "labels": torch.tensor([1, 2]),
            "iscrowd": torch.tensor([0, 1]),
            "image_id": torch.tensor([7]),
        }
        out, target = transform(image, targets)
        assert target["labels"].tolist() in ([1], [])  # the crowd box is always dropped
        assert target["orig_size"].tolist() == [160, 120]
        if target["labels"].numel() == 0:
            continue  # cropped away
        ys, xs = torch.nonzero(out[0] > 0.5, as_tuple=True)
        height, width = out.shape[-2:]
        seen = torch.tensor([xs.min() / width, ys.min() / height, (xs.max() + 1) / width, (ys.max() + 1) / height])
        cx, cy, w, h = target["boxes"][0]
        wanted = torch.stack((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        torch.testing.assert_close(seen, wanted, atol=0.04, rtol=0)


def test_collate_pads_and_masks():
    images, mask, _ = collate([(torch.ones(3, 4, 6), {}, 0), (torch.ones(3, 5, 3), {}, 1)])
    assert images.shape == (2, 3, 5, 6) and mask[0, 4].all() and mask[1, :, 3:].all()
    assert torch.equal(images[:, 0] == 0, mask)


def test_normalize_zeroes_the_padding():
    images, mask, _ = collate(
        [(torch.full((3, 4, 4), 255, dtype=torch.uint8), {}, 0), (torch.zeros(3, 2, 4, dtype=torch.uint8), {}, 1)]
    )
    out = normalize(images, mask)
    assert out.dtype == torch.float32 and out[0, 0, 0, 0] == pytest.approx((1 - 0.485) / 0.229)
    assert out[1, 0, 0, 0] == pytest.approx(-0.485 / 0.229) and (out[1, :, 2:] == 0).all()


def test_batches_hold_one_orientation_and_shapes_are_cached(tmp_path):
    _write_coco(tmp_path / "data")
    annotations = tmp_path / "data/annotations/instances_train2017.json"
    assert landscape_flags(annotations, tmp_path).tolist() == [True, True]
    assert landscape_flags(annotations, tmp_path).tolist() == [True, True]  # from the cache
    flags = torch.tensor([True, False] * 7).numpy()
    sampler = AspectGroupedBatchSampler(flags, 3, seed=0)
    batches = list(sampler)
    assert len(batches) == len(sampler) == 4
    assert all(len({bool(flags[i]) for i in batch}) == 1 for batch in batches)
    assert len({i for batch in batches for i in batch}) == 12
    # a new process (resume) sees the same order for an epoch, and another one for the next epoch
    again = AspectGroupedBatchSampler(flags, 3, seed=0)
    assert list(again) == batches
    again.set_epoch(1)
    assert list(again) != batches
    again.set_epoch(0, skip=3)
    assert list(again) == batches[3:] and len(again) == 4


def _write_coco(root):
    """Two non-square images with sparse category ids, one box each."""
    for split in ("train", "val"):
        (root / f"{split}2017").mkdir(parents=True)
        (root / "annotations").mkdir(exist_ok=True)
        images, annotations = [], []
        for i, category in ((1, 7), (2, 9)):
            Image.new("RGB", (96, 64), (i * 60, 0, 0)).save(root / f"{split}2017" / f"{i}.jpg")
            images.append({"id": i, "file_name": f"{i}.jpg", "width": 96, "height": 64})
            annotations.append(
                {"id": i, "image_id": i, "category_id": category, "bbox": [8, 12, 40, 30], "area": 1200, "iscrowd": 0}
            )
        categories = [{"id": 7, "name": "a"}, {"id": 9, "name": "b"}]
        content = {"images": images, "annotations": annotations, "categories": categories}
        (root / "annotations" / f"instances_{split}2017.json").write_text(json.dumps(content))


class _Oracle(torch.nn.Module):
    """Predicts the ground truth of the two images above, in call order."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, images, mask):
        box = torch.tensor([(8 + 20) / 96, (12 + 15) / 64, 40 / 96, 30 / 64])
        logits = torch.full((1, 1, 1, 2), -10.0)
        logits[..., self.calls] = 10.0
        self.calls += 1
        return {"logits": logits, "boxes": box.expand(1, 1, 1, 4)}


def test_evaluation_maps_boxes_and_categories_back(tmp_path):
    _write_coco(tmp_path)
    _, val_loader = make_loaders(tmp_path, 1, 0, 0, False, (128,), 200)
    annotations = tmp_path / "annotations/instances_val2017.json"
    metrics = evaluate(_Oracle(), val_loader, annotations, torch.device("cpu"), amp=False)
    assert metrics["ap"] == pytest.approx(1.0)


def test_decode_returns_the_best_first():
    logits = torch.tensor([[[[0.0, 1.0], [3.0, -1.0]]]])
    boxes = torch.tensor([[[[0.5, 0.5, 0.2, 0.2], [0.2, 0.2, 0.2, 0.2]]]])
    found, scores, labels = decode_detr_v2({"logits": logits, "boxes": boxes}, max_det=2)[0]
    assert labels.tolist() == [0, 1] and scores[0] > scores[1]
    torch.testing.assert_close(found[0], torch.tensor([0.1, 0.1, 0.3, 0.3]))


def test_train_resume_and_eval_only(tmp_path):
    _write_coco(tmp_path / "data")
    options = {
        "data_root": str(tmp_path / "data"),
        "save_dir": str(tmp_path / "run"),
        "scales": [96],
        "max_size": 160,
        "batch_size": 2,
        "num_workers": 0,
        **SMALL,
    }
    train(epochs=1, accumulate=2, log_interval=1, **{**options, "batch_size": 1})
    train(epochs=2, resume=str(tmp_path / "run" / "last.pth"), **options)
    report = json.loads((tmp_path / "run" / "training_report.json").read_text())
    assert [e["epoch"] for e in report["epochs"]] == [1, 2]
    metrics = train(eval_only=True, resume=str(tmp_path / "run" / "last.pth"), **options)
    assert 0.0 <= metrics["ap"] <= 1.0


def test_resume_inside_an_epoch(tmp_path, monkeypatch):
    """Stop after the mid-epoch save, resume, and see exactly the batches that were left."""
    _write_coco(tmp_path / "data")
    options = {
        "data_root": str(tmp_path / "data"),
        "save_dir": str(tmp_path / "run"),
        "scales": [96],
        "max_size": 160,
        "batch_size": 1,
        "num_workers": 0,
        "eval_interval": 0,
        "save_interval": 1,
        **SMALL,
    }
    seen = []
    loss_function = trainer.detr_v2_loss

    def spy(output, targets, *args):
        seen.append(int(targets[0]["image_id"]))
        return loss_function(output, targets, *args)

    class Stop(Exception):
        pass

    save = trainer.save_checkpoint

    def save_then_stop(*args):
        save(*args)
        raise Stop

    monkeypatch.setattr(trainer, "detr_v2_loss", spy)
    monkeypatch.setattr(trainer, "save_checkpoint", save_then_stop)
    with pytest.raises(Stop):
        train(epochs=1, **options)
    checkpoint = torch.load(tmp_path / "run" / "last.pth", weights_only=True)
    assert (checkpoint["epoch"], checkpoint["step"]) == (0, 1)
    monkeypatch.setattr(trainer, "save_checkpoint", save)
    train(epochs=1, resume=str(tmp_path / "run" / "last.pth"), **options)
    assert sorted(seen) == [1, 2]  # each image once over both processes
    checkpoint = torch.load(tmp_path / "run" / "last.pth", weights_only=True)
    assert checkpoint["epoch"] == 1 and "step" not in checkpoint
