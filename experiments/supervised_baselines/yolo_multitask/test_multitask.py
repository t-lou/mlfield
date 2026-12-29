import argparse
import json

import pytest
import torch
from components.dataset.coco_like_detection_dataset import COCOLikeDetectionDataset, Mode
from components.detection.yolo import YOLOv8
from components.detection.yolo_multitask import MultiTaskYOLO, decode_keypoint_scale
from components.detection.yolo_multitask_config import YOLOMultiTaskConfig
from components.utils.config import parse_config_args
from experiments.supervised_baselines.yolo_multitask.losses import multitask_loss
from experiments.supervised_baselines.yolo_multitask.train import build_dataset, collate_multitask, train
from PIL import Image, ImageDraw

ALL_TASKS = ("det", "seg", "pose")


def _write_coco(root, num_images=4):
    """Images of 160x128 with a person (red, polygon + 17 keypoints) and an object (green); ids are non-trivial."""
    (root / "annotations").mkdir(parents=True)
    for split in ("train", "val"):
        (root / f"{split}2017").mkdir()
        images, instances, persons = [], [], []
        for i in range(num_images):
            canvas = Image.new("RGB", (160, 128), (0, 0, 0))
            draw = ImageDraw.Draw(canvas)
            x = 10 + 8 * i
            draw.rectangle([x, 20, x + 48, 100], fill=(255, 0, 0))
            draw.rectangle([96, 40, 144, 88], fill=(0, 255, 0))
            canvas.save(root / f"{split}2017" / f"{i}.png")
            images.append({"id": 10 + i, "file_name": f"{i}.png", "width": 160, "height": 128})
            person = {
                "id": 100 + i,
                "image_id": 10 + i,
                "category_id": 1,
                "bbox": [x, 20, 48, 80],
                "area": 3840,
                "iscrowd": 0,
                "segmentation": [[x, 20, x + 48, 20, x + 48, 100, x, 100]],
            }
            thing = {
                "id": 200 + i,
                "image_id": 10 + i,
                "category_id": 7,
                "bbox": [96, 40, 48, 48],
                "area": 2304,
                "iscrowd": 0,
                "segmentation": [[96, 40, 144, 40, 144, 88, 96, 88]],
            }
            tiny = {
                "id": 300 + i,
                "image_id": 10 + i,
                "category_id": 7,
                "bbox": [1, 1, 0.5, 0.5],
                "area": 0.25,
                "iscrowd": 0,
                "segmentation": [[1, 1, 1.5, 1, 1.5, 1.5]],
            }
            instances += [tiny, person, thing]  # the skipped one first: alignment must survive the filter
            points = []
            for k in range(17):
                points += [x + 8 + 32 * (k % 2), 24 + 4 * k, 2] if k < 16 else [0, 0, 0]
            persons.append({**person, "keypoints": points, "num_keypoints": 16})
        categories = [{"id": 1, "name": "person"}, {"id": 7, "name": "thing"}]
        for name, annotations, cats in (
            ("instances", instances, categories),
            ("person_keypoints", persons, categories[:1]),
        ):
            payload = {"images": images, "annotations": annotations, "categories": cats}
            (root / "annotations" / f"{name}_{split}2017.json").write_text(json.dumps(payload))
    return root


@pytest.fixture
def coco(tmp_path):
    return _write_coco(tmp_path / "coco")


def test_default_loads_boxes_only_and_needs_no_keypoint_file(coco):
    (coco / "annotations" / "person_keypoints_train2017.json").unlink()
    dataset = COCOLikeDetectionDataset(str(coco), image_size=64)
    _, targets, _ = dataset[0]
    assert isinstance(targets, torch.Tensor) and targets.shape == (2, 5)


def test_yolo_multitask_targets_stay_aligned_with_the_boxes(coco):
    plain = COCOLikeDetectionDataset(str(coco), image_size=64)[0][1]
    dataset = build_dataset(str(coco), "train", 64, ALL_TASKS)
    _, targets, _ = dataset[0]
    torch.testing.assert_close(targets["boxes"], plain)
    assert targets["masks"].shape == (2, 16, 16) and targets["keypoints"].shape == (2, 17, 3)
    assert targets["num_keypoints"].tolist() == [16, 0] and not targets["iscrowd"].any()
    for box, mask in zip(targets["boxes"], targets["masks"]):
        rows, columns = torch.nonzero(mask, as_tuple=True)
        centre = torch.tensor([(columns.float().mean() + 0.5) / 16, (rows.float().mean() + 0.5) / 16])
        torch.testing.assert_close(centre, box[:2], atol=1 / 16, rtol=0)
    # first keypoint: pixel (18, 24) of a 160x128 image, normalized; the unlabeled one stays zero
    torch.testing.assert_close(targets["keypoints"][0, 0], torch.tensor([18 / 160, 24 / 128, 2.0]))
    assert targets["keypoints"][0, 16].tolist() == [0, 0, 0]


def test_crowd_rle_mask_is_resized(coco):
    path = coco / "annotations" / "instances_val2017.json"
    data = json.loads(path.read_text())
    crowd = data["annotations"][2]
    crowd["iscrowd"] = 1
    # column-major runs: left half of the image
    crowd["segmentation"] = {"size": [128, 160], "counts": [0, 128 * 80, 128 * 80]}
    path.write_text(json.dumps(data))
    _, targets, _ = build_dataset(str(coco), "val", 64, ("det", "seg"))[0]
    assert targets["iscrowd"].tolist() == [False, True]
    assert targets["masks"][1][:, :8].all() and not targets["masks"][1][:, 8:].any()


def test_multitask_options_are_validated(coco):
    with pytest.raises(ValueError, match="yolo_transform"):
        COCOLikeDetectionDataset(str(coco), include_masks=True, yolo_transform=lambda i, t: (i, t))
    with pytest.raises(ValueError, match="mask_size"):
        COCOLikeDetectionDataset(str(coco), mode=Mode.DETR, include_masks=True, mask_size=32)
    with pytest.raises(ValueError, match="det"):
        MultiTaskYOLO(tasks=("seg",))


def test_detector_initialization_is_independent_of_the_tasks():
    states = []
    for build in (
        lambda: YOLOv8(num_classes=2),
        lambda: MultiTaskYOLO(2, tasks=("det",)),
        lambda: MultiTaskYOLO(2, tasks=ALL_TASKS),
    ):
        torch.manual_seed(0)
        states.append(build().state_dict())
    assert states[0].keys() == states[1].keys()
    for name, value in states[0].items():
        torch.testing.assert_close(states[1][name], value)
        torch.testing.assert_close(states[2][name], value)


def test_det_loss_is_unchanged_and_every_head_gets_gradients(coco):
    dataset = build_dataset(str(coco), "train", 128, ALL_TASKS)
    images, targets, _ = collate_multitask([dataset[0], dataset[1]])
    torch.manual_seed(0)
    model = MultiTaskYOLO(2, tasks=ALL_TASKS).eval()
    outputs = model(images.float() / 255)
    assert outputs["proto"].shape == (2, 32, 32, 32)
    losses = multitask_loss(outputs, targets, 2, ALL_TASKS)
    alone = multitask_loss(outputs, {"boxes": targets["boxes"]}, 2, ("det",))
    torch.testing.assert_close(losses["det"], alone["det"])
    assert all(torch.isfinite(v) and v > 0 for v in losses.values())
    sum(losses.values()).backward()
    for group in model.task_parameters():
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in group)


@pytest.mark.parametrize("boxes", [torch.zeros(0, 6), torch.tensor([[0, 0.5, 0.5, 0.5, 0.5, 1.0]])])
def test_loss_without_instances_or_without_persons(boxes):
    model = MultiTaskYOLO(2, tasks=ALL_TASKS)
    outputs = model(torch.rand(2, 3, 64, 64))
    count = len(boxes)
    targets = {
        "boxes": boxes,
        "iscrowd": torch.zeros(count, dtype=torch.bool),
        "masks": torch.zeros(count, 16, 16, dtype=torch.uint8),
        "keypoints": torch.zeros(count, 17, 3),
    }
    losses = multitask_loss(outputs, targets, 2, ALL_TASKS)
    assert losses["mask"] == 0 and losses["kpt"] == 0 and losses["kpt_vis"] == 0
    sum(losses.values()).backward()


def test_keypoint_decoding_is_relative_to_the_cell():
    xy = decode_keypoint_scale(torch.zeros(1, 51, 2, 4))
    assert xy.shape == (1, 2, 4, 17, 3)
    torch.testing.assert_close(xy[0, 1, 2, 0, :2], torch.tensor([2.5 / 4, 1.5 / 2]))


@pytest.mark.parametrize("tasks", [("det",), ALL_TASKS])
def test_train_evaluate_resume(coco, tmp_path, tasks):
    cfg = YOLOMultiTaskConfig(
        data_root=str(coco),
        tasks=" ".join(tasks),
        image_size=64,
        batch_size=2,
        epochs=1,
        num_workers=0,
        eval_ap_interval=1,
        output_dir=str(tmp_path / "run"),
    )
    train(cfg)
    cfg.epochs, cfg.resume = 2, True
    train(cfg)
    report = json.loads((tmp_path / "run" / "training_report.json").read_text())
    assert [e["epoch"] for e in report["epochs"]] == [1, 2]
    validation = report["epochs"][-1]["validation"]
    assert ("segm" in validation) == ("seg" in tasks) and ("keypoints" in validation) == ("pose" in tasks)
    cfg.resume = False
    with pytest.raises(FileExistsError):
        train(cfg)


def test_flags_and_yaml_configure_the_run(tmp_path):
    path = tmp_path / "run.yaml"
    argv = ["--path-config", str(path), "--tasks", "det,seg", "--no-amp", "--epochs", "3", "--output-dir", "x"]
    cfg = parse_config_args(argparse.ArgumentParser(), YOLOMultiTaskConfig, path, argv=argv)
    assert (cfg.tasks, cfg.amp, cfg.epochs, cfg.output_dir, cfg.batch_size) == ("det,seg", False, 3, "x", 32)
    path.write_text("epochs: 7\nbatch_size: 4\n")  # the file is the base, flags win
    cfg = parse_config_args(
        argparse.ArgumentParser(), YOLOMultiTaskConfig, path, argv=["--path-config", str(path), "--epochs", "2"]
    )
    assert (cfg.epochs, cfg.batch_size, cfg.amp) == (2, 4, True)
