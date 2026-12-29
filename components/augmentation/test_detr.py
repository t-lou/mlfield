import json

import pytest
import torch
from PIL import Image
from torchvision.transforms import v2

from components.augmentation.detr import DETRTrainingAugmentation
from components.detection.detr import _create_detection_loaders


@pytest.mark.parametrize("dtype", [torch.float32, torch.uint8])
def test_crop_flip_align_pixels_boxes_and_filter_metadata(dtype):
    augmentation = DETRTrainingAugmentation(8)
    augmentation.transform.noise_prob = 0
    augmentation.transform.transform = v2.Compose(
        [
            v2.CenterCrop(8),
            v2.RandomHorizontalFlip(p=1),
            v2.SanitizeBoundingBoxes(),
        ]
    )
    image = torch.zeros(3, 16, 16, dtype=dtype)
    image[:, 6:10, 5:7] = 255 if dtype == torch.uint8 else 1
    target = {
        "boxes": torch.tensor([[0.0, 0, 2, 2], [5.0, 6, 2, 4]]),
        "labels": torch.tensor([4, 9]),
        "iscrowd": torch.tensor([0, 1]),
        "area": torch.tensor([4.0, 8.0]),
        "image_id": torch.tensor([123]),
    }
    augmented, actual = augmentation(image, target)
    assert augmented.dtype == dtype and augmented.shape == (3, 8, 8)
    torch.testing.assert_close(actual["boxes"], torch.tensor([[5.0, 2, 2, 4]]))
    torch.testing.assert_close(actual["labels"], torch.tensor([9]))
    torch.testing.assert_close(actual["iscrowd"], torch.tensor([1]))
    torch.testing.assert_close(actual["area"], torch.tensor([8.0]))
    assert actual["image_id"].item() == 123
    pixels = torch.nonzero(augmented[0])
    assert pixels.amin(0).tolist() == [2, 5]
    assert pixels.amax(0).tolist() == [5, 6]
    assert target["boxes"].shape == (2, 4)


@pytest.mark.parametrize("empty", [False, True])
def test_clipping_recomputes_area_and_handles_empty_targets(empty):
    augmentation = DETRTrainingAugmentation(8)
    augmentation.transform.noise_prob = 0
    augmentation.transform.transform = v2.Compose([v2.CenterCrop(8), v2.SanitizeBoundingBoxes()])
    target = {
        "boxes": torch.empty(0, 4) if empty else torch.tensor([[2.0, 2, 4, 4]]),
        "labels": torch.empty(0, dtype=torch.long) if empty else torch.tensor([7]),
        "iscrowd": torch.empty(0, dtype=torch.long) if empty else torch.tensor([0]),
        "area": torch.empty(0) if empty else torch.tensor([16.0]),
        "image_id": torch.tensor([1]),
    }
    _, actual = augmentation(torch.zeros(3, 16, 16), target)
    if empty:
        assert actual["boxes"].shape == (0, 4)
        assert actual["labels"].shape == actual["iscrowd"].shape == actual["area"].shape == (0,)
    else:
        torch.testing.assert_close(actual["boxes"], torch.tensor([[0.0, 0, 2, 2]]))
        torch.testing.assert_close(actual["area"], torch.tensor([4.0]))


def test_detection_loaders_augment_only_training_before_normalization(tmp_path):
    (tmp_path / "annotations").mkdir()
    for split in ("train", "val"):
        (tmp_path / f"{split}2017").mkdir()
        Image.new("RGB", (64, 32), color=(60, 120, 180)).save(tmp_path / f"{split}2017/image.png")
        (tmp_path / "annotations" / f"instances_{split}2017.json").write_text(
            json.dumps(
                {
                    "images": [{"id": 1, "file_name": "image.png", "width": 64, "height": 32}],
                    "categories": [{"id": 17, "name": "object"}],
                    "annotations": [
                        {
                            "id": 1,
                            "image_id": 1,
                            "category_id": 17,
                            "bbox": [8, 8, 16, 8],
                            "area": 128,
                            "iscrowd": 0,
                        }
                    ],
                }
            )
        )
    baseline, baseline_val = _create_detection_loaders(str(tmp_path), 1, 0, 42, 32)
    augmented, validation = _create_detection_loaders(str(tmp_path), 1, 0, 42, 32, augment=True)
    assert baseline.dataset.detr_transform is None and validation.dataset.detr_transform is None
    transform = augmented.dataset.detr_transform
    transform.transform.noise_prob = 0
    transform.transform.transform = v2.Compose(
        [
            v2.RandomHorizontalFlip(p=1),
            v2.ColorJitter(brightness=(0.5, 0.5)),
            v2.SanitizeBoundingBoxes(),
        ]
    )
    val_images, val_targets, _ = next(iter(validation))
    original_images, original_targets, _ = next(iter(baseline_val))
    torch.testing.assert_close(val_images, original_images)
    torch.testing.assert_close(val_targets[0]["boxes"], original_targets[0]["boxes"])
    images, targets, _ = next(iter(augmented))
    torch.testing.assert_close(targets[0]["boxes"], torch.tensor([[20.0, 8, 8, 8]]))
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    torch.testing.assert_close(images * std + mean, (original_images * std + mean) * 0.5)
    assert targets[0]["labels"].dtype == torch.long


@pytest.mark.parametrize("frozen_dino", [False, True])
def test_augmented_detector_training_with_real_loaders_and_coco_evaluation(tmp_path, monkeypatch, frozen_dino):
    from experiments.supervised_baselines.detr.detr import train
    from experiments.supervised_baselines.detr.detr_dino import main as frozen_main

    (tmp_path / "annotations").mkdir()
    for split in ("train", "val"):
        (tmp_path / f"{split}2017").mkdir()
        Image.new("RGB", (48, 24), color=(60, 120, 180)).save(tmp_path / f"{split}2017/image.png")
        (tmp_path / "annotations" / f"instances_{split}2017.json").write_text(
            json.dumps(
                {
                    "info": {},
                    "images": [{"id": 1, "file_name": "image.png", "width": 48, "height": 24}],
                    "categories": [{"id": index, "name": str(index)} for index in range(1, 81)],
                    "annotations": [
                        {
                            "id": 1,
                            "image_id": 1,
                            "category_id": 17,
                            "bbox": [8, 4, 24, 16],
                            "area": 384,
                            "iscrowd": 0,
                        }
                    ],
                }
            )
        )
    save_dir = tmp_path / "run"
    if frozen_dino:

        class Backbone(torch.nn.Module):
            feature_dim = 3
            input_size = 32
            model_name = "test-backbone"

            def extract_features(self, images):
                assert not self.training and not torch.is_grad_enabled()
                return torch.nn.functional.adaptive_avg_pool2d(images, (2, 2)), 3, 16

        monkeypatch.setattr("experiments.supervised_baselines.detr.detr_dino.get_device", lambda: torch.device("cpu"))
        monkeypatch.setattr(
            "experiments.supervised_baselines.detr.detr_dino._load_teacher_model",
            lambda *args, **kwargs: Backbone().eval(),
        )
        monkeypatch.setattr(
            "sys.argv",
            [
                "detr_dino",
                "--data-root",
                str(tmp_path),
                "--output-dir",
                str(save_dir),
                "--path-config",
                str(tmp_path / "run.yaml"),
                "--image-size",
                "32",
                "--num-workers",
                "0",
                "--batch-size",
                "1",
                "--epochs",
                "1",
                "--no-amp",
                "--augment",
            ],
        )
        frozen_main()
    else:
        monkeypatch.setattr("experiments.supervised_baselines.detr.detr.get_device", lambda: torch.device("cpu"))
        train(
            data_root=str(tmp_path),
            save_dir=str(save_dir),
            image_size=32,
            num_workers=0,
            batch_size=1,
            epochs=1,
            use_amp=False,
            augment=True,
        )
    checkpoint = torch.load(save_dir / "epoch_001.pth", weights_only=True)
    assert checkpoint["augmentation"] is True
    assert checkpoint["training_recipe"] == "improved"
    assert 0 <= checkpoint["val_ap"] <= checkpoint["val_ap50"] <= 1
    assert checkpoint["val_diagnostics"]["matched_count"] == 1
    assert torch.isfinite(torch.tensor(checkpoint["train_loss"]))
