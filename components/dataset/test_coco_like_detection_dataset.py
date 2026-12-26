import json
import pickle

import numpy as np
import pytest
import torch
from components.augmentation.detr import DETRTrainingAugmentation
from components.dataset.coco_like_detection_dataset import COCOLikeDetectionDataset, Mode
from PIL import Image
from pycocotools import mask as mask_utils


@pytest.fixture
def coco_root(tmp_path):
    (tmp_path / "annotations").mkdir()
    (tmp_path / "train2017").mkdir()
    images = [{"id": i, "file_name": f"{i}.png", "width": 8, "height": 4} for i in (1, 2)]
    for image in images:
        Image.new("RGB", (8, 4), color=(30, 60, 90)).save(tmp_path / "train2017" / image["file_name"])
    binary = np.zeros((4, 8), dtype=np.uint8)
    binary[1:3, 4:6] = 1
    compressed = mask_utils.encode(np.asfortranarray(binary))
    compressed["counts"] = compressed["counts"].decode("ascii")
    # The same mask, encoded as uncompressed COCO RLE.
    uncompressed = {"size": [4, 8], "counts": [17, 2, 2, 2, 9]}
    annotations = [
        {"id": 30, "category_id": 17, "bbox": [4, 1, 2, 2], "segmentation": compressed, "iscrowd": 1},
        {"id": 10, "category_id": 1, "bbox": [1, 1, 2, 2], "segmentation": [[1, 1, 3, 1, 3, 3, 1, 3]]},
        {"id": 20, "category_id": 1, "bbox": [4, 1, 2, 2], "segmentation": uncompressed},
    ]
    for annotation in annotations:
        annotation.update(image_id=1, area=4)
    categories = [{"id": 1, "name": "person"}, {"id": 17, "name": "cat"}]
    (tmp_path / "annotations/instances_train2017.json").write_text(
        json.dumps({"images": images, "categories": categories, "annotations": annotations})
    )
    poses = []
    for annotation_id, point in [(20, [5, 2, 1]), (10, [2, 1, 2])]:
        poses.append(
            {
                "id": annotation_id,
                "image_id": 1,
                "category_id": 1,
                "bbox": [0, 0, 1, 1],
                "keypoints": point + [7, 3, 0] + [0, 0, 0] * 15,
                "num_keypoints": 1,
            }
        )
    (tmp_path / "annotations/person_keypoints_train2017.json").write_text(
        json.dumps({"images": images[::-1], "categories": categories[:1], "annotations": poses})
    )
    return tmp_path


@pytest.mark.parametrize("image_size", [None, 8])
def test_multitask_alignment_resize_and_raw_annotations(coco_root, image_size):
    dataset = COCOLikeDetectionDataset(
        str(coco_root),
        mode=Mode.DETR,
        image_size=image_size,
        include_masks=True,
        include_keypoints=True,
        return_uint8=True,
    )
    image, target, image_id = dataset[0]
    height = 4 if image_size is None else 8
    assert image.shape == (3, height, 8) and image_id == 1
    assert target["masks"].dtype == torch.uint8 and target["masks"].shape == (3, height, 8)
    expected = torch.zeros(3, 4, 8, dtype=torch.uint8)
    expected[0, 1:3, 4:6] = expected[2, 1:3, 4:6] = 1
    expected[1, 1:3, 1:3] = 1
    torch.testing.assert_close(target["masks"], expected if image_size is None else expected.repeat_interleave(2, 1))
    assert target["labels"].tolist() == [1, 0, 0]
    assert target["iscrowd"].tolist() == [1, 0, 0]
    assert target["num_keypoints"].tolist() == [0, 1, 1]
    assert target["keypoints"].dtype == torch.float32 and target["keypoints"].shape == (3, 17, 3)
    scale_y = 1 if image_size is None else 2
    torch.testing.assert_close(target["keypoints"][1, 0], torch.tensor([2.0, float(scale_y), 2.0]))
    torch.testing.assert_close(target["keypoints"][2, 0], torch.tensor([5.0, 2.0 * scale_y, 1.0]))
    assert not target["keypoints"][:, 1:].any()
    assert not target["keypoints"][0].any()
    torch.testing.assert_close(target["boxes"][1], torch.tensor([1.0, float(scale_y), 2.0, 2.0 * scale_y]))
    raw = dataset.get_annotations(0)
    np.testing.assert_array_equal(raw["masks"], expected.numpy())
    np.testing.assert_array_equal(raw["keypoints"][1, 0], [2, 1, 2])
    _, empty, _ = dataset[1]
    assert empty["masks"].shape == (0, height, 8)
    assert empty["keypoints"].shape == (0, 17, 3)
    assert empty["num_keypoints"].shape == (0,)


def test_optional_indexes_cache_roundtrip_and_detection_compatibility(coco_root, monkeypatch):
    plain = COCOLikeDetectionDataset(str(coco_root), mode=Mode.DETR, image_size=8)
    multitask = COCOLikeDetectionDataset(
        str(coco_root),
        mode=Mode.DETR,
        image_size=8,
        include_masks=True,
        include_keypoints=True,
    )
    _, plain_target, _ = plain[0]
    _, multitask_target, _ = multitask[0]
    for key in plain_target:
        torch.testing.assert_close(plain_target[key], multitask_target[key])
    assert "masks" not in plain_target and "keypoints" not in plain_target
    yolo = COCOLikeDetectionDataset(str(coco_root), image_size=8)
    assert yolo[0][1].shape == (2, 5)  # the crowd region is not a box target
    assert not hasattr(plain, "_segmentation_data") and not hasattr(plain, "_ann_keypoints")
    monkeypatch.setattr(
        "components.dataset.coco_like_detection_dataset._build_index",
        lambda *args, **kwargs: pytest.fail("Should load cached arrays"),
    )
    cached = COCOLikeDetectionDataset(
        str(coco_root),
        mode=Mode.DETR,
        image_size=8,
        include_masks=True,
        include_keypoints=True,
    )
    restored = pickle.loads(pickle.dumps(cached))
    for key in multitask_target:
        torch.testing.assert_close(restored[0][1][key], multitask_target[key])
    assert all(array.dtype != object for array in vars(restored).values() if isinstance(array, np.ndarray))


@pytest.mark.parametrize("option", ["include_masks", "include_keypoints"])
def test_multitask_requires_joint_transform(coco_root, option):
    with pytest.raises(ValueError, match="only transforms boxes"):
        COCOLikeDetectionDataset(str(coco_root), image_size=8, yolo_transform=lambda i, t: (i, t), **{option: True})
    dataset = COCOLikeDetectionDataset(
        str(coco_root),
        mode=Mode.DETR,
        image_size=8,
        detr_transform=DETRTrainingAugmentation(8),
        **{option: True},
    )
    with pytest.raises(ValueError, match="multi-task-aware"):
        dataset[0]


def test_multitask_targets_reach_custom_transform_before_normalization(coco_root):
    def transform(image, target):
        assert image.dtype == torch.float32 and image.max() <= 1
        assert target["masks"].shape == (3, 8, 8)
        assert target["keypoints"][1, 0].tolist() == [2, 2, 2]
        return image, {key: value[1:] if key != "image_id" else value for key, value in target.items()}

    dataset = COCOLikeDetectionDataset(
        str(coco_root),
        mode=Mode.DETR,
        image_size=8,
        include_masks=True,
        include_keypoints=True,
        detr_transform=transform,
    )
    _, target, _ = dataset[0]
    assert len(target["boxes"]) == len(target["masks"]) == len(target["keypoints"]) == 2


@pytest.mark.parametrize("problem", ["missing_file", "unknown_id", "duplicate_id", "wrong_image", "wrong_category"])
def test_invalid_pose_join_fails_explicitly(coco_root, problem):
    path = coco_root / "annotations/person_keypoints_train2017.json"
    if problem == "missing_file":
        path.unlink()
        error = FileNotFoundError
    else:
        data = json.loads(path.read_text())
        annotation = data["annotations"][0]
        if problem == "unknown_id":
            annotation["id"] = 999
        elif problem == "duplicate_id":
            data["annotations"].append(annotation.copy())
        elif problem == "wrong_image":
            annotation["image_id"] = 2
        else:
            data["categories"].append({"id": 17, "name": "cat"})
            annotation["category_id"] = 17
        path.write_text(json.dumps(data))
        error = ValueError
    with pytest.raises(error):
        COCOLikeDetectionDataset(str(coco_root), mode=Mode.DETR, include_keypoints=True)


@pytest.mark.parametrize("missing", [False, True])
def test_empty_segmentation_is_zero_but_missing_segmentation_is_an_error(coco_root, missing):
    path = coco_root / "annotations/instances_train2017.json"
    data = json.loads(path.read_text())
    if missing:
        del data["annotations"][0]["segmentation"]
    else:
        data["annotations"][0]["segmentation"] = []
    path.write_text(json.dumps(data))
    if missing:
        with pytest.raises(KeyError, match="segmentation"):
            COCOLikeDetectionDataset(str(coco_root), mode=Mode.DETR, include_masks=True)
    else:
        dataset = COCOLikeDetectionDataset(str(coco_root), mode=Mode.DETR, image_size=8, include_masks=True)
        assert not dataset[0][1]["masks"][0].any()


def test_empty_pose_file_produces_zero_supervision(coco_root):
    path = coco_root / "annotations/person_keypoints_train2017.json"
    data = json.loads(path.read_text())
    data["annotations"] = []
    path.write_text(json.dumps(data))
    dataset = COCOLikeDetectionDataset(str(coco_root), mode=Mode.DETR, include_keypoints=True)
    target = dataset[0][1]
    assert target["keypoints"].shape == (3, 17, 3)
    assert not target["keypoints"].any() and not target["num_keypoints"].any()
