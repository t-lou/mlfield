import pickle
import random

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms

from components.augmentation.dino import DINOTransform, dino_collate_fn
from components.augmentation.image_transforms import center_crop_transform, random_crop_transform
from components.self_supervised.dino_defs import DINOConfig


@pytest.mark.parametrize("normalize", [False, True])
def test_center_crop_matches_previous_pipeline(normalize):
    image = Image.fromarray(np.random.default_rng(1).integers(0, 256, (39, 61, 3), dtype=np.uint8))
    ops = [transforms.Resize(24), transforms.CenterCrop(24), transforms.ToTensor()]
    if normalize:
        ops.append(transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))
    torch.testing.assert_close(center_crop_transform(24, normalize)(image), transforms.Compose(ops)(image))


@pytest.mark.parametrize(
    ("scale", "interpolation"),
    [((0.2, 1.0), transforms.InterpolationMode.BILINEAR), ((0.08, 1.0), transforms.InterpolationMode.BICUBIC)],
)
def test_random_crop_matches_previous_pipeline(scale, interpolation):
    image = Image.fromarray(np.random.default_rng(2).integers(0, 256, (39, 61, 3), dtype=np.uint8))
    previous = transforms.Compose(
        [
            transforms.RandomResizedCrop(24, scale=scale, interpolation=interpolation),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    torch.manual_seed(7)
    expected = previous(image)
    torch.manual_seed(7)
    actual = random_crop_transform(24, scale, interpolation)(image)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("dino_augmentations", [False, True])
def test_dino_multicrop_pickling_and_legacy_import(dino_augmentations):
    from components.self_supervised.dino_transform import DINOTransform as LegacyDINOTransform

    assert LegacyDINOTransform is DINOTransform
    config = DINOConfig(
        teacher_base_res=32, student_base_res=16, num_teachers=2, num_students=2, dino_augmentations=dino_augmentations
    )
    transform = pickle.loads(pickle.dumps(DINOTransform(config)))
    image = Image.fromarray(np.random.default_rng(3).integers(0, 256, (48, 64, 3), dtype=np.uint8))
    crops = transform(image)
    assert [crop.shape for crop in crops] == [(3, 32, 32), (3, 32, 32), (3, 16, 16), (3, 16, 16)]
    assert [crop.shape for crop in dino_collate_fn([crops, crops])] == [
        (2, 3, 32, 32),
        (2, 3, 32, 32),
        (2, 3, 16, 16),
        (2, 3, 16, 16),
    ]


def test_experiment_pipelines_use_shared_recipes(tmp_path):
    from experiments.image_jepa.i_jepa import _build_transform
    from experiments.image_mae.mae import _make_image_transform
    from experiments.unlabeled_distillation.config import DistillationConfig
    from experiments.unlabeled_distillation.data import build_datasets
    from experiments.unlabeled_distillation.distill import build_distillation_datasets
    from experiments.unlabeled_distillation.distill_yolo import YOLODistillationConfig

    image = Image.fromarray(np.random.default_rng(4).integers(0, 256, (39, 61, 3), dtype=np.uint8))
    image.save(tmp_path / "image.png")
    torch.testing.assert_close(_build_transform(24)(image), _make_image_transform(24, "classification")(image))

    vit_config = DistillationConfig(
        data_dirs=[str(tmp_path)], image_size=24, batch_size=1, num_workers=0, val_images=0, patch_weight=0.0
    )
    yolo_config = YOLODistillationConfig(
        data_dirs=[str(tmp_path)], image_size=24, batch_size=1, num_workers=0, val_images=0
    )
    vit_set, _ = build_distillation_datasets(vit_config)
    yolo_set, _ = build_datasets(yolo_config)
    torch.manual_seed(10)
    random.seed(10)
    first = vit_set[0]
    torch.manual_seed(10)
    random.seed(10)
    second = yolo_set[0]
    torch.testing.assert_close(first, second)
