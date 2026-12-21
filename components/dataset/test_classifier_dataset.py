import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from components.dataset import classifier_dataset
from components.dataset.cached_image_batches import (
    CachedImageBatches,
    cache_uint8_images,
    random_resized_crop_flip,
    resize_center_crop,
)
from components.dataset.classifier_dataset import ClassFolder, make_classifier_datasets
from PIL import Image
from torchvision.transforms import v2


def _write(path, color=(10, 20, 30), size=(8, 8), mode="RGB"):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new(mode, size, color=color).save(path)


def _split_tree(root, splits=("train", "val"), classes=("a", "b"), per_class=2, size=(8, 8)):
    for split in splits:
        for i, name in enumerate(classes):
            for j in range(per_class):
                _write(root / split / name / f"{j}.png", color=(40 * i, 90, 10 * j), size=size)


# --- discovery and junk handling --------------------------------------------------------------------------


def test_macos_and_notebook_leftovers_are_not_classes_or_images(tmp_path):
    root = tmp_path / "cifar10"
    _split_tree(root, splits=("train", "test"))
    for split in ("train", "test"):
        (root / split / ".ipynb_checkpoints").mkdir()
        (root / split / "__MACOSX" / "a").mkdir(parents=True)
        _write(root / split / "__MACOSX" / "a" / "x.png")
        (root / split / "a" / "._0.png").write_bytes(b"\x00\x05\x16\x07 AppleDouble, not an image")
        (root / split / "a" / ".DS_Store").write_bytes(b"x")
    train, evaluation = make_classifier_datasets(tmp_path)
    assert train.classes == evaluation.classes == ["a", "b"]
    assert len(train) == len(evaluation) == 4
    assert all(not os.path.basename(path).startswith(".") for path, _ in train.samples)
    for image, _ in (train[i] for i in range(len(train))):  # every sample can be decoded
        assert image.size == (8, 8)


def test_a_class_called_train_is_not_mistaken_for_a_split(tmp_path):
    """CIFAR-100 has a class named ``train`` (and ``tractor``, ...)."""
    root = tmp_path / "cifar-100-dataset-original"
    _split_tree(root, splits=("train", "test"), classes=("tractor", "train"))
    train, evaluation = make_classifier_datasets(root)
    assert train.classes == ["tractor", "train"] and train.root == root / "train"
    assert evaluation.root == root / "test"


def test_split_search_rules(tmp_path):
    _split_tree(tmp_path / "plain", splits=("train", "val", "test"))
    assert make_classifier_datasets(tmp_path / "plain")[1].root == tmp_path / "plain" / "val"  # val before test
    _split_tree(tmp_path / "x" / "one")
    _split_tree(tmp_path / "x" / "two")
    with pytest.raises(ValueError, match="Multiple"):
        make_classifier_datasets(tmp_path / "x")
    _split_tree(tmp_path / "y" / "outer")
    _split_tree(tmp_path / "y" / "outer" / "deeper" / "inner")  # the shallowest split wins, as before
    assert make_classifier_datasets(tmp_path / "y")[0].root == tmp_path / "y" / "outer" / "train"
    (tmp_path / "empty" / "train").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="No train"):
        make_classifier_datasets(tmp_path / "empty")
    with pytest.raises(FileNotFoundError):
        make_classifier_datasets(tmp_path / "missing")


def test_split_search_reads_folders_only_and_not_inside_splits(tmp_path, monkeypatch):
    root = tmp_path / "versions" / "2" / "data"
    _split_tree(root, per_class=3)
    listed = []
    real = os.scandir

    def spy(path):
        listed.append(str(path))
        return real(path)

    monkeypatch.setattr(classifier_dataset.os, "scandir", spy)
    classifier_dataset._find_split_directories(tmp_path)
    assert not any(p.endswith(("/a", "/b", "/train", "/val")) for p in listed)  # splits and classes stay unread
    assert len(listed) <= 4  # root, versions, 2, data


# --- the decoded cache ------------------------------------------------------------------------------------


def test_cache_decodes_to_the_same_pixels_as_pil(tmp_path):
    root = tmp_path / "d"
    _split_tree(root, per_class=3)
    _write(root / "train" / "a" / "gray.png", color=7, mode="L")  # converted to RGB like the PIL pipeline does
    train = ClassFolder(root / "train")
    (images, labels), reason = cache_uint8_images(train.samples, max_bytes=10**6, threads=2)
    assert reason == "" and images.shape == (len(train), 3, 8, 8) and images.dtype == torch.uint8
    for i, (path, label) in enumerate(train.samples):
        expected = np.asarray(Image.open(path).convert("RGB")).transpose(2, 0, 1)
        assert np.array_equal(images[i].numpy(), expected) and labels[i] == label


def test_cache_declines_mixed_sizes_and_big_datasets_without_decoding(tmp_path, monkeypatch):
    root = tmp_path / "d"
    _split_tree(root, splits=("train",), per_class=2)
    _write(root / "train" / "a" / "big.png", size=(9, 8))
    samples = ClassFolder(root / "train").samples
    decoded = []
    monkeypatch.setattr(Image.Image, "convert", lambda self, *a: decoded.append(1))
    result, reason = cache_uint8_images(samples, 10**6)
    assert result is None and "sizes" in reason and not decoded
    result, reason = cache_uint8_images([s for s in samples if "big" not in s[0]], max_bytes=100)
    assert result is None and "budget" in reason and not decoded
    assert cache_uint8_images([], 10)[0] is None


# --- batched augmentation ---------------------------------------------------------------------------------


def test_full_crop_is_the_image_or_its_mirror_and_enlarging_matches_bilinear():
    torch.manual_seed(0)
    images = torch.randint(0, 256, (64, 3, 8, 8), dtype=torch.uint8)
    out = random_resized_crop_flip(images, 8, scale=(1, 1), ratio=(1, 1), generator=torch.Generator().manual_seed(1))
    same = (out == images).flatten(1).all(1)
    mirrored = (out == images.flip(3)).flatten(1).all(1)
    assert (same | mirrored).all() and 15 < int(mirrored.sum()) < 49  # about half are flipped
    big = random_resized_crop_flip(images, 16, scale=(1, 1), ratio=(1, 1), generator=torch.Generator().manual_seed(1))
    reference = F.interpolate(images.float(), size=16, mode="bilinear", align_corners=False).round().to(torch.uint8)
    close = ((big.float() - reference.float()).abs() <= 1) | ((big.float() - reference.flip(3).float()).abs() <= 1)
    assert close.flatten(1).all(1).all()


def test_shrinking_averages_two_by_two_blocks():
    images = torch.randint(0, 256, (8, 3, 8, 8), dtype=torch.uint8)
    out = random_resized_crop_flip(images, 4, scale=(1, 1), ratio=(1, 1), generator=torch.Generator().manual_seed(2))
    pooled = F.avg_pool2d(images.float(), 2).round().to(torch.uint8)
    ok = ((out.float() - pooled.float()).abs() <= 1) | ((out.float() - pooled.flip(3).float()).abs() <= 1)
    assert ok.flatten(1).all(1).all()


def test_random_crops_stay_inside_the_image_and_vary():
    """A constant image stays constant whatever the crop (no border values are invented), crops differ."""
    flat = torch.full((32, 3, 12, 20), 77, dtype=torch.uint8)
    out = random_resized_crop_flip(flat, 16, generator=torch.Generator().manual_seed(3))
    assert (out == 77).all() and out.shape == (32, 3, 16, 16)
    ramp = torch.arange(20, dtype=torch.float32).expand(1, 3, 12, 20).repeat(32, 1, 1, 1).to(torch.uint8)
    out = random_resized_crop_flip(ramp, 16, generator=torch.Generator().manual_seed(3))
    assert out.flatten(1).float().std(0).max() > 0 and out.min() >= 0 and out.max() <= 19
    again = random_resized_crop_flip(ramp, 16, generator=torch.Generator().manual_seed(3))
    assert torch.equal(out, again)  # reproducible with the generator


def test_evaluation_resize_matches_the_pil_pipeline():
    torch.manual_seed(0)
    smooth = F.interpolate(torch.rand(6, 3, 6, 9) * 255, size=(48, 72), mode="bilinear").to(torch.uint8)
    ours = resize_center_crop(smooth, 32)
    expected = torch.stack([v2.CenterCrop(32)(v2.Resize(int(32 / 0.875), antialias=True)(image)) for image in smooth])
    assert ours.shape == expected.shape
    assert (ours.float() - expected.float()).abs().mean() < 0.6 and (ours.float() - expected.float()).abs().max() <= 3


# --- the batch iterator -----------------------------------------------------------------------------------


def _labelled_images(n=10, size=8):
    labels = torch.arange(n) % 3
    images = (labels * 80).view(-1, 1, 1, 1).expand(n, 3, size, size).to(torch.uint8).contiguous()
    return images, labels


def test_batches_pair_images_with_labels_and_reshuffle_reproducibly():
    images, labels = _labelled_images()
    make = lambda seed: CachedImageBatches(images, labels, 4, 8, train=True, seed=seed, scale=(1, 1))  # noqa: E731
    loader = make(5)
    assert len(loader) == 2  # drop_last for training
    epochs = [[y.tolist() for _, y in loader] for _ in range(2)]
    assert epochs[0] != epochs[1]  # a new order each epoch
    assert [y.tolist() for _, y in make(5)] == epochs[0]  # same seed, same first epoch
    for x, y in make(1):
        assert x.dtype == torch.uint8 and x.shape == (4, 3, 8, 8)
        assert torch.equal(x[:, 0, 0, 0].long(), y * 80)  # the pixels still belong to their label
    evaluation = CachedImageBatches(images, labels, 4, 8, train=False)
    assert len(evaluation) == 3 and [len(y) for _, y in evaluation] == [4, 4, 2]  # nothing dropped
    assert [y.tolist() for _, y in evaluation] == [y.tolist() for _, y in evaluation]  # fixed order
    assert torch.cat([y for _, y in evaluation]).tolist() == labels.tolist()
