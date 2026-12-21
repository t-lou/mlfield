from dataclasses import asdict

import pytest
import torch
import torch.nn as nn
from components.dataset.classifier_dataset import make_classifier_datasets
from experiments.supervised_baselines.classifier import classifier
from experiments.supervised_baselines.classifier.classifier_model import (
    ClassifierConfig,
    _replace_last_linear,
    build_classifier,
    load_classifier,
    preprocess,
)
from experiments.supervised_baselines.training_utils import epoch_checkpoint_path, latest_epoch_checkpoint
from PIL import Image

SIZE = 32
CLASSES = ("cat", "dog", "fox")


def _make_folder_dataset(root, per_class: int = 4) -> None:
    """Three classes, each with a distinct color, in train/ and val/ (class folders in the same order)."""
    colors = {"cat": (220, 30, 30), "dog": (30, 220, 30), "fox": (30, 30, 220)}
    for split in ("train", "val"):
        for name in CLASSES:
            (root / split / name).mkdir(parents=True)
            for i in range(per_class):
                Image.new("RGB", (48, 40), color=colors[name]).save(root / split / name / f"{i}.png")


def test_config_validation():
    with pytest.raises(ValueError, match="unknown arch"):
        ClassifierConfig(arch="not_a_model")
    with pytest.raises(ValueError, match="pretrained"):
        ClassifierConfig(arch="deit_tiny", pretrained=True)


def test_nested_train_test_folder_dataset(tmp_path):
    root = tmp_path / "versions" / "2" / "cifar10"
    for split in ("train", "test"):
        for name in ("cat", "dog"):
            directory = root / split / name
            directory.mkdir(parents=True)
            Image.new("RGB", (32, 32), color=(1, 2, 3)).save(directory / "image.png")

    train_dataset, eval_dataset = make_classifier_datasets(tmp_path)

    assert train_dataset.classes == ["cat", "dog"]
    assert eval_dataset.classes == train_dataset.classes
    assert len(train_dataset) == len(eval_dataset) == 2
    assert eval_dataset.root == root / "test"


def test_classifier_datasets_reject_mismatched_classes(tmp_path):
    for split, names in (("train", ("cat", "dog")), ("val", ("cat",))):
        for name in names:
            directory = tmp_path / split / name
            directory.mkdir(parents=True)
            Image.new("RGB", (32, 32)).save(directory / "image.png")

    with pytest.raises(ValueError, match="do not match"):
        make_classifier_datasets(tmp_path)


@pytest.mark.parametrize("arch", ["resnet18", "mobilenet_v3_small", "convnext_tiny", "deit_tiny"])
def test_every_family_maps_a_batch_to_logits(arch):
    model = build_classifier(ClassifierConfig(arch=arch, num_classes=7, image_size=SIZE)).eval()
    logits = model(preprocess(torch.randint(0, 256, (2, 3, SIZE, SIZE), dtype=torch.uint8)))
    assert logits.shape == (2, 7)


@pytest.mark.parametrize("arch", ["resnet18", "efficientnet_b0", "mobilenet_v3_small", "convnext_tiny"])
def test_last_linear_is_replaced_for_new_class_counts(arch):
    import torchvision

    model = torchvision.models.get_model(arch, weights=None)
    _replace_last_linear(model, 5)
    assert [m for m in model.modules() if isinstance(m, nn.Linear)][-1].out_features == 5
    assert model.eval()(torch.zeros(1, 3, 64, 64)).shape == (1, 5)


def test_preprocess_matches_imagenet_normalization():
    images = torch.full((1, 3, 2, 2), 255, dtype=torch.uint8)
    expected = torch.tensor([(1 - m) / s for m, s in zip((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    torch.testing.assert_close(preprocess(images)[0, :, 0, 0], expected)


def test_train_checkpoint_resume_and_load_as_teacher(tmp_path):
    data_root, save_dir = tmp_path / "data", tmp_path / "run"
    _make_folder_dataset(data_root)
    kwargs = dict(
        data_root=str(data_root),
        save_dir=str(save_dir),
        arch="resnet18",
        image_size=SIZE,
        batch_size=4,
        warmup_epochs=0,
        use_amp=False,
        num_workers=0,
        learning_rate=3e-3,
        seed=0,
        ema_decay=0.9,
        mixup_cutmix=True,
    )
    classifier.train(epochs=2, **kwargs)
    assert latest_epoch_checkpoint(save_dir) == (2, epoch_checkpoint_path(save_dir, 2))

    with pytest.raises(FileExistsError):
        classifier.train(epochs=2, **kwargs)

    classifier.train(epochs=3, resume=True, **kwargs)
    assert latest_epoch_checkpoint(save_dir)[0] == 3

    model, cfg = load_classifier(epoch_checkpoint_path(save_dir, 3))
    assert asdict(cfg) == asdict(ClassifierConfig(arch="resnet18", num_classes=3, image_size=SIZE))
    assert not model.training
    raw, _ = load_classifier(epoch_checkpoint_path(save_dir, 3), use_ema=False)
    assert any(not torch.equal(a, b) for a, b in zip(model.state_dict().values(), raw.state_dict().values()))


def test_training_separates_trivially_separable_classes(tmp_path):
    data_root = tmp_path / "data"
    _make_folder_dataset(data_root, per_class=8)
    save_dir = tmp_path / "run"
    classifier.train(
        str(data_root),
        str(save_dir),
        arch="resnet18",
        image_size=SIZE,
        epochs=24,
        batch_size=6,
        warmup_epochs=1,
        use_amp=False,
        num_workers=0,
        learning_rate=3e-3,
        weight_decay=0.0,
        label_smoothing=0.0,
        seed=0,
    )
    model, _ = load_classifier(epoch_checkpoint_path(save_dir, 24))
    _, val_loader, _ = classifier._create_loaders(data_root, 6, 0, 0, SIZE)
    assert classifier.evaluate(model, val_loader, torch.device("cpu"))["top1"] == 1.0


def test_evaluate_counts_top1_and_top5():
    class Fixed(nn.Module):
        def forward(self, x):
            return torch.tensor([[0.1, 0.9, 0.0], [0.9, 0.1, 0.0], [0.2, 0.3, 0.5]])

    loader = [(torch.zeros(3, 3, 4, 4, dtype=torch.uint8), torch.tensor([1, 1, 0]))]
    metrics = classifier.evaluate(Fixed(), loader, torch.device("cpu"))
    assert metrics["top1"] == pytest.approx(1 / 3)  # only the first sample is right
    assert metrics["top5"] == 1.0  # with three classes every label is within the top-k (k = 3)


def test_sgd_and_adamw_defaults_train_without_explicit_learning_rate(tmp_path):
    data_root = tmp_path / "data"
    _make_folder_dataset(data_root)
    for name in ("sgd", "adamw"):
        classifier.train(
            str(data_root),
            str(tmp_path / name),
            arch="resnet18",
            image_size=SIZE,
            epochs=1,
            batch_size=4,
            optimizer_name=name,
            warmup_epochs=0,
            use_amp=False,
            num_workers=0,
            seed=0,
        )
        assert latest_epoch_checkpoint(tmp_path / name)[0] == 1


def test_too_small_dataset_for_one_batch_is_reported(tmp_path):
    _make_folder_dataset(tmp_path / "data", per_class=1)
    with pytest.raises(ValueError, match="fewer training images"):
        classifier.train(
            str(tmp_path / "data"),
            str(tmp_path / "run"),
            arch="resnet18",
            image_size=SIZE,
            epochs=1,
            batch_size=8,
            use_amp=False,
            num_workers=0,
        )


def test_cached_and_worker_loaders_serve_the_same_dataset(tmp_path):
    _make_folder_dataset(tmp_path / "data", per_class=5)
    cached = classifier._create_loaders(tmp_path / "data", 4, 0, 0, SIZE, torch.device("cpu"), "auto")
    workers = classifier._create_loaders(tmp_path / "data", 4, 0, 0, SIZE, torch.device("cpu"), "off")
    assert cached[2] == workers[2] == list(CLASSES)
    assert type(cached[0]).__name__ == "CachedImageBatches" and type(workers[0]).__name__ == "DataLoader"
    assert len(cached[0]) == len(workers[0]) == 3 and len(cached[1]) == len(workers[1]) == 4
    for (a, ya), (b, yb) in zip(cached[1], workers[1]):  # evaluation: the same labels, the same pixels (+-1)
        assert torch.equal(ya, yb) and (a.float() - b.float()).abs().max() <= 2
    assert cached[0].images.dtype == torch.uint8


def test_cache_modes_and_fallback(tmp_path):
    _make_folder_dataset(tmp_path / "data")
    Image.new("RGB", (30, 30)).save(tmp_path / "data" / "train" / "cat" / "other_size.png")
    cpu = torch.device("cpu")
    train_loader = classifier._create_loaders(tmp_path / "data", 4, 0, 0, SIZE, cpu, "auto")[0]
    assert type(train_loader).__name__ == "DataLoader"  # mixed sizes: the workers path
    with pytest.raises(ValueError, match="cannot be cached"):
        classifier._create_loaders(tmp_path / "data", 4, 0, 0, SIZE, cpu, "on")
    _make_folder_dataset(tmp_path / "uniform")
    big = classifier._create_loaders(tmp_path / "uniform", 4, 0, 0, 224, cpu, "auto")[0]
    assert type(big).__name__ == "DataLoader"  # on a CPU large outputs stay with the workers
    assert (
        type(classifier._create_loaders(tmp_path / "uniform", 4, 0, 0, 224, cpu, "on")[0]).__name__
        == "CachedImageBatches"
    )


def test_training_with_the_workers_path_still_works(tmp_path):
    _make_folder_dataset(tmp_path / "data")
    classifier.train(str(tmp_path / "data"), str(tmp_path / "run"), arch="resnet18", image_size=SIZE, epochs=1,
                     batch_size=4, use_amp=False, num_workers=0, cache="off", seed=0)  # fmt: skip
    assert latest_epoch_checkpoint(tmp_path / "run")[0] == 1


def test_networks_tied_to_an_input_size_or_returning_auxiliary_outputs():
    vit = build_classifier(ClassifierConfig(arch="vit_b_16", num_classes=5, image_size=32))
    assert vit(torch.randn(1, 3, 32, 32)).shape == (1, 5)  # torchvision's ViT is built for the configured size
    with pytest.raises(ValueError, match="224"):
        ClassifierConfig(arch="vit_b_16", pretrained=True, image_size=64)
    for arch, size in (("googlenet", 64), ("inception_v3", 299)):
        model = build_classifier(ClassifierConfig(arch=arch, num_classes=4, image_size=size)).train()
        out = model(torch.randn(2, 3, size, size))
        assert isinstance(out, torch.Tensor) and out.shape == (2, 4)  # no (logits, aux) tuple in train mode


def test_resume_with_ema_enabled_later_averages_from_the_trained_weights(tmp_path, monkeypatch):
    _make_folder_dataset(tmp_path / "data")
    kwargs = dict(arch="resnet18", image_size=SIZE, batch_size=4, warmup_epochs=0, use_amp=False, num_workers=0, seed=0)
    classifier.train(str(tmp_path / "data"), str(tmp_path / "run"), epochs=1, **kwargs)
    trained, _ = load_classifier(epoch_checkpoint_path(tmp_path / "run", 1))
    starts = []

    class RecordingEMA(classifier.ModelEMA):
        def __init__(self, model, decay):
            super().__init__(model, decay)
            starts.append(model.conv1.weight.detach().clone())

    monkeypatch.setattr(classifier, "ModelEMA", RecordingEMA)
    classifier.train(str(tmp_path / "data"), str(tmp_path / "run"), epochs=2, resume=True, ema_decay=0.5, **kwargs)
    assert len(starts) == 1 and torch.equal(starts[0], trained.conv1.weight)  # not the random initialization
