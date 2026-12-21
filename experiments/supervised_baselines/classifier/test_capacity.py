from dataclasses import asdict

import pytest
import torch
import torchvision
from components.vit.deit import deit_param_groups
from experiments.supervised_baselines.classifier import capacity, classifier
from experiments.supervised_baselines.classifier.capacity import capacity_ratio, match_capacity, measure_capacity
from experiments.supervised_baselines.classifier.classifier_model import (
    ClassifierConfig,
    build_classifier,
    load_classifier,
)
from experiments.supervised_baselines.classifier.test_classifier import SIZE, _make_folder_dataset
from experiments.supervised_baselines.training_utils import epoch_checkpoint_path


def _transformer(**overrides):
    return ClassifierConfig(**{"arch": "deit_tiny", "num_classes": 10, "image_size": 32, "patch_size": 4, **overrides})


def _cnn(**overrides):
    return ClassifierConfig(
        **{"arch": "convnet_tiny", "num_classes": 10, "image_size": 32, "patch_size": 2, **overrides}
    )


def test_config_rejects_options_that_the_architecture_would_ignore():
    with pytest.raises(ValueError, match="patch_size is only"):
        ClassifierConfig(arch="resnet18", patch_size=4)
    with pytest.raises(ValueError, match="width_mult is only"):
        ClassifierConfig(arch="deit_tiny", width_mult=0.5)
    with pytest.raises(ValueError, match="divisible"):
        ClassifierConfig(arch="deit_tiny", image_size=30, patch_size=4)
    with pytest.raises(ValueError, match="pretrained"):
        ClassifierConfig(arch="convnet_tiny", pretrained=True)
    with pytest.raises(ValueError, match="unknown arch"):
        ClassifierConfig(arch="convnet_huge")
    assert ClassifierConfig(**{k: v for k, v in asdict(_cnn()).items() if k not in ("patch_size", "width_mult")})


def test_both_families_use_the_requested_token_grid_and_map_images_to_logits():
    transformer = build_classifier(_transformer())
    assert transformer.pos_embed.shape[1] == 1 + 8 * 8  # 32 px with 4 px patches: class token + 64 patches
    cnn = build_classifier(_cnn())
    assert cnn.features[0][0].kernel_size == (2, 2) and cnn.features[0][0].stride == (2, 2)
    images = torch.randn(2, 3, 32, 32)
    for model in (transformer, cnn):
        assert model.eval()(images).shape == (2, 10)


def test_width_scales_the_cnn_and_layer_scales_get_no_weight_decay():
    params = [measure_capacity(_cnn(width_mult=w), with_flops=False).params for w in (0.5, 1.0, 2.0)]
    assert params[0] < params[1] < params[2] and 3 < params[2] / params[1] < 4.2  # about quadratic in the width
    model = build_classifier(_cnn(width_mult=0.5))
    decay, no_decay = deit_param_groups(model, 0.05)
    scales = {p.data_ptr() for n, p in model.named_parameters() if n.endswith("layer_scale")}
    assert scales and scales <= {p.data_ptr() for p in no_decay["params"]}
    assert not scales & {p.data_ptr() for p in decay["params"]}


def test_capacity_measure_agrees_with_known_numbers():
    cfg = ClassifierConfig(arch="resnet18", num_classes=1000, image_size=224)
    measured = measure_capacity(cfg)
    reference = torchvision.models.resnet18()
    assert measured.params == sum(p.numel() for p in reference.parameters())
    assert measured.flops == pytest.approx(2 * 1.8136e9, rel=0.02)  # 1.82 GMACs, FLOPs count 2 per multiply-add
    assert measure_capacity(cfg, with_flops=False).flops == 0


@pytest.mark.parametrize("metric", ["params", "flops"])
def test_cnn_is_sized_to_the_transformer(metric):
    reference = _transformer(arch="deit_small")
    cfg = match_capacity(_cnn(), reference, metric)
    assert cfg.arch == "convnet_tiny" and cfg.patch_size == 2 and cfg.width_mult != 1.0
    assert capacity_ratio(cfg, reference)[metric] == pytest.approx(1.0, abs=0.03)
    assert match_capacity(_cnn(), reference, metric) == cfg  # deterministic


def test_matching_errors():
    with pytest.raises(ValueError, match="width to match"):
        match_capacity(ClassifierConfig(arch="resnet18"), _transformer())
    with pytest.raises(ValueError, match="metric"):
        match_capacity(_cnn(), _transformer(), "latency")


def test_capacity_table_prints_matched_models(capsys, monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["capacity", "--reference", "deit_tiny", "--archs", "convnet_tiny", "--image-size", "32", "--num-classes", "10"]
        + ["--reference-patch-size", "4", "--patch-size", "2"],
    )
    capacity.main()
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[1].startswith("deit_tiny") and lines[2].startswith("convnet_tiny")
    assert float(lines[2].split()[-2]) == pytest.approx(1.0, abs=0.03)


@pytest.mark.parametrize("arch", ["deit_tiny", "convnet_tiny"])
def test_both_families_train_checkpoint_and_reload(tmp_path, arch):
    _make_folder_dataset(tmp_path / "data")
    options = {"match_capacity_of": "deit_tiny", "reference_patch_size": 8} if arch == "convnet_tiny" else {}
    classifier.train(
        str(tmp_path / "data"), str(tmp_path / "run"), arch=arch, image_size=SIZE, patch_size=8 if arch == "deit_tiny" else 4,
        epochs=1, batch_size=4, warmup_epochs=0, use_amp=False, num_workers=0, seed=0, **options,
    )  # fmt: skip
    model, cfg = load_classifier(epoch_checkpoint_path(tmp_path / "run", 1))
    assert cfg.arch == arch and cfg.patch_size == (8 if arch == "deit_tiny" else 4)
    if arch == "convnet_tiny":  # the solved width is part of the config, so the checkpoint rebuilds the same network
        reference = ClassifierConfig(arch="deit_tiny", num_classes=3, image_size=SIZE, patch_size=8)
        assert cfg.width_mult != 1.0 and capacity_ratio(cfg, reference)["params"] == pytest.approx(1.0, abs=0.05)
    assert model(torch.randn(1, 3, SIZE, SIZE)).shape == (1, 3)


def test_resuming_a_checkpoint_from_before_the_new_config_fields(tmp_path):
    _make_folder_dataset(tmp_path / "data")
    kwargs = dict(arch="resnet18", image_size=SIZE, batch_size=4, warmup_epochs=0, use_amp=False, num_workers=0, seed=0)
    classifier.train(str(tmp_path / "data"), str(tmp_path / "run"), epochs=1, **kwargs)
    path = epoch_checkpoint_path(tmp_path / "run", 1)
    state = torch.load(path, weights_only=False)
    for key in ("patch_size", "width_mult"):
        del state["config"][key]
    torch.save(state, path)
    classifier.train(str(tmp_path / "data"), str(tmp_path / "run"), epochs=2, resume=True, **kwargs)
    assert epoch_checkpoint_path(tmp_path / "run", 2).exists()
