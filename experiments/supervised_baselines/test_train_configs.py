"""Flags and YAML files configure the yolo / fast_rcnn / classifier trainers (same scheme as semi_detr and detr)."""

import pytest
import yaml
from experiments.supervised_baselines.classifier import classifier
from experiments.supervised_baselines.fast_rcnn import fast_rcnn
from experiments.supervised_baselines.yolo import yolo


def _parse(module, monkeypatch, tmp_path, *flags, yaml_content=None):
    tmp_path.mkdir(exist_ok=True)
    path = tmp_path / "config.yaml"  # a fresh file per call: a missing one is created with the defaults
    if yaml_content is not None:
        path.write_text(yaml.safe_dump(yaml_content))
    monkeypatch.setattr("sys.argv", ["train", "--path-config", str(path), *flags])
    return module.parse_args()


def test_yolo_flags_override_yaml(monkeypatch, tmp_path):
    cfg = _parse(
        yolo, monkeypatch, tmp_path, "--no-amp", "--output-dir", "out", yaml_content={"epochs": 3, "variant": "m"}
    )
    assert (cfg.epochs, cfg.variant, cfg.amp, cfg.output_dir, cfg.eval_ap) == (3, "m", False, "out", True)
    assert yaml.safe_load((tmp_path / "config.yaml").read_text())["epochs"] == 3


def test_yolo_rejects_unknown_choice(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="variant"):
        _parse(yolo, monkeypatch, tmp_path, "--variant", "huge")


def test_fast_rcnn_defaults_and_flags(monkeypatch, tmp_path):
    cfg = _parse(fast_rcnn, monkeypatch, tmp_path, "--resume", "--batch-size", "2", "--no-amp")
    assert (cfg.resume, cfg.batch_size, cfg.amp, cfg.epochs) == (True, 2, False, 12)
    assert (tmp_path / "config.yaml").is_file()  # written with the defaults


def test_classifier_optional_fields(monkeypatch, tmp_path):
    cfg = _parse(classifier, monkeypatch, tmp_path, "--arch", "deit_tiny", "--learning-rate", "2e-3")
    assert (cfg.arch, cfg.learning_rate, cfg.weight_decay, cfg.cache) == ("deit_tiny", 2e-3, None, "auto")
    with pytest.raises(ValueError, match="cache"):
        _parse(classifier, monkeypatch, tmp_path / "other", "--cache", "maybe")
