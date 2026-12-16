"""Smoke tests of the experiment on a tiny synthetic GazeCapture copy (a few CPU steps, no quality claims)."""

import json
import subprocess
import sys

import pytest
import torch
from components.dataset.test_gaze_datasets import make_gazecapture, make_mpiigaze

from .checkpoint import load_model
from .config import config_from_dict, load_config, save_config
from .data import build_concat, build_val_loader
from .engine import evaluate
from .evaluate import inherit_dataset_options
from .trainer import Trainer

SIZE = 64


@pytest.fixture
def gazecapture_root(tmp_path):
    root = tmp_path / "GazeCapture"
    make_gazecapture(root, {"00002": "train", "00003": "train", "00004": "val"}, frames=6)
    return root


def _cfg(root, out):
    return load_config(
        overrides=[
            f"data.train_sources=[{{name: gazecapture, root: '{root}', split: train}}]",
            f"data.val_sources=[{{name: gazecapture, root: '{root}', split: val}}]",
            f"data.image_size={SIZE}",
            "data.prefetch_threads=1",
            "train.batch_size=4",
            "train.num_workers=0",
            "train.max_steps=4",
            "train.val_every=2",
            "train.save_every=2",
            "train.log_every=2",
            "train.lr_drop_step=3",
            "train.amp=off",
            f"train.output_dir={out}",
        ]
    )


def test_config_overrides_and_yaml_round_trip(tmp_path):
    cfg = load_config(overrides=["train.lr=0.01", "model.use_lrn=false", "data.image_size=96"])
    assert cfg.train.lr == 0.01 and cfg.model.use_lrn is False and cfg.data.image_size == 96
    assert cfg.train.batch_size == 256 and cfg.train.max_steps == 150_000  # paper defaults
    with pytest.raises(KeyError):
        load_config(overrides=["train.nope=1"])
    save_config(cfg, tmp_path / "cfg.yaml")
    again = load_config(tmp_path / "cfg.yaml")
    assert again.train.lr == 0.01 and again.data.image_size == 96 and again.model.use_lrn is False


def test_train_resume_and_evaluate(gazecapture_root, tmp_path):
    out = tmp_path / "run"
    cfg = _cfg(gazecapture_root, out)
    Trainer(cfg).fit()
    assert (out / "last.pt").exists() and (out / "best.pt").exists()
    records = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert {r["split"] for r in records} == {"train", "val"}
    assert all(torch.isfinite(torch.tensor(r["loss"])) for r in records)

    with pytest.raises(FileExistsError):  # an existing run is never overwritten
        Trainer(_cfg(gazecapture_root, out))

    cfg = _cfg(gazecapture_root, out)
    cfg.train.max_steps = 6
    resumed = Trainer(cfg, resume=str(out / "last.pt"))
    assert resumed.step == 4
    resumed.fit()
    assert resumed.step == 6
    assert resumed.optimizer.param_groups[0]["lr"] == pytest.approx(cfg.train.lr * cfg.train.lr_drop_factor)

    model, stored = load_model(out / "last.pt", torch.device("cpu"))
    assert stored.data.image_size == SIZE
    dataset = build_concat(stored.data.val_sources, stored.data)
    metrics = evaluate(model, build_val_loader(dataset, 4, 0), torch.device("cpu"), "off")
    assert metrics["error_cm"] > 0 and torch.isfinite(torch.tensor(metrics["loss"]))


def test_model_sizes_follow_data_config():
    cfg = config_from_dict({"data": {"image_size": 96, "grid_size": 13}})
    from .model import build_model

    model = build_model(cfg)
    assert model.cfg.image_size == 96 and model.cfg.grid_size == 13


def test_empty_source_is_rejected(gazecapture_root, tmp_path):
    cfg = _cfg(gazecapture_root, tmp_path / "run")
    cfg.data.val_sources[0]["split"] = "test"
    with pytest.raises(ValueError, match="no usable gaze samples"):
        Trainer(cfg)


def test_mpiigaze_training_with_held_out_person(tmp_path):
    root = tmp_path / "MPIIGaze"
    make_mpiigaze(root, {"p00/day01": 2, "p01/day01": 2})
    cfg = _cfg(root, tmp_path / "run")
    cfg.data.train_sources = [{"name": "mpiigaze", "root": str(root), "split": "train", "held_out": ["p00"]}]
    cfg.data.val_sources = [{"name": "mpiigaze", "root": str(root), "split": "test", "held_out": ["p00"]}]
    cfg.model.conv_channels = (8, 16, 24, 8)
    cfg.train.max_steps = cfg.train.val_every = cfg.train.save_every = cfg.train.log_every = 1
    trainer = Trainer(cfg)
    trainer.fit()
    assert trainer.step == 1
    assert (tmp_path / "run" / "best.pt").exists()


def test_cli_train_and_evaluate(gazecapture_root, tmp_path):
    out = tmp_path / "run"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.itracker.train",
            "--path-config",
            str(tmp_path / "config.yaml"),
            "--gazecapture",
            str(gazecapture_root),
            "--output-dir",
            str(out),
            "--set",
            "data.image_size=64",
            "data.max_train_samples=2",
            "data.prefetch_threads=1",
            "model.conv_channels=[8,16,24,8]",
            "train.batch_size=2",
            "train.num_workers=0",
            "train.max_steps=1",
            "train.val_every=1",
            "train.save_every=1",
            "train.log_every=1",
            "train.amp=off",
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.itracker.evaluate",
            "--checkpoint",
            str(out / "best.pt"),
            "--gazecapture",
            str(gazecapture_root),
            "--split",
            "val",
            "--output-dir",
            str(tmp_path / "eval"),
        ],
        check=True,
    )
    report = json.loads((tmp_path / "eval" / "report.json").read_text())
    assert report["samples"] == 6 and report["metrics"]["error_cm"] > 0


def test_numbers_in_scientific_notation_are_numbers(tmp_path):
    # PyYAML reads 1e-3 (no dot) as a string; that used to reach SGD as lr="1e-3"
    cfg = load_config(
        overrides=["train.lr=1e-4", "train.weight_decay=5e-4", "train.max_steps=1e5", "train.num_workers=null"]
    )
    assert cfg.train.lr == 1e-4 and cfg.train.weight_decay == 5e-4
    assert cfg.train.max_steps == 100_000 and isinstance(cfg.train.max_steps, int)
    assert isinstance(cfg.train.num_workers, int)  # null = automatic, not the string "null"
    path = tmp_path / "cfg.yaml"
    path.write_text("train:\n  lr: 1e-3\n  momentum: 0.9\n  max_steps: 5\n  val_every: 5\nmodel:\n  dropout: 1e-1\n")
    cfg = load_config(path)
    assert cfg.train.lr == 1e-3 and isinstance(cfg.train.lr, float) and cfg.model.dropout == 0.1
    with pytest.raises(ValueError, match="expects a number"):
        load_config(overrides=["train.lr=fast"])
    with pytest.raises(ValueError, match="section.key=value"):
        load_config(overrides=["train.lr"])


def test_evaluate_reuses_training_dataset_options():
    cfg = load_config(
        overrides=[
            "data.train_sources=[{name: gazecapture, root: /train, split: train, eye_scale: 1.2}]",
            "data.val_sources=[{name: gazecapture, root: /train, split: val, eye_scale: 1.2, face_scale: 1.1}]",
        ]
    )
    cli = [{"name": "gazecapture", "root": "/other", "split": "test"}]
    (source,) = inherit_dataset_options(cli, cfg)
    assert source == {"eye_scale": 1.2, "name": "gazecapture", "root": "/other", "split": "test"}  # train wins
    cli = [{"name": "mpiigaze", "root": "/m", "split": "test", "held_out": ["p00"]}]
    assert inherit_dataset_options(cli, cfg) == cli  # nothing trained on that dataset: unchanged


def test_concat_dataset_batched_reads_match_single_reads(gazecapture_root, tmp_path):
    from components.dataset.test_gaze_datasets import make_mpiigaze

    from .data import ConcatGazeDataset, build_source

    mpii_root = tmp_path / "MPIIGaze"
    make_mpiigaze(mpii_root, {"p00/day01": 3})
    cfg = _cfg(gazecapture_root, tmp_path / "run").data
    parts = [
        build_source({"name": "gazecapture", "root": str(gazecapture_root), "split": "all"}, cfg),
        build_source({"name": "mpiigaze", "root": str(mpii_root), "split": "all"}, cfg),
    ]
    both = ConcatGazeDataset(parts)
    indices = [len(parts[0]) + 1, 0, len(both) - 1, 3]  # mixed members, not sorted
    batched = both.__getitems__(indices)
    for item, index in zip(batched, indices):
        assert item["meta"] == both[index]["meta"]
