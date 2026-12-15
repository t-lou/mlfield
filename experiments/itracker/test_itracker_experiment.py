"""Smoke tests of the experiment on a tiny synthetic GazeCapture copy (a few CPU steps, no quality claims)."""

import json

import pytest
import torch
from components.dataset.test_gaze_datasets import make_gazecapture

from .checkpoint import load_model
from .config import config_from_dict, load_config, save_config
from .data import build_concat, build_val_loader
from .engine import evaluate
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
