from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from components.semi_detr.detr_adapter import DeTrAdapter
from components.semi_detr.pseudo_labels import PseudoLabels
from components.semi_detr.semi_detr_data import UnlabeledDataset, collate_unlabeled
from components.semi_detr.semi_detr_defs import Stage, ViewMeta
from components.semi_detr.semi_detr_transform import SemiTransform
from components.utils.config import dump_yaml
from components.vit.detr import DeTr
from experiments.mixed_pl.model import MeanTeacher, MixedPseudoLabels
from experiments.mixed_pl.train import MixPLConfig, main, parse_args
from experiments.semi_detr.smoke_test import C, DummyDETR, FakeBase
from PIL import Image


def _unlabeled_batch():
    dataset = UnlabeledDataset(FakeBase(False), SemiTransform(flip_p=0), two_strong_views=False)
    return collate_unlabeled([dataset[0], dataset[1]])


def test_mean_teacher_filters_empty_images_and_uses_pseudo_targets():
    cfg = MixPLConfig(num_classes=C, score_thr=0.0, unsup_weight=2)
    model = MeanTeacher(DummyDETR(), cfg)
    model.init_teacher()
    unlabeled = _unlabeled_batch()
    unlabeled.strong.metas[0] = ViewMeta(hflip=True)
    pseudo = PseudoLabels(
        boxes=[torch.tensor([[0.2, 0.5, 0.25, 0.25]]), torch.empty(0, 4)],
        labels=[torch.tensor([1]), torch.empty(0, dtype=torch.long)],
        scores=[torch.tensor([0.8]), torch.empty(0)],
    )
    with (
        patch.object(model, "pl_gen", return_value=pseudo),
        patch.object(model.student, "forward", wraps=model.student.forward) as forward,
        patch.object(model.student, "criterion", wraps=model.student.criterion) as criterion,
    ):
        losses, stats = model.unsupervised_losses(unlabeled, Stage.SEMI_O2M)
    assert forward.call_args.args[0].shape[0] == 1
    targets = criterion.call_args.args[1]
    assert len(targets) == 1 and targets[0]["labels"].tolist() == [1]
    torch.testing.assert_close(targets[0]["boxes"], torch.tensor([[0.8, 0.5, 0.25, 0.25]]))
    assert stats["pseudo_count"] == 1 and stats["pseudo_per_img"] == 0.5
    torch.testing.assert_close(stats["pseudo_confidence_sum"], torch.tensor(0.8))
    assert all(name.startswith("unsup_") for name in losses)
    sum(losses.values()).backward()
    assert model.student.box.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.teacher.parameters())

    model.pl_gen.score_thr = 1.0
    with patch.object(model.student, "forward", side_effect=AssertionError("empty images must be filtered")):
        losses, stats = model.unsupervised_losses(unlabeled, Stage.SEMI_HYBRID)
    assert stats["pseudo_count"] == 0
    assert losses["unsup_empty"] == 0 and losses["unsup_empty"].requires_grad
    losses["unsup_empty"].backward()


def test_empty_pseudo_labels_do_not_create_student_gradients():
    model = MeanTeacher(DummyDETR(), MixPLConfig(num_classes=C, score_thr=1.0))
    next(model.student.parameters()).requires_grad_(False)
    model.init_teacher()
    losses, stats = model.unsupervised_losses(_unlabeled_batch(), Stage.SEMI_O2M)
    assert stats["pseudo_count"] == 0
    losses["unsup_empty"].backward()
    assert all(p.grad is None for p in model.student.parameters())


def test_mixpl_fails_explicitly_before_loading_data(tmp_path):
    with (
        patch.object(
            sys,
            "argv",
            ["train.py", "--method", "mixpl", "--path-config", str(tmp_path / "mixed.yaml")],
        ),
        patch("experiments.mixed_pl.train.build_datasets", side_effect=AssertionError("must fail before data loading")),
        pytest.raises(NotImplementedError, match="cache, Mixup, Mosaic and labeled resampling"),
    ):
        main()
    model = MixedPseudoLabels(DummyDETR(), MixPLConfig(num_classes=C))
    with pytest.raises(NotImplementedError, match="not implemented"):
        model.unsupervised_losses(_unlabeled_batch(), Stage.SEMI_O2M)


@pytest.mark.parametrize("method", ["supervised", "mean-teacher"])
def test_baseline_training_and_evaluation(tmp_path, caplog, method):
    caplog.set_level("INFO")
    cfg = MixPLConfig(
        method=method,
        num_classes=C,
        batch_labeled=2,
        batch_unlabeled=2,
        num_workers=0,
        pin_memory=False,
        amp=False,
        burn_in_iters=1,
        total_iters=3,
        log_interval=1,
        eval_interval=2,
        output_dir=str(tmp_path),
        score_thr=0.0,
    )
    student = DummyDETR()
    before = student.cls.weight.detach().clone()
    with (
        patch("experiments.mixed_pl.train.parse_args", return_value=cfg),
        patch("experiments.mixed_pl.train.build_datasets", return_value=(FakeBase(True), FakeBase(False))),
        patch("experiments.mixed_pl.train.build_detr", return_value=student),
        patch("experiments.mixed_pl.train.build_evaluator", return_value=lambda _: {"map": 0.5}),
        patch("torch.cuda.is_available", return_value=False),
    ):
        main()
    output = caplog.text
    assert f"Method: {method} (not MixPL)" in output
    assert "[eval @ 2" in output and "[eval @ 3" in output and "map=0.5000" in output
    assert (tmp_path / "config.yaml").is_file()
    assert not torch.equal(student.cls.weight, before)
    checkpoint = torch.load(tmp_path / "final.pt", map_location="cpu")
    assert checkpoint["it"] == 3
    assert checkpoint["teacher_ready"] == (method == "mean-teacher")
    if method == "mean-teacher":
        assert "mean_teacher" in output and "pseudo_confidence=" in output
        assert "semi_o2m" not in output and "semi_hybrid" not in output
    else:
        assert "mean_teacher" not in output and "pseudo_confidence=" not in output


def test_cli_exposes_relevant_options(tmp_path):
    with patch.object(
        sys,
        "argv",
        [
            "train.py",
            "--method",
            "mean-teacher",
            "--labeled-ratio",
            "0.2",
            "--eval-interval",
            "10",
            "--path-config",
            str(tmp_path / "mixed.yaml"),
        ],
    ):
        cfg = parse_args()
    assert cfg.method == "mean-teacher" and cfg.labeled_ratio == 0.2 and cfg.eval_interval == 10


def test_yaml_config_values_and_cli_overrides(tmp_path):
    config_path = tmp_path / "mixed.yaml"
    dump_yaml(MixPLConfig(method="supervised", labeled_ratio=0.25, total_iters=10), config_path)
    with patch.object(sys, "argv", ["train.py", "--total-iters", "12", "--path-config", str(config_path)]):
        cfg = parse_args()
    assert cfg.method == "supervised" and cfg.labeled_ratio == 0.25 and cfg.total_iters == 12


def test_mean_teacher_rejects_burn_in_only_run():
    cfg = MixPLConfig(method="mean-teacher", burn_in_iters=10, total_iters=10)
    with (
        patch("experiments.mixed_pl.train.parse_args", return_value=cfg),
        patch("experiments.mixed_pl.train.build_datasets", side_effect=AssertionError("must fail before data loading")),
        pytest.raises(ValueError, match="burn_in_iters < total_iters"),
    ):
        main()


@pytest.mark.parametrize("name", ["log_interval", "ckpt_interval", "eval_interval"])
def test_nonpositive_intervals_fail_before_loading_data(name):
    cfg = MixPLConfig(method="supervised", **{name: 0})
    with (
        patch("experiments.mixed_pl.train.parse_args", return_value=cfg),
        patch("experiments.mixed_pl.train.build_datasets", side_effect=AssertionError("must fail before data loading")),
        pytest.raises(ValueError, match="interval.*must be positive"),
    ):
        main()


@pytest.mark.parametrize(
    "values, error",
    [
        ({"score_thr": float("nan")}, "score_thr and ema_decay"),
        ({"score_thr": 1.1}, "score_thr and ema_decay"),
        ({"ema_decay": -0.1}, "score_thr and ema_decay"),
        ({"unsup_weight": float("inf")}, "unsup_weight"),
        ({"unsup_weight": -1}, "unsup_weight"),
    ],
)
def test_invalid_mean_teacher_settings_fail_before_loading_data(values, error):
    cfg = MixPLConfig(method="mean-teacher", **values)
    with (
        patch("experiments.mixed_pl.train.parse_args", return_value=cfg),
        patch("experiments.mixed_pl.train.build_datasets", side_effect=AssertionError("must fail before data loading")),
        pytest.raises(ValueError, match=error),
    ):
        main()


def test_supervised_baseline_does_not_read_external_unlabeled_data(tmp_path):
    cfg = MixPLConfig(
        method="supervised",
        num_classes=C,
        unlabeled_root="/missing",
        batch_labeled=2,
        num_workers=0,
        pin_memory=False,
        amp=False,
        total_iters=1,
        output_dir=str(tmp_path),
    )
    with (
        patch("experiments.mixed_pl.train.parse_args", return_value=cfg),
        patch("experiments.mixed_pl.train.build_datasets", side_effect=AssertionError("unlabeled data not needed")),
        patch("experiments.mixed_pl.train.build_labeled_base", return_value=FakeBase(True)),
        patch("experiments.mixed_pl.train.build_detr", return_value=DummyDETR()),
        patch("experiments.mixed_pl.train.build_evaluator", return_value=lambda _: {"map": 0.5}),
        patch("torch.cuda.is_available", return_value=False),
    ):
        main()
    assert (tmp_path / "final.pt").exists()


def test_real_coco_mean_teacher_experiment(tmp_path, caplog):
    caplog.set_level("INFO")
    (tmp_path / "annotations").mkdir()
    for split, count in (("train", 4), ("val", 2)):
        image_dir = tmp_path / f"{split}2017"
        image_dir.mkdir()
        images, annotations = [], []
        for i in range(count):
            name = f"{i}.png"
            Image.new("RGB", (32, 32), color=(i * 40, 100, 50)).save(image_dir / name)
            images.append({"id": i + 1, "file_name": name, "width": 32, "height": 32})
            annotations.append(
                {"id": i + 1, "image_id": i + 1, "category_id": 7, "bbox": [4, 4, 12, 12], "area": 144, "iscrowd": 0}
            )
        data = {"images": images, "annotations": annotations, "categories": [{"id": 7, "name": "object"}]}
        (tmp_path / "annotations" / f"instances_{split}2017.json").write_text(json.dumps(data), encoding="utf-8")
    cfg = MixPLConfig(
        method="mean-teacher",
        data_root=str(tmp_path),
        num_classes=1,
        image_size=32,
        labeled_ratio=0.5,
        batch_labeled=2,
        batch_unlabeled=2,
        eval_batch_size=2,
        num_workers=0,
        pin_memory=False,
        amp=False,
        burn_in_iters=0,
        total_iters=1,
        eval_interval=1,
        score_thr=0.0,
        output_dir=str(tmp_path / "run"),
    )
    arch = SimpleNamespace(vit_base_res=32, vit_patch_size=16, embed_dim=32, num_layers=1, num_heads=4, num_queries=4)
    with (
        patch("experiments.mixed_pl.train.parse_args", return_value=cfg),
        patch("experiments.mixed_pl.train.build_detr", return_value=DeTrAdapter(DeTr(num_classes=1, arch=arch))),
        patch("torch.cuda.is_available", return_value=False),
    ):
        main()
    output = caplog.text
    assert "mean_teacher" in output and "pseudo_confidence=" in output
    assert "[eval @ 1 model=teacher] map=" in output
    checkpoint = torch.load(tmp_path / "run" / "final.pt", map_location="cpu")
    assert checkpoint["it"] == 1 and checkpoint["teacher_ready"]
    assert (tmp_path / "run" / "config.yaml").is_file()
