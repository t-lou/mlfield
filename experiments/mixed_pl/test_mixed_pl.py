from __future__ import annotations

import json
import random
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from components.semi_detr.detr_adapter import DeTrAdapter
from components.semi_detr.pseudo_labels import PseudoLabels
from components.semi_detr.semi_detr_data import LabeledDataset, UnlabeledDataset, collate_unlabeled
from components.semi_detr.semi_detr_defs import Stage, ViewMeta
from components.semi_detr.semi_detr_transform import SemiTransform
from components.utils.config import dump_yaml
from components.vit.detr import DeTr
from experiments.mixed_pl.model import (
    MeanTeacher,
    MixedPseudoLabels,
    _mosaic_images,
    drop_erased_targets,
    pseudo_mosaic,
)
from experiments.mixed_pl.train import MeanTeacherTrainer, MixPLConfig, labeled_repeat_factors, main, parse_args
from experiments.semi_detr.smoke_test import C, DummyDETR, FakeBase
from experiments.semi_detr.train import build_labeled_base
from PIL import Image
from torch.utils.data import Subset


def _unlabeled_batch():
    transform = SemiTransform(flip_p=0, p=0.0)  # no random erasing: tests place their own boxes
    dataset = UnlabeledDataset(FakeBase(False), transform, two_strong_views=False)
    return transform.unlabeled(collate_unlabeled([dataset[0], dataset[1]]), two_strong_views=False)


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


def test_pseudo_mosaic_pixels_and_boxes_with_odd_dimensions():
    images = [torch.full((3, 5, 7), float(i)) for i in range(4)]
    targets = [{"boxes": torch.tensor([[0.5, 0.5, 0.4, 0.6]]), "labels": torch.tensor([i])} for i in range(4)]
    image, target = pseudo_mosaic(images, targets)
    assert image.shape == (3, 5, 7) and target["labels"].tolist() == [0, 1, 2, 3]
    regions = [(0, 0, 3, 2), (3, 0, 7, 2), (0, 2, 3, 5), (3, 2, 7, 5)]
    for i, (x0, y0, x1, y1) in enumerate(regions):
        torch.testing.assert_close(image[:, y0:y1, x0:x1], torch.full((3, y1 - y0, x1 - x0), float(i)))
        expected = torch.tensor([(x0 + x1) / 14, (y0 + y1) / 10, 0.4 * (x1 - x0) / 7, 0.6 * (y1 - y0) / 5])
        torch.testing.assert_close(target["boxes"][i], expected)
        torch.testing.assert_close(targets[i]["boxes"], torch.tensor([[0.5, 0.5, 0.4, 0.6]]))


def test_pseudo_mosaic_clips_boxes_and_preserves_label_alignment():
    images = [torch.zeros(3, 8, 8)] * 4
    targets = [
        {"boxes": torch.tensor([[0.0, 0.5, 0.4, 0.4], [0.5, 0.5, 0.0, 0.4]]), "labels": torch.tensor([2, 3])}
        for _ in range(4)
    ]
    _, target = pseudo_mosaic(images, targets)
    torch.testing.assert_close(
        target["boxes"],
        torch.tensor([[0.05, 0.25, 0.1, 0.2], [0.55, 0.25, 0.1, 0.2], [0.05, 0.75, 0.1, 0.2], [0.55, 0.75, 0.1, 0.2]]),
    )
    assert target["labels"].tolist() == [2] * 4


@pytest.mark.parametrize("batch_size", [1, 2, 4, 5])
def test_mixpl_uses_previous_batch_and_does_not_mutate_sources(batch_size):
    model = MixedPseudoLabels(DummyDETR(), MixPLConfig(num_classes=C))
    old_images = torch.full((batch_size, 3, 8, 8), 2.0, requires_grad=True)
    old_targets = [
        {"boxes": torch.tensor([[0.2, 0.3, 0.1, 0.2]], requires_grad=True), "labels": torch.tensor([1])}
        for _ in range(batch_size)
    ]
    first, _, mosaics = model._mix(old_images, old_targets)
    assert torch.equal(first, old_images) and mosaics == 0
    old_images.detach().fill_(10)
    old_targets[0]["boxes"].detach().fill_(0)
    images = torch.full_like(old_images, 4.0)
    targets = [{"boxes": torch.tensor([[0.6, 0.5, 0.2, 0.2]]), "labels": torch.tensor([2])} for _ in range(batch_size)]
    mixed, mixed_targets, mosaics = model._mix(images, targets)
    assert mosaics == (batch_size + 3) // 4
    assert len(mixed) == len(mixed_targets) == batch_size + mosaics
    torch.testing.assert_close(mixed[:batch_size], torch.full_like(images, 3.0))
    assert not mixed.requires_grad
    for target in mixed_targets[:batch_size]:
        torch.testing.assert_close(target["boxes"], torch.tensor([[0.6, 0.5, 0.2, 0.2], [0.2, 0.3, 0.1, 0.2]]))
        assert target["labels"].tolist() == [2, 1] and not target["boxes"].requires_grad
    assert all(len(target["boxes"]) == 4 for target in mixed_targets[batch_size:])
    torch.testing.assert_close(images, torch.full_like(images, 4.0))
    assert model._cache[0].device.type == "cpu" and not model._cache[0].requires_grad
    assert model._cache[0].dtype == torch.float16
    torch.testing.assert_close(model._cache[0].float(), images)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_mixpl_checkpoint_preserves_cache_and_resumes_training(tmp_path, device):
    cfg = MixPLConfig(
        num_classes=C,
        batch_labeled=2,
        batch_unlabeled=2,
        num_workers=0,
        pin_memory=False,
        amp=device == "cuda",
        burn_in_iters=0,
        total_iters=2,
        output_dir=str(tmp_path),
        score_thr=0.0,
    )

    def trainer(config):
        return MeanTeacherTrainer(
            MixedPseudoLabels(DummyDETR(), config),
            config,
            LabeledDataset(FakeBase(True), SemiTransform()),
            UnlabeledDataset(FakeBase(False), SemiTransform(), two_strong_views=False),
            device=device,
        )

    original = trainer(cfg)
    original.train()
    resumed_cfg = MixPLConfig(**{**vars(cfg), "resume": str(tmp_path / "final.pt"), "total_iters": 3})
    resumed = trainer(resumed_cfg)
    assert resumed.it == 2 and resumed.model.teacher_ready
    torch.testing.assert_close(resumed.model.get_extra_state(), original.model.get_extra_state())
    assert resumed.model.get_extra_state()[0].device.type == "cpu"
    images = torch.rand(2, 3, 64, 64, device=device)
    targets = [
        {"boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]], device=device), "labels": torch.tensor([1], device=device)}
        for _ in range(2)
    ]
    torch.manual_seed(7)
    expected = original.model._mix(images, targets)
    torch.manual_seed(7)
    actual = resumed.model._mix(images, targets)
    torch.testing.assert_close(actual, expected)
    resumed.train()
    assert resumed.it == 3


def test_mixpl_filters_empty_mixed_images_and_replaces_stale_cache():
    model = MixedPseudoLabels(DummyDETR(), MixPLConfig(num_classes=C, score_thr=0.0))
    model.init_teacher()
    unlabeled = _unlabeled_batch()
    model.unsupervised_losses(unlabeled, Stage.SEMI_O2M)
    model.pl_gen.score_thr = 1.0
    losses, stats = model.unsupervised_losses(unlabeled, Stage.SEMI_O2M)
    assert stats["pseudo_count"] == 0 and "unsup_empty" not in losses
    sum(losses.values()).backward()
    assert model.student.box.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.teacher.parameters())
    with patch.object(model.student, "forward", side_effect=AssertionError("empty mixed images must be filtered")):
        losses, stats = model.unsupervised_losses(unlabeled, Stage.SEMI_O2M)
    assert losses["unsup_empty"] == 0 and losses["unsup_empty"].requires_grad
    assert stats["mixed_images"] == 3 and stats["mosaic_images"] == 1


def test_mixpl_maps_flipped_targets_before_caching():
    model = MixedPseudoLabels(DummyDETR(), MixPLConfig(num_classes=C))
    model.init_teacher()
    unlabeled = _unlabeled_batch()
    unlabeled.strong.metas[0] = ViewMeta(hflip=True)
    pseudo = PseudoLabels(
        boxes=[torch.tensor([[0.2, 0.5, 0.2, 0.2]])] * 2,
        labels=[torch.tensor([1])] * 2,
        scores=[torch.tensor([0.8])] * 2,
    )
    with patch.object(model, "pl_gen", return_value=pseudo):
        model.unsupervised_losses(unlabeled, Stage.SEMI_O2M)
    torch.testing.assert_close(model._cache[1][0]["boxes"], torch.tensor([[0.8, 0.5, 0.2, 0.2]]))
    torch.testing.assert_close(pseudo.boxes[0], torch.tensor([[0.2, 0.5, 0.2, 0.2]]))


def test_mixpl_rejects_padded_views_before_teacher_inference():
    model = MixedPseudoLabels(DummyDETR(), MixPLConfig(num_classes=C))
    unlabeled = _unlabeled_batch()
    unlabeled.strong.masks[0, -1] = True
    with (
        patch.object(model.teacher, "forward", side_effect=AssertionError("must fail before inference")),
        pytest.raises(ValueError, match="without padding"),
    ):
        model.unsupervised_losses(unlabeled, Stage.SEMI_O2M)


def test_labeled_repeat_factors_use_subset_image_frequency_without_decoding(tmp_path):
    (tmp_path / "annotations").mkdir()
    data = {
        "images": [{"id": i, "file_name": f"{i}.jpg"} for i in range(6)],
        "categories": [{"id": 7}, {"id": 42}, {"id": 99}],
        "annotations": [
            {"image_id": i, "category_id": category, "bbox": [0, 0, 4, 4]}
            for i, category in [(0, 7), (0, 7), (1, 7), (2, 7), (2, 42), (3, 42), (5, 42), (5, 99)]
        ],
    }
    (tmp_path / "annotations" / "instances_train2017.json").write_text(json.dumps(data), encoding="utf-8")
    base = build_labeled_base(MixPLConfig(data_root=str(tmp_path)))
    subset = Subset(base, [3, 1, 0, 4, 2])
    with patch.object(base.dataset, "_load_image", side_effect=AssertionError("resampling must not decode images")):
        factors = labeled_repeat_factors(subset, 0.5)
        torch.testing.assert_close(
            factors, torch.tensor([2.5**0.5, (5 / 3) ** 0.5, (5 / 3) ** 0.5, 1.0, 2.5**0.5], dtype=torch.float64)
        )
        torch.testing.assert_close(labeled_repeat_factors(subset, 0), torch.ones(5, dtype=torch.float64))
    assert "coco" not in base.dataset.__dict__


@pytest.mark.parametrize("split_backward", [True, False])
@pytest.mark.parametrize("method", ["supervised", "mean-teacher", "mixpl"])
def test_baseline_training_and_evaluation(tmp_path, caplog, method, split_backward):
    caplog.set_level("INFO")
    cfg = MixPLConfig(
        method=method,
        num_classes=C,
        batch_labeled=2,
        batch_unlabeled=2,
        num_workers=0,
        pin_memory=False,
        amp=method == "mixpl",
        burn_in_iters=1,
        total_iters=3,
        log_interval=1,
        eval_interval=2,
        output_dir=str(tmp_path),
        score_thr=0.0,
        split_backward=split_backward,
        resample_power=0,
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
    assert f"Method: {method}" in output
    assert "[eval @ 2" in output and "[eval @ 3" in output and "map=0.5000" in output
    assert (tmp_path / "config.yaml").is_file()
    assert not torch.equal(student.cls.weight, before)
    checkpoint = torch.load(tmp_path / "final.pt", map_location="cpu")
    assert checkpoint["it"] == 3
    assert checkpoint["teacher_ready"] == (method != "supervised")
    if method == "mean-teacher":
        assert "mean_teacher" in output and "pseudo_confidence=" in output
        assert "semi_o2m" not in output and "semi_hybrid" not in output
    elif method == "mixpl":
        assert "mixpl" in output and "mosaic_images=1.0000" in output
        assert "mean_teacher" not in output and "(not MixPL)" not in output
    else:
        assert "mean_teacher" not in output and "pseudo_confidence=" not in output


def test_cli_exposes_relevant_options(tmp_path):
    dump_yaml(MixPLConfig(), tmp_path / "mixed.yaml")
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
            "--resample-power",
            "0.75",
            "--resample-baselines",
            "true",
            "--train-seed",
            "123",
            "--detr-loss-recipe",
            "improved",
            "--path-config",
            str(tmp_path / "mixed.yaml"),
        ],
    ):
        cfg = parse_args()
    assert cfg.method == "mean-teacher" and cfg.labeled_ratio == 0.2 and cfg.eval_interval == 10
    assert cfg.resample_power == 0.75 and cfg.resample_baselines and cfg.train_seed == 123
    assert cfg.detr_loss_recipe == "improved"


def test_missing_config_fails_instead_of_creating_defaults(tmp_path, capsys):
    path = tmp_path / "missing.yaml"
    with patch.object(sys, "argv", ["train.py", "--path-config", str(path)]), pytest.raises(SystemExit) as exc:
        parse_args()
    assert exc.value.code == 2 and "configuration file not found" in capsys.readouterr().err
    assert not path.exists()


def test_improved_detr_loss_applies_to_student_and_teacher(tmp_path):
    cfg = MixPLConfig(
        method="mixpl",
        detr_loss_recipe="improved",
        num_classes=C,
        batch_labeled=2,
        batch_unlabeled=2,
        num_workers=0,
        pin_memory=False,
        amp=False,
        burn_in_iters=1,
        total_iters=2,
        resample_power=0,
        output_dir=str(tmp_path),
        score_thr=0.0,
    )
    arch = SimpleNamespace(vit_base_res=64, vit_patch_size=16, embed_dim=32, num_layers=1, num_heads=4, num_queries=4)
    detector = DeTrAdapter(DeTr(num_classes=C, arch=arch))
    trainers = []
    train = MeanTeacherTrainer.train

    def capture(trainer):
        trainers.append(trainer)
        train(trainer)

    with (
        patch("experiments.mixed_pl.train.parse_args", return_value=cfg),
        patch("experiments.mixed_pl.train.build_datasets", return_value=(FakeBase(True), FakeBase(False))),
        patch("experiments.mixed_pl.train.build_detr", return_value=detector),
        patch("experiments.mixed_pl.train.build_evaluator", return_value=None),
        patch.object(MeanTeacherTrainer, "train", capture),
        patch("torch.cuda.is_available", return_value=False),
    ):
        main()
    assert detector.criterion_impl.background_weight == 0.1
    assert detector.criterion_impl.bbox_coordinate_sum
    assert trainers[0].model.teacher.criterion_impl.background_weight == 0.1
    assert trainers[0].model.teacher.criterion_impl.bbox_coordinate_sum
    assert torch.load(tmp_path / "final.pt", map_location="cpu", weights_only=False)["teacher_ready"]


@pytest.mark.parametrize("old,new", [("legacy", "improved"), ("improved", "legacy")])
def test_resume_rejects_changed_detr_loss_before_overwriting_config(tmp_path, old, new):
    checkpoint = tmp_path / "iter.pt"
    config = tmp_path / "config.yaml"
    dump_yaml(MixPLConfig(detr_loss_recipe=old), config)
    cfg = MixPLConfig(resume=str(checkpoint), output_dir=str(tmp_path), detr_loss_recipe=new)
    with (
        patch("experiments.mixed_pl.train.parse_args", return_value=cfg),
        patch("experiments.mixed_pl.train.build_datasets", side_effect=AssertionError("must fail before loading data")),
        pytest.raises(ValueError, match="same DETR loss recipe"),
    ):
        main()
    assert f"detr_loss_recipe: {old}" in config.read_text()


def test_unknown_detr_loss_recipe_fails_before_loading_data():
    with (
        patch("experiments.mixed_pl.train.parse_args", return_value=MixPLConfig(detr_loss_recipe="unknown")),
        patch("experiments.mixed_pl.train.build_datasets", side_effect=AssertionError("must fail before loading data")),
        pytest.raises(ValueError, match="detr_loss_recipe"),
    ):
        main()


@pytest.mark.parametrize("method", ["supervised", "mean-teacher"])
@pytest.mark.parametrize("enabled", [False, True])
def test_baseline_resampling_is_opt_in(tmp_path, method, enabled):
    cfg = MixPLConfig(
        method=method,
        resample_baselines=enabled,
        num_classes=C,
        batch_labeled=2,
        batch_unlabeled=2,
        num_workers=0,
        pin_memory=False,
        amp=False,
        burn_in_iters=1,
        total_iters=2,
        output_dir=str(tmp_path),
    )
    labeled = FakeBase(True)
    with (
        patch("experiments.mixed_pl.train.parse_args", return_value=cfg),
        patch("experiments.mixed_pl.train.build_datasets", return_value=(labeled, FakeBase(False))),
        patch("experiments.mixed_pl.train.build_detr", return_value=DummyDETR()),
        patch("experiments.mixed_pl.train.build_evaluator", return_value=None),
        patch("experiments.mixed_pl.train.labeled_repeat_factors", return_value=torch.ones(len(labeled))) as factors,
        patch("torch.cuda.is_available", return_value=False),
    ):
        main()
    assert factors.call_count == int(enabled)
    if enabled:
        factors.assert_called_once_with(labeled, cfg.resample_power)


def test_train_seed_controls_model_initialization_and_training_randomness(tmp_path):
    cfg = MixPLConfig(
        method="supervised",
        train_seed=123,
        num_classes=C,
        batch_labeled=2,
        num_workers=0,
        pin_memory=False,
        amp=False,
        total_iters=1,
        output_dir=str(tmp_path),
    )
    draws = []

    def build(_):
        draws.append((random.random(), np.random.random(), torch.rand(()).item()))
        return DummyDETR()

    with (
        patch("experiments.mixed_pl.train.parse_args", return_value=cfg),
        patch("experiments.mixed_pl.train.build_datasets", return_value=(FakeBase(True), FakeBase(False))),
        patch("experiments.mixed_pl.train.build_detr", side_effect=build),
        patch("experiments.mixed_pl.train.build_evaluator", return_value=None),
        patch("torch.cuda.is_available", return_value=False),
    ):
        main()
        first = torch.load(tmp_path / "final.pt", map_location="cpu", weights_only=False)
        main()
        second = torch.load(tmp_path / "final.pt", map_location="cpu", weights_only=False)
    assert draws[0] == draws[1]
    torch.testing.assert_close(first["model"]["student.cls.weight"], second["model"]["student.cls.weight"])


@pytest.mark.parametrize("seed", [-1, 2**32])
def test_invalid_train_seed_fails_before_loading_data(seed):
    with (
        patch("experiments.mixed_pl.train.parse_args", return_value=MixPLConfig(train_seed=seed)),
        patch("experiments.mixed_pl.train.build_datasets", side_effect=AssertionError("must fail before data loading")),
        pytest.raises(ValueError, match="train_seed"),
    ):
        main()


def test_invalid_baseline_resampling_power_fails_before_loading_data():
    cfg = MixPLConfig(method="supervised", resample_baselines=True, resample_power=-1)
    with (
        patch("experiments.mixed_pl.train.parse_args", return_value=cfg),
        patch("experiments.mixed_pl.train.build_datasets", side_effect=AssertionError("must fail before data loading")),
        pytest.raises(ValueError, match="resample_power"),
    ):
        main()


def test_yaml_config_values_and_cli_overrides(tmp_path):
    config_path = tmp_path / "mixed.yaml"
    dump_yaml(MixPLConfig(method="supervised", labeled_ratio=0.25, total_iters=10), config_path)
    with patch.object(sys, "argv", ["train.py", "--total-iters", "12", "--path-config", str(config_path)]):
        cfg = parse_args()
    assert cfg.method == "supervised" and cfg.labeled_ratio == 0.25 and cfg.total_iters == 12


@pytest.mark.parametrize("method", ["mean-teacher", "mixpl"])
def test_mean_teacher_rejects_burn_in_only_run(method):
    cfg = MixPLConfig(method=method, burn_in_iters=10, total_iters=10)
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
@pytest.mark.parametrize("method", ["mean-teacher", "mixpl"])
def test_invalid_mean_teacher_settings_fail_before_loading_data(values, error, method):
    cfg = MixPLConfig(method=method, **values)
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


@pytest.mark.parametrize("power", [-0.1, 1.1, float("nan")])
def test_invalid_resampling_power_fails_before_loading_data(power):
    with (
        patch("experiments.mixed_pl.train.parse_args", return_value=MixPLConfig(resample_power=power)),
        patch("experiments.mixed_pl.train.build_datasets", side_effect=AssertionError("must fail before data loading")),
        pytest.raises(ValueError, match="resample_power"),
    ):
        main()


@pytest.mark.parametrize("method", ["mean-teacher", "mixpl"])
def test_real_coco_mean_teacher_experiment(tmp_path, caplog, method):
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
        method=method,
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
        total_iters=2,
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
    assert ("mean_teacher" if method == "mean-teacher" else "mosaic_images=0.5000") in output
    assert "pseudo_confidence=" in output
    assert "[eval @ 1 model=teacher] map=" in output and "[eval @ 2 model=teacher] map=" in output
    if method == "mixpl":
        assert "Labeled resampling: power=0.50" in output
    checkpoint = torch.load(tmp_path / "run" / "final.pt", map_location="cpu")
    assert checkpoint["it"] == 2 and checkpoint["teacher_ready"]
    assert (tmp_path / "run" / "config.yaml").is_file()


def test_mostly_erased_pseudo_boxes_are_dropped():
    erased = torch.zeros(2, 10, 20, dtype=torch.bool)
    erased[0, :, :8] = True  # left 40% of the first image
    targets = [
        {
            # x in [0, 8] fully erased, [0, 10] 80% erased, [4, 14] 40% erased (pixels of width 20)
            "boxes": torch.tensor([[0.2, 0.5, 0.4, 1.0], [0.25, 0.5, 0.5, 1.0], [0.45, 0.5, 0.5, 1.0]]),
            "labels": torch.tensor([1, 2, 3]),
        },
        {"boxes": torch.tensor([[0.2, 0.5, 0.4, 1.0]]), "labels": torch.tensor([4])},
    ]
    kept, dropped = drop_erased_targets(targets, erased)
    assert dropped == 2
    assert [t["labels"].tolist() for t in kept] == [[3], [4]]
    torch.testing.assert_close(kept[0]["boxes"], targets[0]["boxes"][2:])


@pytest.mark.parametrize("height,width", [(8, 8), (5, 7)])
def test_batched_mosaics_match_single_mosaics(height, width):
    current, cached = torch.rand(3, 3, height, width), torch.rand(3, 3, height, width)
    selection = torch.tensor([[0, 4, 2, 5], [3, 1, 0, 2]])
    result = _mosaic_images((current, cached), selection)
    pool = torch.cat((current, cached))
    empty = {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)}
    for mosaic, chosen in zip(result, selection):
        torch.testing.assert_close(mosaic, pseudo_mosaic(list(pool[chosen]), [empty] * 4)[0])


DEFORMABLE_ARCH = dict(
    vit_base_res=64,
    vit_patch_size=16,
    embed_dim=32,
    num_layers=2,
    num_heads=4,
    num_queries=4,
    attention="deformable",
    deformable_levels=2,
    deformable_points=2,
    box_refine=True,
    aux_loss=True,
    deformable_impl="torch",
)


def test_cli_exposes_deformable_options(tmp_path):
    dump_yaml(MixPLConfig(), tmp_path / "mixed.yaml")
    argv = [
        "train.py",
        "--detr-attention",
        "deformable",
        "--deformable-levels",
        "2",
        "--deformable-points",
        "3",
        "--box-refine",
        "false",
        "--aux-loss",
        "false",
        "--deformable-impl",
        "torch",
        "--path-config",
        str(tmp_path / "mixed.yaml"),
    ]
    with patch.object(sys, "argv", argv):
        cfg = parse_args()
    assert (cfg.detr_attention, cfg.deformable_levels, cfg.deformable_points) == ("deformable", 2, 3)
    assert not cfg.box_refine and not cfg.aux_loss and cfg.deformable_impl == "torch"
    adapter = DeTrAdapter.from_config(cfg)
    assert adapter.detr.arch.deformable_impl == "torch"
    assert adapter.detr.deformable and adapter.detr.arch.deformable_points == 3 and not adapter.detr.aux_loss


@pytest.mark.parametrize("method", ["mixpl", "mean-teacher"])
def test_deformable_detr_trains_mixpl_and_mean_teacher(tmp_path, method):
    cfg = MixPLConfig(
        method=method,
        detr_attention="deformable",
        deformable_impl="torch",
        num_classes=C,
        batch_labeled=2,
        batch_unlabeled=2,
        num_workers=0,
        pin_memory=False,
        amp=False,
        burn_in_iters=1,
        total_iters=3,
        resample_power=0,
        output_dir=str(tmp_path),
        score_thr=0.0,
    )
    detector = DeTrAdapter(DeTr(num_classes=C, arch=SimpleNamespace(**DEFORMABLE_ARCH)))
    trainers = []
    train = MeanTeacherTrainer.train

    def capture(trainer):
        trainers.append(trainer)
        train(trainer)

    with (
        patch("experiments.mixed_pl.train.parse_args", return_value=cfg),
        patch("experiments.mixed_pl.train.build_datasets", return_value=(FakeBase(True), FakeBase(False))),
        patch("experiments.mixed_pl.train.build_detr", return_value=detector),
        patch("experiments.mixed_pl.train.build_evaluator", return_value=None),
        patch.object(MeanTeacherTrainer, "train", capture),
        patch("torch.cuda.is_available", return_value=False),
    ):
        main()
    model = trainers[0].model
    assert model.teacher_ready and not model.teacher.detr.training
    assert all(torch.isfinite(p).all() for p in model.student.parameters())
    # offsets / reference points keep a 0.1x learning rate under the scheduler
    groups = {g["lr_scale"]: g["lr"] for g in trainers[0].opt.param_groups}
    assert groups[0.1] == pytest.approx(groups[1.0] * 0.1)


def test_resume_rejects_changed_attention_before_loading_data(tmp_path):
    dump_yaml(MixPLConfig(detr_attention="deformable"), tmp_path / "config.yaml")
    cfg = MixPLConfig(resume=str(tmp_path / "iter.pt"), output_dir=str(tmp_path), detr_attention="standard")
    with (
        patch("experiments.mixed_pl.train.parse_args", return_value=cfg),
        patch("experiments.mixed_pl.train.build_datasets", side_effect=AssertionError("must fail before loading data")),
        pytest.raises(ValueError, match="detr_attention"),
    ):
        main()
