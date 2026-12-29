"""Edge-case tests for the reusable components.

Run with ``python experiments/semi_detr/test_components.py`` or pytest.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
import torch
from components.dataset.coco_like_detection_dataset import COCOLikeDetectionDataset
from components.detection.detr import DeTr
from components.semi_detr.builders import build_datasets, build_detr, build_labeled_base, build_unlabeled_base
from components.semi_detr.checkpoint import validate_training_config
from components.semi_detr.consistency import cqc_loss
from components.semi_detr.detr_adapter import DeTrAdapter
from components.semi_detr.evaluation import COCOEvaluator
from components.semi_detr.losses import OneToManyLoss
from components.semi_detr.matching import one_to_many_assign
from components.semi_detr.pseudo_labels import gmm_low_cost_mask
from components.semi_detr.semi_detr import SemiDETR
from components.semi_detr.semi_detr_data import (
    LabeledDataset,
    UnlabeledDataset,
    build_loader,
    collate_labeled,
    collate_unlabeled,
)
from components.semi_detr.semi_detr_defs import DETROutput, SemiDETRConfig, Stage
from components.semi_detr.semi_detr_transform import SemiTransform
from components.semi_detr.trainer import SemiDETRTrainer
from components.utils.config import dump_yaml
from experiments.semi_detr.smoke_test import C, DummyDETR, FakeBase
from experiments.semi_detr.train import main, parse_args
from PIL import Image


def test_assignment_and_consistency_edges():
    costs = torch.tensor([[0.1, 0.2], [0.3, 0.05], [0.9, 0.9], [0.4, 0.6]])
    ((queries, targets),) = one_to_many_assign([costs], 2)
    assigned = targets >= 0
    assert dict(zip(queries[assigned].tolist(), targets[assigned].tolist())) == {0: 0, 1: 1}
    ((queries, empty_targets),) = one_to_many_assign([torch.zeros(4, 0)], 2)
    assert len(queries) == 4 and (empty_targets < 0).all()

    embeddings = torch.randn(1, 6, 8, requires_grad=True)
    matches = [(torch.tensor([0, 1, 2]), torch.tensor([0, 1, 2]))]
    loss = cqc_loss(embeddings, embeddings.detach(), matches, matches)
    fast_loss = cqc_loss(embeddings, embeddings.detach(), matches, matches, target_counts=[3])
    torch.testing.assert_close(fast_loss, loss)
    loss.backward()
    assert loss.detach() < 0.5

    left = torch.randn(2, 5, 8, requires_grad=True)
    right = torch.randn(2, 5, 8, requires_grad=True)
    match_left = [
        (torch.tensor([0, 2]), torch.tensor([0, 2])),
        (torch.tensor([1]), torch.tensor([1])),
    ]
    match_right = [
        (torch.tensor([1, 2]), torch.tensor([1, 2])),
        (torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long)),
    ]
    reference = cqc_loss(left, right, match_left, match_right, temperature=0.2)
    vectorized = cqc_loss(left, right, match_left, match_right, temperature=0.2, target_counts=[3, 2])
    torch.testing.assert_close(vectorized, reference)
    empty = (torch.empty(0, dtype=torch.long),) * 2
    zero_loss = cqc_loss(embeddings, embeddings, [empty], matches)
    assert zero_loss.requires_grad and zero_loss.detach() == 0


@pytest.mark.parametrize("mode", ["softmax", "sigmoid"])
def test_padded_one_to_many_assignments_preserve_loss(mode):
    torch.manual_seed(7)
    cost = torch.tensor([[0.1, 0.2], [0.3, 0.05], [0.9, 0.9], [0.4, 0.6]])
    padded = one_to_many_assign([cost], 2)
    compact = [(torch.tensor([0, 1]), torch.tensor([0, 1]))]
    num_logits = 3 if mode == "softmax" else 2
    output = DETROutput(torch.randn(1, 4, num_logits), torch.rand(1, 4, 4))
    targets = [{"labels": torch.tensor([0, 1]), "boxes": torch.rand(2, 4)}]
    loss_fn = OneToManyLoss(mode)
    padded_loss = loss_fn(output, targets, padded)
    compact_loss = loss_fn(output, targets, compact)
    for key in padded_loss:
        torch.testing.assert_close(padded_loss[key], compact_loss[key])


def test_gmm_and_one_to_many_loss_edges():
    costs = torch.cat([torch.randn(50) * 0.1, torch.randn(50) * 0.1 + 3])
    mask = gmm_low_cost_mask(costs, 10)
    assert mask[:50].float().mean() > 0.9 and mask[50:].float().mean() < 0.1
    assert not gmm_low_cost_mask(costs[:3], 10).any()

    output = DETROutput(torch.randn(2, 5, 4), torch.rand(2, 5, 4) * 0.5 + 0.2)
    targets = [
        {"boxes": torch.rand(2, 4) * 0.3 + 0.3, "labels": torch.tensor([0, 3])},
        {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)},
    ]
    assignments = [
        (torch.tensor([0, 1]), torch.tensor([0, 1])),
        (torch.empty(0, dtype=torch.long),) * 2,
    ]
    empty_assignments = [(torch.empty(0, dtype=torch.long),) * 2] * 2
    for mode in ("softmax", "sigmoid"):
        logits = torch.randn(2, 5, 5 if mode == "softmax" else 4, requires_grad=True)
        prediction = DETROutput(logits, output.pred_boxes.clone().requires_grad_())
        losses = OneToManyLoss(mode)(prediction, targets, assignments)
        total_loss = sum(losses.values())
        total_loss.backward()
        assert torch.isfinite(total_loss)
        empty_losses = OneToManyLoss(mode)(prediction, targets, empty_assignments)
        sum(empty_losses.values()).backward()


def test_plm_trainer_resume_and_cli(tmp_path):
    cfg = SemiDETRConfig(
        num_classes=C,
        plm_enabled=True,
        plm_min_samples=4,
        score_thr=0.9,
        burn_in_iters=0,
        hybrid_switch_iter=0,
        cqc_enabled=False,
    )
    model = SemiDETR(DummyDETR(), cfg)

    def random_costs(output, pseudo_labels):
        del pseudo_labels
        return [torch.rand(output.pred_logits.shape[1]) for _ in range(output.pred_logits.shape[0])]

    model.miner.cost_fn = random_costs
    model.init_teacher()
    output = model.teacher(torch.randn(2, 3, 64, 64))
    pseudo_labels = model.pl_gen(output)
    initial_count = pseudo_labels.mean_per_image
    pseudo_labels = model.miner(output, pseudo_labels)
    assert pseudo_labels.mean_per_image >= initial_count

    config_path = tmp_path / "semi.yaml"
    dump_yaml(SemiDETRConfig(labeled_ratio=0.3, split_seed=77, total_iters=20), config_path)
    transform = SemiTransform()
    with tempfile.TemporaryDirectory() as output_dir:
        cfg = SemiDETRConfig(
            num_classes=C,
            batch_labeled=2,
            batch_unlabeled=2,
            num_workers=2,
            pin_memory=False,
            persistent_workers=True,
            burn_in_iters=2,
            hybrid_switch_iter=1,
            total_iters=5,
            warmup_iters=1,
            amp=True,
            log_interval=5,
            ckpt_interval=3,
            eval_interval=100,
            output_dir=output_dir,
            score_thr=0.3,
        )

        def make_trainer(config):
            return SemiDETRTrainer(
                SemiDETR(DummyDETR(), config),
                config,
                LabeledDataset(FakeBase(True), transform),
                UnlabeledDataset(FakeBase(False), transform),
                device="cpu",
            )

        trainer = make_trainer(cfg)
        trainer.train()
        resume_cfg = SemiDETRConfig(**{**cfg.__dict__, "resume": f"{output_dir}/iter_0000003.pt", "total_iters": 6})
        resumed = make_trainer(resume_cfg)
        assert resumed.it == 3 and resumed.model.teacher_ready
        resumed.train()
        assert resumed.it == 6

    with patch.object(
        sys,
        "argv",
        [
            "train.py",
            "--detr-variant",
            "M",
            "--amp",
            "false",
            "--score-thr",
            "0.5",
            "--resume",
            "a.pt",
            "--burn-in-iters",
            "7",
            "--total-iters",
            "7",
            "--path-config",
            str(config_path),
        ],
    ):
        args = parse_args()
    assert args.detr_variant == "M" and args.amp is False and args.score_thr == 0.5 and args.resume == "a.pt"
    assert args.labeled_ratio == 0.3 and args.split_seed == 77 and args.unlabeled_root is None
    assert args.burn_in_iters == args.total_iters == 7


def test_dataset_builders():
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        (root / "train2017").mkdir()
        (root / "annotations").mkdir()
        unlabeled_root = root / "unlabeled"
        unlabeled_root.mkdir()
        Image.new("RGB", (16, 16), color=(128, 64, 32)).save(root / "train2017" / "labeled.jpg")
        Image.new("RGB", (16, 16), color=(32, 64, 128)).save(unlabeled_root / "unlabeled.jpg")
        annotations = {
            "images": [{"id": 1, "file_name": "labeled.jpg"}],
            "categories": [{"id": 7, "name": "object"}],
            "annotations": [{"image_id": 1, "category_id": 7, "bbox": [4, 2, 8, 6], "area": 48}],
        }
        (root / "annotations" / "instances_train2017.json").write_text(json.dumps(annotations), encoding="utf-8")
        cfg = SemiDETRConfig(data_root=str(root), unlabeled_root=str(unlabeled_root), image_size=32)

        labeled_image, target = build_labeled_base(cfg)[0]
        assert labeled_image.shape == (3, 32, 32)
        torch.testing.assert_close(target["boxes"], torch.tensor([[0.5, 0.3125, 0.5, 0.375]]))
        assert target["labels"].tolist() == [0]
        unlabeled_image = build_unlabeled_base(cfg)[0]
        assert unlabeled_image.shape == (3, 32, 32)
        assert unlabeled_image.dtype == labeled_image.dtype == torch.uint8
        external_labeled, external_unlabeled = build_datasets(cfg)
        assert len(external_labeled) == 1 and len(external_unlabeled) == 1
        torch.testing.assert_close(external_labeled[0][1]["boxes"], target["boxes"])
        torch.testing.assert_close(external_unlabeled[0], unlabeled_image)
        cfg.labeled_ratio = 1.0
        _, external_unlabeled = build_datasets(cfg)
        assert external_unlabeled is not None and len(external_unlabeled) == 1


def test_labeled_dataset_excludes_crowd_and_preserves_empty_targets(tmp_path):
    (tmp_path / "train2017").mkdir()
    (tmp_path / "annotations").mkdir()
    for image_id in (1, 2):
        Image.new("RGB", (20, 10)).save(tmp_path / "train2017" / f"{image_id}.png")
    annotations = {
        "images": [{"id": i, "file_name": f"{i}.png"} for i in (1, 2)],
        "categories": [{"id": 7}, {"id": 42}],
        "annotations": [
            {"image_id": 1, "category_id": 7, "bbox": [2, 1, 10, 4], "area": 40, "iscrowd": 0},
            {"image_id": 1, "category_id": 42, "bbox": [0, 0, 8, 8], "area": 64, "iscrowd": 1},
            {"image_id": 2, "category_id": 42, "bbox": [0, 0, 8, 8], "area": 64, "iscrowd": 1},
        ],
    }
    (tmp_path / "annotations" / "instances_train2017.json").write_text(json.dumps(annotations), encoding="utf-8")
    cfg = SemiDETRConfig(data_root=str(tmp_path), image_size=32, exclude_crowd=True)
    dataset = build_labeled_base(cfg)
    _, mixed = dataset[0]
    assert mixed["labels"].tolist() == [0]
    torch.testing.assert_close(mixed["boxes"], torch.tensor([[0.35, 0.3, 0.5, 0.4]]))
    _, empty = dataset[1]
    assert empty["boxes"].shape == (0, 4) and empty["labels"].shape == (0,)
    cfg.exclude_crowd = False
    assert build_labeled_base(cfg)[0][1]["labels"].tolist() == [0, 1]


def test_improved_detr_loss_changes_classification_and_box_terms():
    legacy = build_detr(SemiDETRConfig(num_classes=2, detr_loss_recipe="legacy"))
    improved = build_detr(SemiDETRConfig(num_classes=2, detr_loss_recipe="improved"))
    output = DETROutput(
        torch.tensor([[[0.0, 1.0, 2.0], [1.0, 0.0, 1.0]]]),
        torch.tensor([[[0.4, 0.4, 0.3, 0.3], [0.2, 0.2, 0.1, 0.1]]]),
    )
    targets = [{"labels": torch.tensor([1]), "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]])}]
    matches = [(torch.tensor([0]), torch.tensor([0]))]
    legacy_loss = legacy.criterion(output, targets, matches)
    improved_loss = improved.criterion(output, targets, matches)
    expected_ce = torch.nn.functional.cross_entropy(
        output.pred_logits.flatten(0, 1), torch.tensor([1, 2]), weight=torch.tensor([1.0, 1.0, 0.1])
    )
    torch.testing.assert_close(improved_loss["loss_ce"], expected_ce)
    torch.testing.assert_close(improved_loss["loss_bbox"], 4 * legacy_loss["loss_bbox"])
    torch.testing.assert_close(improved_loss["loss_giou"], legacy_loss["loss_giou"])
    with pytest.raises(ValueError, match="detr_loss_recipe"):
        build_detr(SemiDETRConfig(num_classes=2, detr_loss_recipe="invalid"))


@pytest.mark.parametrize("changed", [{"detr_loss_recipe": "improved"}, {"exclude_crowd": True}])
def test_resume_rejects_changed_loss_or_crowd_config(tmp_path, changed):
    cfg = SemiDETRConfig(
        num_classes=C, batch_labeled=2, num_workers=0, amp=False, total_iters=1, output_dir=str(tmp_path)
    )
    transform = SemiTransform()
    trainer = SemiDETRTrainer(
        SemiDETR(DummyDETR(), cfg), cfg, LabeledDataset(FakeBase(True), transform), None, device="cpu"
    )
    path = trainer.save()
    incompatible = SemiDETRConfig(**{**cfg.__dict__, **changed, "resume": path})
    with pytest.raises(ValueError, match="Resume requires"):
        SemiDETRTrainer(
            SemiDETR(DummyDETR(), incompatible),
            incompatible,
            LabeledDataset(FakeBase(True), transform),
            None,
            device="cpu",
        )


def test_legacy_checkpoint_uses_saved_loss_and_crowd_settings(tmp_path):
    checkpoint = tmp_path / "old.pt"
    cfg = SemiDETRConfig(detr_loss_recipe="improved", exclude_crowd=True)
    with pytest.raises(ValueError, match="detr_loss_recipe"):
        validate_training_config(cfg, {}, checkpoint)
    dump_yaml(cfg, tmp_path / "config.yaml")
    validate_training_config(cfg, {}, checkpoint)
    cfg.exclude_crowd = False
    with pytest.raises(ValueError, match="exclude_crowd"):
        validate_training_config(cfg, {}, checkpoint)


def test_coco_split_is_disjoint_reproducible_and_image_only(tmp_path):
    (tmp_path / "train2017").mkdir()
    (tmp_path / "annotations").mkdir()
    images = []
    for i in range(10):
        name = f"{i}.png"
        Image.new("RGB", (16, 16), color=(i * 20, 0, 0)).save(tmp_path / "train2017" / name)
        images.append({"id": i, "file_name": name})
    annotations = {
        "images": images,
        "categories": [{"id": 7, "name": "object"}],
        "annotations": [{"image_id": i, "category_id": 7, "bbox": [1, 2, 4, 6], "area": 24} for i in range(10)],
    }
    (tmp_path / "annotations" / "instances_train2017.json").write_text(json.dumps(annotations), encoding="utf-8")
    cfg = SemiDETRConfig(data_root=str(tmp_path), image_size=32, labeled_ratio=0.3, split_seed=12)
    labeled, unlabeled = build_datasets(cfg)
    again_labeled, again_unlabeled = build_datasets(cfg)
    assert len(labeled) == 3 and len(unlabeled) == 7
    assert labeled.indices == again_labeled.indices and unlabeled.indices == again_unlabeled.indices
    assert set(labeled.indices).isdisjoint(unlabeled.indices)
    assert set(labeled.indices) | set(unlabeled.indices) == set(range(10))
    cfg.split_seed = 13
    other_labeled, _ = build_datasets(cfg)
    assert labeled.indices != other_labeled.indices
    assert labeled[0][1]["labels"].tolist() == [0]
    with patch.object(COCOLikeDetectionDataset, "_format_detr", side_effect=AssertionError("read annotations")):
        image = unlabeled[0]
    assert image.shape == (3, 32, 32) and image.dtype == torch.uint8

    cfg.labeled_ratio = 1.0
    all_labeled, no_unlabeled = build_datasets(cfg)
    assert len(all_labeled) == 10 and no_unlabeled is None

    for ratio in (0, -0.1, 1.1, 0.01):
        cfg.labeled_ratio = ratio
        with pytest.raises(ValueError, match="labeled_ratio"):
            build_datasets(cfg)


def test_pseudo_labels_contribute_to_student_losses_and_confidence():
    torch.manual_seed(4)
    cfg = SemiDETRConfig(num_classes=C, score_thr=0.0, cqc_enabled=True)
    model = SemiDETR(DummyDETR(), cfg)
    model.init_teacher()
    transform = SemiTransform(flip_p=0)
    raw = collate_unlabeled([UnlabeledDataset(FakeBase(False), transform, True)[i] for i in range(2)])
    unlabeled = transform.unlabeled(raw)
    with torch.no_grad():
        expected = model.teacher.class_probs(model.teacher(unlabeled.weak.images, unlabeled.weak.masks)).max(-1).values

    with patch.object(model.student, "hungarian_match", wraps=model.student.hungarian_match) as matcher:
        losses, stats = model.unsupervised_losses(unlabeled, Stage.SEMI_HYBRID)
    assert matcher.call_count == 1
    assert len(matcher.call_args.args[1]) == 2 * len(unlabeled.strong.images)
    assert stats["pseudo_count"] == expected.numel()
    torch.testing.assert_close(stats["pseudo_confidence_sum"], expected.sum())
    assert stats["pseudo_per_img"] == expected.shape[1]
    assert losses["unsup_loss_o2m_l1"] > 0 and losses["unsup_o2o_loss_o2o_l1"] > 0
    sum(losses.values()).backward()
    assert model.student.box.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.teacher.parameters())

    model.pl_gen.score_thr = 1.0
    empty_losses, empty_stats = model.unsupervised_losses(unlabeled, Stage.SEMI_HYBRID)
    assert empty_stats["pseudo_count"] == 0
    assert empty_stats["pseudo_confidence_sum"] == 0
    assert empty_losses["unsup_loss_o2m_l1"] == 0 and empty_losses["unsup_o2o_loss_o2o_l1"] == 0


def test_small_dataset_rejects_batch_larger_than_dataset():
    with pytest.raises(ValueError, match="fewer than batch size"):
        build_loader(FakeBase(True), 17, SemiDETRConfig(num_workers=0), collate_unlabeled)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Pinned memory requires a CUDA device")
@pytest.mark.parametrize("kind", ["labeled", "unlabeled", "unlabeled_two_strong"])
def test_loader_pins_custom_batch_tensors(kind):
    transform = SemiTransform()
    if kind == "labeled":
        dataset = LabeledDataset(FakeBase(True), transform)
        collate = collate_labeled
    else:
        dataset = UnlabeledDataset(FakeBase(False), transform, two_strong_views=kind == "unlabeled_two_strong")
        collate = collate_unlabeled
    samples = [dataset[i] for i in range(2)]
    expected = collate(samples)
    batch = next(iter(torch.utils.data.DataLoader(samples, batch_size=2, pin_memory=True, collate_fn=collate)))

    def check_view(actual, original):
        assert actual.images.is_pinned() and actual.masks.is_pinned()
        assert actual.images.shape == original.images.shape
        torch.testing.assert_close(actual.masks, original.masks)

    check_view(batch, expected)
    if kind == "labeled":
        assert all(tensor.numel() == 0 or tensor.is_pinned() for target in batch.targets for tensor in target.values())


@pytest.mark.parametrize("split_backward", [True, False])
def test_main_supervised_only_without_unlabeled_data(tmp_path, caplog, split_backward):
    caplog.set_level("INFO")
    cfg = SemiDETRConfig(
        num_classes=C,
        labeled_ratio=1.0,
        batch_labeled=2,
        num_workers=0,
        pin_memory=False,
        amp=False,
        split_backward=split_backward,
        burn_in_iters=0,
        total_iters=2,
        log_interval=1,
        output_dir=str(tmp_path),
    )
    student = DummyDETR()
    before = student.cls.weight.detach().clone()
    with (
        patch("experiments.semi_detr.train.parse_args", return_value=cfg),
        patch("experiments.semi_detr.train.build_datasets", return_value=(FakeBase(True), None)),
        patch("experiments.semi_detr.train.build_detr", return_value=student),
        patch("experiments.semi_detr.train.build_evaluator", return_value=lambda _: {"map": 0.5}),
        patch("torch.cuda.is_available", return_value=False),
    ):
        main()
    output = caplog.text
    assert "unlabeled=0" in output and "burn_in" in output
    assert "semi_o2m" not in output and "pseudo_" not in output
    assert "[eval @ 2 model=student] map=0.5000" in output
    assert not torch.equal(student.cls.weight, before)
    checkpoint = torch.load(tmp_path / "final.pt", map_location="cpu")
    assert checkpoint["it"] == 2 and not checkpoint["teacher_ready"]
    assert (tmp_path / "config.yaml").is_file()
    cfg.resume = str(tmp_path / "final.pt")
    cfg.total_iters = 3
    resumed = SemiDETRTrainer(
        SemiDETR(DummyDETR(), cfg), cfg, LabeledDataset(FakeBase(True), SemiTransform()), None, device="cpu"
    )
    resumed.train()
    assert resumed.it == 3 and not resumed.model.teacher_ready

    checkpoint["teacher_ready"] = True
    semi_checkpoint = tmp_path / "semi.pt"
    torch.save(checkpoint, semi_checkpoint)
    cfg.resume = str(semi_checkpoint)
    with pytest.raises(ValueError, match="semi-supervised checkpoint"):
        SemiDETRTrainer(
            SemiDETR(DummyDETR(), cfg), cfg, LabeledDataset(FakeBase(True), SemiTransform()), None, device="cpu"
        )


def test_real_detr_adapter_trains_all_stages(tmp_path, caplog):
    caplog.set_level("INFO")
    arch = SimpleNamespace(vit_base_res=32, vit_patch_size=16, embed_dim=32, num_layers=1, num_heads=4, num_queries=4)
    cfg = SemiDETRConfig(
        num_classes=C,
        batch_labeled=2,
        batch_unlabeled=2,
        num_workers=0,
        amp=False,
        burn_in_iters=1,
        hybrid_switch_iter=1,
        total_iters=3,
        log_interval=1,
        output_dir=str(tmp_path),
        score_thr=0.0,
    )
    transform = SemiTransform()
    model = SemiDETR(DeTrAdapter(DeTr(num_classes=C, arch=arch)), cfg)
    trainer = SemiDETRTrainer(
        model,
        cfg,
        LabeledDataset(FakeBase(True), transform),
        UnlabeledDataset(FakeBase(False), transform),
        device="cpu",
    )
    trainer.train()
    output = caplog.text
    assert "burn_in" in output and "semi_o2m" in output and "semi_hybrid" in output
    assert "pseudo_confidence=" in output and (tmp_path / "final.pt").exists()
    assert all(torch.isfinite(p).all() for p in model.student.parameters())


DEFORMABLE_ARCH = dict(
    vit_base_res=32,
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


def test_deformable_adapter_exposes_aux_outputs_and_supervises_them():
    adapter = DeTrAdapter(DeTr(num_classes=C, arch=SimpleNamespace(**DEFORMABLE_ARCH))).train()
    images = torch.randn(2, 3, 32, 32)
    output = adapter(images)
    assert len(output.aux_outputs) == 1 and output.query_embeds.shape == (2, 4, 32)
    head, tail = output.split(1)  # aux outputs follow the batch split used for the two strong views
    assert head.aux_outputs[0]["pred_boxes"].shape[0] == 1 and tail.aux_outputs[0]["pred_logits"].shape[0] == 1
    targets = [
        {"labels": torch.tensor([1]), "boxes": torch.tensor([[0.5, 0.5, 0.3, 0.3]])},
        {"labels": torch.zeros(0, dtype=torch.long), "boxes": torch.zeros(0, 4)},
    ]
    losses = adapter.criterion(output, targets)
    assert set(losses) == {"loss_ce", "loss_bbox", "loss_giou", "loss_aux"}
    sum(losses.values()).backward()
    assert adapter.detr.decoder.layers[0].cross_attn.value_proj.weight.grad is not None
    assert not adapter.eval()(images).aux_outputs  # evaluation and the teacher use the final layer only


def test_deformable_detr_adapter_trains_all_stages(tmp_path, caplog):
    caplog.set_level("INFO")
    cfg = SemiDETRConfig(
        num_classes=C,
        batch_labeled=2,
        batch_unlabeled=2,
        num_workers=0,
        amp=False,
        burn_in_iters=1,
        hybrid_switch_iter=1,
        total_iters=3,
        log_interval=1,
        output_dir=str(tmp_path),
        score_thr=0.0,
    )
    transform = SemiTransform()
    model = SemiDETR(DeTrAdapter(DeTr(num_classes=C, arch=SimpleNamespace(**DEFORMABLE_ARCH))), cfg)
    trainer = SemiDETRTrainer(
        model,
        cfg,
        LabeledDataset(FakeBase(True), transform),
        UnlabeledDataset(FakeBase(False), transform),
        device="cpu",
    )
    trainer.train()
    output = caplog.text
    assert "semi_hybrid" in output and "sup_loss_aux" in output and (tmp_path / "final.pt").exists()
    assert all(torch.isfinite(p).all() for p in model.student.parameters())
    groups = {g["lr_scale"]: g["lr"] for g in trainer.opt.param_groups}
    assert groups[0.1] == pytest.approx(groups[1.0] * 0.1)  # sampling offsets / reference points


def test_config_builds_deformable_adapter_and_standard_by_default():
    assert not DeTrAdapter.from_config(SemiDETRConfig(num_classes=C)).detr.deformable
    adapter = DeTrAdapter.from_config(SemiDETRConfig(num_classes=C, detr_attention="deformable", deformable_levels=1))
    assert adapter.detr.deformable and adapter.detr.arch.deformable_levels == 1
    with pytest.raises(ValueError, match="attention"):
        DeTrAdapter.from_config(SemiDETRConfig(num_classes=C, detr_attention="sparse"))


def test_evaluation_interval_model_selection_and_mode(tmp_path, caplog):
    caplog.set_level("INFO")
    cfg = SemiDETRConfig(
        num_classes=C,
        batch_labeled=2,
        batch_unlabeled=2,
        num_workers=0,
        pin_memory=False,
        amp=False,
        burn_in_iters=2,
        total_iters=5,
        eval_interval=2,
        log_interval=10,
        output_dir=str(tmp_path),
        score_thr=1.0,
        cqc_enabled=False,
    )
    model = SemiDETR(DummyDETR(), cfg)
    calls = []

    def evaluate(net):
        assert not net.training and not torch.is_grad_enabled()
        calls.append(net)
        return {"map": 0.5}

    tf = SemiTransform()
    trainer = SemiDETRTrainer(
        model,
        cfg,
        LabeledDataset(FakeBase(True), tf),
        UnlabeledDataset(FakeBase(False), tf, False),
        device="cpu",
        evaluator=evaluate,
    )
    trainer.train()
    assert calls == [model.student, model.teacher, model.teacher]
    assert model.student.training and not model.teacher.training
    output = caplog.text
    assert "[eval @ 2 model=student]" in output
    assert "[eval @ 4 model=teacher]" in output and "[eval @ 5 model=teacher]" in output


def test_coco_evaluation_uses_category_ids_and_original_image_sizes(tmp_path, caplog):
    caplog.set_level("INFO")
    (tmp_path / "val2017").mkdir()
    (tmp_path / "annotations").mkdir()
    images = []
    annotations = []
    for image_id, (width, height, color, category) in enumerate([(40, 20, 0, 7), (20, 40, 255, 42)], start=1):
        file_name = f"{image_id}.png"
        Image.new("RGB", (width, height), color=(color, color, color)).save(tmp_path / "val2017" / file_name)
        images.append({"id": image_id, "file_name": file_name, "width": width, "height": height})
        annotations.append(
            {
                "id": image_id,
                "image_id": image_id,
                "category_id": category,
                "bbox": [width * 0.25, height * 0.2, width * 0.5, height * 0.4],
                "area": width * height * 0.2,
                "iscrowd": 0,
            }
        )
    data = {"images": images, "categories": [{"id": 7}, {"id": 42}], "annotations": annotations}
    (tmp_path / "annotations" / "instances_val2017.json").write_text(json.dumps(data), encoding="utf-8")
    cfg = SemiDETRConfig(
        data_root=str(tmp_path),
        num_classes=2,
        image_size=32,
        eval_batch_size=1,
        num_workers=0,
        pin_memory=False,
        amp=False,
    )
    evaluator = COCOEvaluator(cfg, [7, 42])

    class FixedDetector(torch.nn.Module):
        def __init__(self, shift=0.0, empty=False):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))
            self.shift, self.empty = shift, empty

        def forward(self, images):
            bright = images[:, 0, 0, 0] > 0
            logits = torch.stack((~bright, bright, torch.zeros_like(bright)), dim=-1).float() * 10
            boxes = images.new_tensor([0.5 + self.shift, 0.4, 0.5, 0.4]).expand(len(images), 1, 4)
            return DETROutput(logits[:, None][:, : 0 if self.empty else 1], boxes[:, : 0 if self.empty else 1])

        def class_probs(self, output):
            return output.pred_logits.softmax(-1)[..., :-1]

    assert evaluator(FixedDetector())["map"] == pytest.approx(1.0)
    assert evaluator(FixedDetector(shift=0.3))["map50"] == 0
    assert evaluator(FixedDetector(empty=True))["map"] == 0
    with pytest.raises(ValueError, match="category IDs"):
        COCOEvaluator(cfg, [7, 43])

    (tmp_path / "train2017").mkdir()
    for image in images:
        with Image.open(tmp_path / "val2017" / image["file_name"]) as val_image:
            val_image.save(tmp_path / "train2017" / image["file_name"])
    (tmp_path / "annotations" / "instances_train2017.json").write_text(json.dumps(data), encoding="utf-8")
    cfg.labeled_ratio = 1.0
    cfg.batch_labeled = 2
    cfg.total_iters = 1
    cfg.eval_interval = 1
    cfg.output_dir = str(tmp_path / "run")
    arch = SimpleNamespace(vit_base_res=32, vit_patch_size=16, embed_dim=32, num_layers=1, num_heads=4, num_queries=4)
    with (
        patch("experiments.semi_detr.train.parse_args", return_value=cfg),
        patch("experiments.semi_detr.train.build_detr", return_value=DeTrAdapter(DeTr(num_classes=2, arch=arch))),
        patch("torch.cuda.is_available", return_value=False),
    ):
        main()
    assert "[eval @ 1 model=student] map=" in caplog.text
    assert (tmp_path / "run" / "final.pt").exists()


@pytest.mark.parametrize("threshold,confidence", [(0.0, "pseudo_confidence=0."), (1.0, "pseudo_confidence=n/a")])
def test_confidence_logged_on_final_iteration(tmp_path, caplog, threshold, confidence):
    caplog.set_level("INFO")
    cfg = SemiDETRConfig(
        num_classes=C,
        batch_labeled=2,
        batch_unlabeled=2,
        num_workers=0,
        amp=False,
        burn_in_iters=0,
        total_iters=1,
        log_interval=10,
        output_dir=str(tmp_path),
        score_thr=threshold,
        cqc_enabled=False,
    )
    transform = SemiTransform()
    trainer = SemiDETRTrainer(
        SemiDETR(DummyDETR(), cfg),
        cfg,
        LabeledDataset(FakeBase(True), transform),
        UnlabeledDataset(FakeBase(False), transform, False),
        device="cpu",
    )
    trainer.train()
    output = caplog.text
    assert "pseudo_per_img=" in output and "pseudo_count=" in output and confidence in output


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
