"""Edge-case tests for the reusable components.

Run with ``python experiments/semi_detr/test_components.py`` or pytest.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from components.semi_detr.consistency import cqc_loss
from components.semi_detr.losses import OneToManyLoss
from components.semi_detr.matching import one_to_many_assign
from components.semi_detr.pseudo_labels import gmm_low_cost_mask
from components.semi_detr.semi_detr import SemiDETR
from components.semi_detr.semi_detr_data import LabeledDataset, UnlabeledDataset
from components.semi_detr.semi_detr_defs import DETROutput, SemiDETRConfig
from components.semi_detr.semi_detr_transform import SemiTransform
from experiments.semi_detr.semi_detr_trainer import SemiDETRTrainer
from experiments.semi_detr.smoke_test import C, DummyDETR, FakeBase
from experiments.semi_detr.train import build_labeled_base, build_unlabeled_base, parse_args
from PIL import Image


def test_assignment_and_consistency_edges():
    costs = torch.tensor([[0.1, 0.2], [0.3, 0.05], [0.9, 0.9], [0.4, 0.6]])
    ((queries, targets),) = one_to_many_assign([costs], 2)
    assert dict(zip(queries.tolist(), targets.tolist())) == {0: 0, 1: 1}
    ((queries, _),) = one_to_many_assign([torch.zeros(4, 0)], 2)
    assert len(queries) == 0

    embeddings = torch.randn(1, 6, 8, requires_grad=True)
    matches = [(torch.tensor([0, 1, 2]), torch.tensor([0, 1, 2]))]
    loss = cqc_loss(embeddings, embeddings.detach(), matches, matches)
    loss.backward()
    assert loss.detach() < 0.5
    empty = (torch.empty(0, dtype=torch.long),) * 2
    zero_loss = cqc_loss(embeddings, embeddings, [empty], matches)
    assert zero_loss.requires_grad and zero_loss.detach() == 0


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


def test_plm_trainer_resume_and_cli():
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
        ["train.py", "--detr-variant", "M", "--amp", "false", "--score-thr", "0.5", "--resume", "a.pt"],
    ):
        args = parse_args()
    assert args.detr_variant == "M" and args.amp is False and args.score_thr == 0.5 and args.resume == "a.pt"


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
        assert 0 <= unlabeled_image.min() <= unlabeled_image.max() <= 1


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
