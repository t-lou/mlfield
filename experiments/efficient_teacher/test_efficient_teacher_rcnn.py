"""CPU tests of the Faster R-CNN variant: python -m pytest experiments/efficient_teacher/test_efficient_teacher_rcnn.py"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
import torch
from components.efficient_teacher.efficient_teacher_defs import EfficientTeacherConfig
from components.efficient_teacher.two_stage import (
    EfficientTeacherRCNN,
    detections_to_pseudo,
    enable_ignore_regions,
    pseudo_to_targets,
)
from torchvision.models.detection.roi_heads import RoIHeads
from torchvision.models.detection.rpn import RegionProposalNetwork

from experiments.efficient_teacher import train as et_train
from experiments.supervised_baselines.fast_rcnn.fast_rcnn_model import FastRCNNConfig, build_fast_rcnn
from experiments.supervised_baselines.fast_rcnn.test_fast_rcnn import _make_coco

SIZE = 96


def tiny_model() -> torch.nn.Module:
    return build_fast_rcnn(FastRCNNConfig(num_classes=3, backbone="resnet18", image_size=SIZE, trainable_layers=5))


def config(tmp_path, **kwargs) -> EfficientTeacherConfig:
    values = dict(
        num_classes=3,
        backbone="resnet18",
        pretrained_backbone=False,
        image_size=SIZE,
        batch_labeled=2,
        batch_unlabeled=2,
        num_workers=0,
        burn_in_iters=1,
        total_iters=3,
        warmup_iters=1,
        ckpt_interval=2,
        eval_interval=3,
        log_interval=1,
        eval_batch_size=2,
        amp=False,
        tau_low=0.05,
        tau_high=0.2,
        output_dir=str(tmp_path / "run"),
        labeled_ratio=0.5,
    )
    return EfficientTeacherConfig(**{**values, **kwargs})


def test_detector_dependent_defaults_are_resolved():
    assert EfficientTeacherConfig().model == "fast_rcnn"
    frcnn = EfficientTeacherConfig().resolved()
    assert (frcnn.weight_decay, frcnn.nms_iou_threshold, frcnn.batch_labeled) == (1e-4, 0.5, 8)
    yolo = EfficientTeacherConfig(model="yolo", weight_decay=1e-3).resolved()
    assert (yolo.weight_decay, yolo.nms_iou_threshold, yolo.batch_labeled) == (1e-3, 0.65, 16)  # explicit wins
    with pytest.raises(ValueError):
        EfficientTeacherConfig(model="detr")


def test_pseudo_boxes_round_trip_and_split():
    detections = [
        {  # reliable, uncertain, hairline box
            "boxes": torch.tensor([[10.0, 20.0, 50.0, 60.0], [0.0, 0.0, 30.0, 30.0], [40.0, 40.0, 40.2, 70.0]]),
            "scores": torch.tensor([0.9, 0.3, 0.8]),
            "labels": torch.tensor([3, 1, 2]),
        },
        {"boxes": torch.zeros(0, 4), "scores": torch.zeros(0), "labels": torch.zeros(0, dtype=torch.long)},
    ]
    pseudo = detections_to_pseudo(detections, height=100, width=200)
    assert pseudo.shape == (3, 8) and pseudo[0, 5] == 2 and pseudo[0, 0] == 0  # labels become 0-based again
    targets = pseudo_to_targets(pseudo, batch_size=2, height=100, width=200, tau_high=0.6)
    torch.testing.assert_close(targets[0]["boxes"], torch.tensor([[10.0, 20.0, 50.0, 60.0]]))
    assert targets[0]["labels"].tolist() == [3]  # torchvision labels: background is 0
    torch.testing.assert_close(targets[0]["ignore_boxes"], torch.tensor([[0.0, 0.0, 30.0, 30.0]]))
    assert targets[1]["boxes"].shape == (0, 4) and targets[1]["ignore_boxes"].shape == (0, 4)


def test_ignore_regions_only_turn_background_into_ignore():
    torch.manual_seed(0)
    plain, model = tiny_model().train(), tiny_model().train()
    model.load_state_dict(plain.state_dict())
    enable_ignore_regions(model, ignore_iou=0.5)
    assert type(model.rpn) is not RegionProposalNetwork and type(model.roi_heads) is not RoIHeads
    assert all(torch.equal(a, b) for a, b in zip(plain.state_dict().values(), model.state_dict().values()))

    anchors = [torch.tensor([[0.0, 0.0, 32.0, 32.0], [2.0, 2.0, 34.0, 34.0], [60.0, 60.0, 90.0, 90.0]])]
    gt = torch.tensor([[60.0, 60.0, 90.0, 90.0]])
    ignore = torch.tensor([[0.0, 0.0, 32.0, 32.0]])
    base = {"boxes": gt, "labels": torch.tensor([1])}
    without, _ = model.rpn.assign_targets_to_anchors(anchors, [base])
    with_ignore, _ = model.rpn.assign_targets_to_anchors(anchors, [{**base, "ignore_boxes": ignore}])
    assert without[0].tolist() == [0.0, 0.0, 1.0]
    assert with_ignore[0].tolist() == [-1.0, -1.0, 1.0]  # the positive anchor stays positive
    reference, _ = plain.rpn.assign_targets_to_anchors(anchors, [base])
    assert torch.equal(reference[0], without[0])  # without ignore boxes the behavior is torchvision's

    model.roi_heads._ignore_boxes = [ignore]
    _, labels = model.roi_heads.assign_targets_to_proposals(anchors, [gt], [torch.tensor([2])])
    assert labels[0].tolist() == [-1, -1, 2]
    model.roi_heads._ignore_boxes = [torch.zeros(0, 4)]
    _, labels = model.roi_heads.assign_targets_to_proposals(anchors, [gt], [torch.tensor([2])])
    assert labels[0].tolist() == [0, 0, 2]


def test_uncertain_box_removes_background_samples_from_the_loss():
    """Only uncertain boxes: no foreground anywhere, so every sampled RoI is background unless it is ignored."""
    torch.manual_seed(0)
    model = tiny_model().train()
    enable_ignore_regions(model, ignore_iou=0.01)
    image = [torch.rand(3, SIZE, SIZE)]
    target = {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)}
    seen = []
    original = model.roi_heads.subsample
    model.roi_heads.subsample = lambda labels: seen.append([int((x == -1).sum()) for x in labels]) or original(labels)
    everything = torch.tensor([[0.0, 0.0, float(SIZE), float(SIZE)]])
    model(image, [{**target, "ignore_boxes": everything}])
    model(image, [target])
    assert seen[0][0] > 0 and seen[1][0] == 0


def test_forward_burn_in_and_ssod_with_and_without_box_loss(tmp_path):
    torch.manual_seed(0)
    labeled = [torch.rand(3, SIZE, SIZE) for _ in range(2)]
    targets = [{"boxes": torch.tensor([[10.0, 10.0, 60.0, 70.0]]), "labels": torch.tensor([2])} for _ in range(2)]
    unlabeled = torch.randint(0, 256, (2, 3, SIZE, SIZE), dtype=torch.uint8)

    model = EfficientTeacherRCNN(tiny_model(), config(tmp_path)).train()
    losses, stats = model(labeled, targets)
    assert set(losses) == {"sup_loss_classifier", "sup_loss_box_reg", "sup_loss_objectness", "sup_loss_rpn_box_reg"}
    assert stats == {}

    losses, stats = model(labeled, targets, unlabeled)
    assert "unsup_loss_classifier" in losses and "unsup_loss_objectness" in losses
    assert "unsup_loss_box_reg" not in losses and "unsup_loss_rpn_box_reg" not in losses
    assert stats["reliable_per_img"] + stats["uncertain_per_img"] > 0  # random weights score ~1/(classes + 1)
    sum(losses.values()).backward()
    assert not any(p.grad is not None for p in model.teacher.parameters())
    assert any(p.grad is not None for p in model.student.parameters())

    boxed = EfficientTeacherRCNN(tiny_model(), config(tmp_path, unsup_box_loss=True)).train()
    losses, _ = boxed(labeled, targets, unlabeled)
    assert "unsup_loss_box_reg" in losses and "unsup_loss_rpn_box_reg" in losses


def test_teacher_uses_the_thresholds_and_is_the_ema(tmp_path):
    model = EfficientTeacherRCNN(
        tiny_model(), config(tmp_path, ema_decay=0.9, ema_tau=1.0, nms_iou_threshold=0.4, tau_low=0.07)
    )
    assert model.teacher.roi_heads.score_thresh == 0.07 and model.teacher.roi_heads.nms_thresh == 0.4
    assert model.student.roi_heads.score_thresh != 0.07  # the student keeps its own inference settings
    name, parameter = next((n, p) for n, p in model.student.named_parameters() if p.requires_grad)
    before = model.teacher.state_dict()[name].clone()
    with torch.no_grad():
        parameter.add_(1.0)
    model.update_teacher()
    torch.testing.assert_close(model.teacher.state_dict()[name], before + (1 - 0.9 * (1 - torch.tensor(-1.0).exp())))
    assert not model.train().teacher.training


def test_training_run_checkpoint_and_evaluation(tmp_path):
    torch.manual_seed(0)
    _make_coco(tmp_path / "coco", images_per_split=4)
    cfg = config(tmp_path, data_root=str(tmp_path / "coco"), unsup_box_loss=True)
    cfg = cfg.resolved()
    labeled, unlabeled = et_train.build_datasets(cfg)
    assert len(labeled) == 2 and len(unlabeled) == 2
    model = et_train.build_model(cfg)
    trainer = et_train.build_trainer(cfg, model, labeled, unlabeled)
    trainer.train()
    assert model.ema_updates == 3
    assert (Path(cfg.output_dir) / "final.pt").exists()

    # the evaluated EMA network loads into a plain detector of the same architecture
    checkpoint = torch.load(Path(cfg.output_dir) / "final.pt", map_location="cpu", weights_only=False)
    plain = build_fast_rcnn(et_train.frcnn_config(cfg), load_pretrained=False)
    plain.load_state_dict(checkpoint["model_state_dict"])
    metrics = trainer.evaluator(model.teacher)
    assert 0.0 <= metrics["ap"] <= 1.0

    resumed = config(tmp_path, data_root=str(tmp_path / "coco"), resume=str(Path(cfg.output_dir) / "iter_0000002.pt"))
    again = et_train.build_trainer(resumed.resolved(), et_train.build_model(resumed.resolved()), labeled, unlabeled)
    assert (again.it, again.model.ema_updates) == (2, 2)


def test_initial_weights_from_the_supervised_checkpoint(tmp_path):
    from dataclasses import asdict

    from components.utils.checkpoint_io import save_checkpoint

    rcnn_cfg = FastRCNNConfig(num_classes=3, backbone="resnet18", image_size=SIZE, trainable_layers=5)
    source = build_fast_rcnn(rcnn_cfg)
    save_checkpoint(tmp_path / "frcnn.pth", asdict(rcnn_cfg), model=source.state_dict())
    cfg = config(tmp_path, init_checkpoint=str(tmp_path / "frcnn.pth")).resolved()
    student = et_train.build_model(cfg).student
    for key, value in source.state_dict().items():
        assert torch.equal(student.state_dict()[key], value)
    with pytest.raises(ValueError, match="num_classes"):
        et_train.build_model(config(tmp_path, init_checkpoint=str(tmp_path / "frcnn.pth"), num_classes=5).resolved())


def test_pseudo_boxes_follow_the_mirrored_student_view(tmp_path, monkeypatch):
    from components.efficient_teacher import two_stage

    fixed = torch.tensor([[0, 0.25, 0.5, 0.2, 0.4, 1, 0.9, 1.0], [1, 0.25, 0.5, 0.2, 0.4, 1, 0.9, 1.0]])
    seen = []
    original = two_stage.pseudo_to_targets
    monkeypatch.setattr(two_stage, "detections_to_pseudo", lambda *_: fixed.clone())
    monkeypatch.setattr(
        two_stage,
        "strong_view",
        lambda images, normalized=True: (
            images.float() / 255,
            torch.tensor([True, False]),  # only the first image is mirrored
            torch.zeros(2, SIZE, SIZE, dtype=torch.bool),
        ),
    )
    monkeypatch.setattr(two_stage, "pseudo_to_targets", lambda pseudo, *a: seen.append(pseudo) or original(pseudo, *a))
    model = EfficientTeacherRCNN(tiny_model(), config(tmp_path)).train()
    labeled = [torch.rand(3, SIZE, SIZE)]
    targets = [{"boxes": torch.tensor([[10.0, 10.0, 60.0, 70.0]]), "labels": torch.tensor([1])}]
    model(labeled, targets, torch.randint(0, 256, (2, 3, SIZE, SIZE), dtype=torch.uint8))
    assert seen[0][:, 1].tolist() == pytest.approx([0.75, 0.25])
