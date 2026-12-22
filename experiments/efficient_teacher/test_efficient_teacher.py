"""Unit tests (CPU, no dataset needed): python -m pytest experiments/efficient_teacher/test_efficient_teacher.py"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
import torch
from components.cnn.yolo import YOLOv8, YOLOVariant, _decode_scale
from components.efficient_teacher.augmentation import drop_erased_boxes, flip_pseudo_boxes, strong_view
from components.efficient_teacher.efficient_teacher import EfficientTeacher
from components.efficient_teacher.efficient_teacher_defs import EfficientTeacherConfig
from components.efficient_teacher.losses import ciou_loss, unsupervised_loss
from components.efficient_teacher.pseudo_labels import generate_pseudo_labels
from torch.utils.data import Dataset
from torchvision.ops import complete_box_iou_loss

from experiments.efficient_teacher.efficient_teacher_trainer import EfficientTeacherTrainer
from experiments.efficient_teacher.train import load_initial_weights
from experiments.supervised_baselines.yolo.yolo import _assign_cells, compute_yolo_loss

CLASSES = 3


def heads(batch: int = 2, logit: float = -6.9) -> tuple[torch.Tensor, ...]:
    """Raw outputs of the three scales for a 160 px image; objectness and classes at ``logit``."""
    out = []
    for size in (20, 10, 5):
        p = torch.zeros(batch, CLASSES + 5, size, size)
        p[:, 4:] = logit
        out.append(p)
    return tuple(out)


def box(batch: int, score: float, obj: float | None = None, cls: int = 1) -> list[float]:
    return [batch, 0.5, 0.5, 0.2, 0.2, cls, score, score if obj is None else obj]


def loss_of(predictions, rows, obj_box_threshold: float = 0.99) -> dict[str, torch.Tensor]:
    pseudo = torch.tensor(rows).reshape(-1, 8)
    return unsupervised_loss(predictions, pseudo, CLASSES, _assign_cells, 0.6, obj_box_threshold)


def test_pseudo_labels_decode_one_confident_cell():
    predictions = heads(logit=-20.0)
    predictions[1][1, 4, 3, 7] = 4.0  # objectness
    predictions[1][1, 5 + 2, 3, 7] = 4.0  # class 2
    pseudo = generate_pseudo_labels(predictions, CLASSES, score_threshold=0.1, iou_threshold=0.65)
    assert pseudo.shape == (1, 8)
    batch, cx, cy, w, h, cls, score, obj = pseudo[0].tolist()
    x1, y1, x2, y2 = _decode_scale(predictions[1].permute(0, 2, 3, 1))[1, 3, 7].clamp(0, 1).tolist()
    assert (batch, cls) == (1, 2)
    assert (cx, cy, w, h) == pytest.approx(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
    assert obj == pytest.approx(torch.tensor(4.0).sigmoid().item())
    assert score == pytest.approx(obj * obj)


def test_ciou_matches_torchvision():
    torch.manual_seed(0)
    xy = torch.rand(2, 500, 2)
    boxes, targets = torch.cat((xy, xy + torch.rand(2, 500, 2) * 0.5 + 1e-3), -1)
    ours, reference = boxes.clone().requires_grad_(), boxes.clone().requires_grad_()
    a = ciou_loss(ours, targets)
    b = complete_box_iou_loss(reference, targets, reduction="none")
    torch.testing.assert_close(a, b)
    a.sum().backward()
    b.sum().backward()
    torch.testing.assert_close(ours.grad, reference.grad)


def test_batched_nms_keeps_images_and_classes_apart():
    predictions = heads(batch=3, logit=-20.0)
    for image, _cls in ((0, 0), (2, 0), (2, 1)):  # the same cell: must not suppress each other
        predictions[1][image, 4, 3, 7] = 4.0
    predictions[1][0, 5, 3, 7] = predictions[1][2, 5, 3, 7] = 4.0
    predictions[1][2, 6, 3, 8] = predictions[1][2, 4, 3, 8] = 4.0  # neighbor cell, class 1
    pseudo = generate_pseudo_labels(predictions, CLASSES, 0.1, 0.65)
    assert sorted((int(r[0]), int(r[5])) for r in pseudo) == [(0, 0), (2, 0), (2, 1)]
    assert generate_pseudo_labels(predictions, CLASSES, 0.1, 0.65, max_det=1)[:, 0].tolist() == [0, 2]


def test_no_pseudo_labels_gives_zero_loss_with_graph():
    predictions = tuple(p.requires_grad_() for p in heads())
    losses = loss_of(predictions, [])
    assert all(v.item() == 0 for v in losses.values())
    sum(losses.values()).backward()


def test_uncertain_boxes_train_objectness_only():
    losses = loss_of(heads(), [box(0, 0.3)])
    assert losses["u_obj"] > 0
    assert losses["u_cls"] == 0 and losses["u_box"] == 0
    assert loss_of(heads(), [box(0, 0.3, obj=0.995)])["u_box"] > 0


@pytest.mark.parametrize("rows", [[box(i, 0.3) for i in range(16)], [box(0, 0.9)]])
def test_few_reliable_boxes_do_not_blow_up_the_loss(rows):
    """Regression: dividing by the number of reliable cells alone gave an objectness loss above 200 per 16 images."""
    predictions = []
    for size in (80, 40, 20):
        p = torch.zeros(16, CLASSES + 5, size, size)
        p[:, 4:] = -6.9
        predictions.append(p)
    assert sum(loss_of(tuple(predictions), rows).values()) < 20


def test_images_without_pseudo_boxes_are_not_pushed_to_background():
    predictions = tuple(p.requires_grad_() for p in heads(logit=0.0))
    loss_of(predictions, [box(0, 0.9)])["u_obj"].backward()
    assert all(p.grad[1].abs().sum() == 0 for p in predictions)


def test_flip_and_erase():
    pseudo = torch.tensor([box(0, 0.9), box(1, 0.9)])
    pseudo[:, 1] = 0.25
    assert flip_pseudo_boxes(pseudo, torch.tensor([True, False]))[:, 1].tolist() == [0.75, 0.25]
    erased = torch.zeros(2, 100, 100, dtype=torch.bool)
    erased[0, :, :50] = True  # covers the first box completely
    assert drop_erased_boxes(pseudo, erased)[:, 0].tolist() == [1]
    images = torch.randint(0, 256, (2, 3, 32, 32), dtype=torch.uint8)
    original = images.clone()
    strong, flip, mask = strong_view(images)
    assert strong.shape == images.shape and flip.shape == (2,) and mask.shape == (2, 32, 32)
    assert torch.equal(images, original)


def config(tmp_path, **kwargs) -> EfficientTeacherConfig:
    values = dict(
        model="yolo",
        num_classes=CLASSES,
        batch_labeled=2,
        batch_unlabeled=2,
        num_workers=0,
        burn_in_iters=2,
        total_iters=4,
        warmup_iters=1,
        ckpt_interval=2,
        log_interval=1,
        amp=False,
        tau_low=1e-6,
        tau_high=1e-5,
        output_dir=str(tmp_path),
    )
    return EfficientTeacherConfig(**{**values, **kwargs})


class Labeled(Dataset):
    def __len__(self):
        return 4

    def __getitem__(self, i):
        image = torch.randint(0, 256, (3, 64, 64), dtype=torch.uint8)
        return image, torch.tensor([[0.5, 0.5, 0.4, 0.4, 1.0]]), i


class Unlabeled(Dataset):
    def __len__(self):
        return 4

    def __getitem__(self, i):
        return torch.randint(0, 256, (3, 64, 64), dtype=torch.uint8)


def build(cfg: EfficientTeacherConfig) -> EfficientTeacher:
    student = YOLOv8.from_variant(YOLOVariant.S, num_classes=CLASSES)
    return EfficientTeacher(student, cfg, compute_yolo_loss, _assign_cells)


def test_ema_follows_the_ramp(tmp_path):
    model = build(config(tmp_path, ema_decay=0.9, ema_tau=1.0))
    name, parameter = next(iter(model.student.named_parameters()))
    before = model.teacher.state_dict()[name].clone()
    with torch.no_grad():
        parameter.add_(1.0)
    model.update_teacher()
    decay = 0.9 * (1 - math.exp(-1))
    torch.testing.assert_close(model.teacher.state_dict()[name], before + (1 - decay))


def test_train_checkpoint_resume_and_initial_weights(tmp_path):
    torch.manual_seed(0)
    cfg = config(tmp_path)
    trainer = EfficientTeacherTrainer(build(cfg), cfg, Labeled(), Unlabeled(), device="cpu")
    trainer.train()
    assert trainer.model.ema_updates == 4  # updated in burn-in as well

    resumed = config(tmp_path, resume=str(tmp_path / "iter_0000002.pt"))
    trainer = EfficientTeacherTrainer(build(resumed), resumed, Labeled(), Unlabeled(), device="cpu")
    assert (trainer.it, trainer.model.ema_updates) == (2, 2)
    trainer.train()

    # both checkpoint formats: ours and the one of the YOLO script (EMA weights, distillation adapter keys)
    student = YOLOv8.from_variant(YOLOVariant.S, num_classes=CLASSES)
    load_initial_weights(student, str(tmp_path / "final.pt"))
    state = dict(student.state_dict())
    torch.save(
        {"ema_state_dict": {**state, "backbone.teacher_adapter.0.weight": torch.zeros(1)}}, tmp_path / "yolo.pth"
    )
    load_initial_weights(student, str(tmp_path / "yolo.pth"))


def test_channels_last_matches_the_gpu_path(tmp_path):
    cfg = config(tmp_path, burn_in_iters=0, total_iters=1)
    model = build(cfg).to(memory_format=torch.channels_last)
    images = torch.randn(2, 3, 64, 64).contiguous(memory_format=torch.channels_last)
    targets = torch.tensor([[0, 0.5, 0.5, 0.4, 0.4, 1]])
    losses, stats = model(images, targets, torch.randint(0, 256, (2, 3, 64, 64), dtype=torch.uint8))
    sum(losses.values()).backward()
    model.update_teacher()
    assert stats["reliable_per_img"] > 0


def test_diverged_loss_is_not_saved(tmp_path):
    cfg = config(tmp_path)
    model = build(cfg)
    model.supervised_loss = lambda predictions, *_: predictions[0].sum() * float("nan")
    trainer = EfficientTeacherTrainer(model, cfg, Labeled(), None, device="cpu")
    with pytest.raises(FloatingPointError):
        trainer.train()
    assert not list(tmp_path.glob("*.pt"))
