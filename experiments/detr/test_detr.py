from unittest.mock import patch

import pytest
import torch
from experiments.detr.detr import (
    DeTr,
    HungarianMatcher,
    SetCriterion,
    _abs_xywh_to_norm_cxcywh,
    _restore_training_state,
    box_cxcywh_to_xyxy,
    generalized_box_iou,
    generalized_box_iou_loss,
    train,
)


def test_paired_giou_preserves_loss_and_gradients_without_pairwise_matrix():
    torch.manual_seed(3)
    pred = torch.rand(100, 4, requires_grad=True)
    target = torch.rand(100, 4)
    target[0] = 0
    expected = 1 - generalized_box_iou(box_cxcywh_to_xyxy(pred), box_cxcywh_to_xyxy(target)).diag().mean()
    expected_gradient = torch.autograd.grad(expected, pred)[0]
    with patch("experiments.detr.detr.generalized_box_iou", side_effect=AssertionError("pairwise allocation")):
        actual = generalized_box_iou_loss(pred, target)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, pred)[0], expected_gradient)


def test_matching_disables_autograd_but_detection_loss_backpropagates():
    logits = torch.tensor([[[8.0, -8.0, -8.0], [-8.0, 8.0, -8.0]]], requires_grad=True)
    boxes = torch.tensor([[[0.2, 0.2, 0.1, 0.1], [0.8, 0.8, 0.2, 0.2]]], requires_grad=True)
    targets = [{"boxes": boxes.detach()[0].flip(0), "labels": torch.tensor([1, 0])}]
    matcher = HungarianMatcher()
    original_cdist = torch.cdist

    def cdist(*args, **kwargs):
        assert not torch.is_grad_enabled()
        return original_cdist(*args, **kwargs)

    with patch("experiments.detr.detr.torch.cdist", side_effect=cdist):
        indices = matcher(logits, boxes, targets)
    assert indices[0][0].tolist() == [0, 1]
    assert indices[0][1].tolist() == [1, 0]
    loss = SetCriterion(2, matcher)({"pred_logits": logits, "pred_boxes": boxes}, targets)["loss"]
    loss.backward()
    assert torch.isfinite(loss) and logits.grad is not None and boxes.grad is not None
    empty = [{"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.long)}]
    losses = SetCriterion(2, matcher)({"pred_logits": logits, "pred_boxes": boxes}, empty)
    assert losses["loss_bbox"] == 0 and losses["loss_giou"] == 0
    assert torch.isfinite(losses["loss"])


def test_gradient_checkpointing_preserves_predictions_and_parameter_gradients():
    torch.manual_seed(5)
    ordinary = DeTr(num_classes=2).train()
    checkpointed = DeTr(num_classes=2, gradient_checkpointing=True).train()
    checkpointed.load_state_dict(ordinary.state_dict())
    images = torch.randn(2, 3, 32, 32)
    torch.manual_seed(7)
    expected, _ = ordinary(images)
    (expected["pred_logits"].square().mean() + expected["pred_boxes"].sum()).backward()
    torch.manual_seed(7)
    actual, _ = checkpointed(images)
    (actual["pred_logits"].square().mean() + actual["pred_boxes"].sum()).backward()
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key])
    for (name, parameter), (_, other) in zip(ordinary.named_parameters(), checkpointed.named_parameters()):
        assert parameter.grad is not None, name
        torch.testing.assert_close(parameter.grad, other.grad)


def test_resume_restores_exact_optimizer_and_cosine_schedule(tmp_path):
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
    for _ in range(3):
        optimizer.zero_grad()
        model(torch.ones(1, 2)).sum().backward()
        optimizer.step()
        scheduler.step()
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        },
        tmp_path / "epoch_003.pth",
    )
    resumed = torch.nn.Linear(2, 2)
    resumed_optimizer = torch.optim.SGD(resumed.parameters(), lr=0.1, momentum=0.9)
    resumed_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(resumed_optimizer, T_max=10)
    _restore_training_state(resumed, resumed_optimizer, scaler, tmp_path, 3, "cpu", resumed_scheduler)
    for _ in range(7):
        optimizer.step()
        resumed_optimizer.step()
        scheduler.step()
        resumed_scheduler.step()
        assert resumed_optimizer.param_groups[0]["lr"] == pytest.approx(optimizer.param_groups[0]["lr"])
    with pytest.raises(FileNotFoundError):
        _restore_training_state(resumed, resumed_optimizer, scaler, tmp_path, 9, "cpu")


def test_absolute_box_conversion_and_empty_annotations():
    converted = _abs_xywh_to_norm_cxcywh(torch.tensor([[64.0, 128, 128, 64]]), 640)
    torch.testing.assert_close(converted, torch.tensor([[0.2, 0.25, 0.2, 0.1]]))
    assert _abs_xywh_to_norm_cxcywh(torch.empty(0), 640).shape == (0, 4)


def test_baseline_training_saves_scheduler_and_resumes_without_teacher(tmp_path):
    images = torch.randn(1, 3, 32, 32)
    targets = [{"boxes": torch.tensor([[8.0, 8, 8, 8]]), "labels": torch.tensor([0])}]
    loader = [(images, targets, [0])]
    with (
        patch("experiments.detr.detr.get_device", return_value=torch.device("cpu")),
        patch("experiments.detr.detr._create_detection_loaders", return_value=(loader, loader)),
    ):
        train(epochs=2, batch_size=1, image_size=32, save_dir=str(tmp_path), use_amp=False)
        state = torch.load(tmp_path / "epoch_001.pth", weights_only=True)
        assert state["scheduler_state_dict"]["last_epoch"] == 1
        train(epochs=1, start_epoch=1, batch_size=1, image_size=32, save_dir=str(tmp_path), use_amp=False)
    resumed = torch.load(tmp_path / "epoch_002.pth", weights_only=True)
    assert resumed["scheduler_state_dict"]["last_epoch"] == 2
    assert resumed["optimizer_state_dict"]["param_groups"][0]["lr"] == pytest.approx(0)
    assert not list(tmp_path.glob("*.tmp"))
