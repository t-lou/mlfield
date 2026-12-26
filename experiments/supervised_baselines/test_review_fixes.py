"""Regression tests: crowd regions, cell assignment, class loss and resumable data order."""

import torch
import torch.nn.functional as F
from components.cnn.yolo import _reshape_yolo_prediction
from components.utils.sampler import EpochSampler
from components.vit.detr import _criterion_targets
from experiments.supervised_baselines.yolo.yolo import _assign_cells, compute_yolo_loss
from experiments.supervised_baselines.yolo_multitask.losses import multitask_loss
from torch.utils.data import DataLoader


def test_neighbour_cell_does_not_take_a_centre_cell():
    boxes = torch.tensor([[0.525, 0.525, 0.4, 0.4, 0], [0.57, 0.525, 0.4, 0.4, 1]])
    winner = _assign_cells(boxes, torch.zeros(2, dtype=torch.long), 2, 1, 20, 20)
    assert winner[0, 10, 10] == 0 and winner[0, 10, 11] == 1
    assert winner.max() == 1  # indices of targets, not priority keys


def test_assignment_without_boxes():
    winner = _assign_cells(torch.zeros(0, 5), torch.zeros(0, dtype=torch.long), 0, 2, 4, 4)
    assert (winner == -1).all()


def test_criterion_targets_drop_crowd_regions():
    target = {
        "boxes": torch.tensor([[0.0, 0, 32, 32], [32.0, 32, 32, 32]]),
        "labels": torch.tensor([1, 2]),
        "iscrowd": torch.tensor([1, 0]),
    }
    out = _criterion_targets(target, 64, "cpu")
    assert out["labels"].tolist() == [2]
    torch.testing.assert_close(out["boxes"], torch.tensor([[0.75, 0.75, 0.5, 0.5]]))


def test_class_loss_matches_dense_bce():
    """The class term of the YOLO loss against an explicit one-hot BCE, value and gradient."""
    torch.manual_seed(0)
    classes = 3
    predictions = [torch.randn(2, classes + 5, s, s, requires_grad=True) for s in (8, 4, 2)]
    boxes = torch.tensor([[0, 0.3, 0.3, 0.1, 0.1, 2], [1, 0.6, 0.6, 0.5, 0.5, 0], [1, 0.2, 0.7, 0.2, 0.2, 7]])
    compute_yolo_loss(predictions, boxes, num_classes=classes, device="cpu").backward()

    reference, positives = 0, 0
    for scale, prediction in enumerate(predictions):
        raw = _reshape_yolo_prediction(prediction, classes)[:, 0]
        size = raw.shape[1]
        winner = _assign_cells(boxes[:, 1:], boxes[:, 0].long(), scale, 2, size, size)
        positive = winner >= 0
        label = boxes[winner.clamp(min=0), 5].long()
        label = torch.where(label < classes, label, classes)
        one_hot = F.one_hot(label, classes + 1)[..., :classes].float()
        error = F.binary_cross_entropy_with_logits(raw[..., 5:], one_hot, reduction="none").sum(-1)
        reference = reference + (error * positive).sum()
        positives += int(positive.sum())
    grads = torch.autograd.grad(0.5 * reference / positives, predictions)
    for prediction, grad in zip(predictions, grads):  # class channels get gradient from the class term only
        torch.testing.assert_close(prediction.grad[:, 5:], grad[:, 5:])


def test_epoch_sampler_order_survives_a_resume():
    data = list(range(50))
    sampler = EpochSampler(len(data), seed=3)
    loader = DataLoader(data, sampler=sampler, batch_size=None)
    first, second = list(loader), list(loader)  # advances on its own
    assert first != second and sorted(first) == data
    resumed = EpochSampler(len(data), seed=3)
    resumed.set_epoch(1)
    assert list(resumed) == second


def test_multitask_detection_loss_ignores_crowds():
    torch.manual_seed(0)
    maps = [torch.randn(1, 8, s, s) for s in (8, 4, 2)]
    boxes = torch.tensor([[0, 0.3, 0.3, 0.2, 0.2, 1], [0, 0.6, 0.6, 0.6, 0.6, 2]])
    targets = {"boxes": boxes, "iscrowd": torch.tensor([False, True])}
    loss = multitask_loss({"det": maps}, targets, num_classes=3, tasks=("det",))["det"]
    torch.testing.assert_close(loss, compute_yolo_loss(maps, boxes[:1], num_classes=3, device="cpu"))
