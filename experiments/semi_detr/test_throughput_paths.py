"""The batched matching / losses / augmentations must agree with straightforward per-image code.

Run with pytest.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
import torch
import torch.nn.functional as F
from components.detection.detr import (
    DeTr,
    HungarianMatcher,
    SetCriterion,
    box_cxcywh_to_xyxy,
    generalized_box_iou,
    generalized_box_iou_loss,
)
from components.semi_detr.data_types import LabeledBatch, ViewBatch
from components.semi_detr.detr_adapter import DeTrAdapter
from components.semi_detr.losses import OneToManyLoss, sigmoid_focal_loss
from components.semi_detr.matching import one_to_many_assign
from components.semi_detr.semi_detr_data import RepeatSampler
from components.semi_detr.semi_detr_defs import DETROutput
from components.semi_detr.semi_detr_transform import SemiTransform, color_jitter, random_erase

B, Q, C = 4, 7, 5
COUNTS = [3, 0, 9, 1]  # includes an empty image and more targets than queries


def _case():
    torch.manual_seed(0)
    logits = torch.randn(B, Q, C + 1, requires_grad=True)
    boxes = (torch.rand(B, Q, 4) * 0.4 + 0.2).requires_grad_()
    targets = [{"boxes": torch.rand(n, 4) * 0.4 + 0.2, "labels": torch.randint(0, C, (n,))} for n in COUNTS]
    return logits, boxes, targets


def _adapter():
    model = DeTrAdapter.__new__(DeTrAdapter)
    torch.nn.Module.__init__(model)
    model.matcher = HungarianMatcher()
    return model


def test_batched_matching_matches_per_image_matcher():
    logits, boxes, targets = _case()
    model = _adapter()
    output = DETROutput(logits, boxes)
    costs = model.matching_cost(output, targets)
    for b, cost in enumerate(costs):
        t = targets[b]
        assert cost.shape == (Q, COUNTS[b])
        if COUNTS[b]:
            expected = (
                -logits[b].softmax(-1)[:, t["labels"]]
                + 5 * torch.cdist(boxes[b], t["boxes"], p=1)
                - 2 * generalized_box_iou(box_cxcywh_to_xyxy(boxes[b]), box_cxcywh_to_xyxy(t["boxes"]))
            )
            torch.testing.assert_close(cost, expected.detach())
    reference = HungarianMatcher()(logits, boxes, targets)
    for (i, j), (ri, rj) in zip(model.hungarian_match(output, targets, costs), reference):
        assert i.tolist() == ri.tolist() and j.tolist() == rj.tolist()


def test_set_criterion_matches_per_image_loop():
    logits, boxes, targets = _case()
    matcher = HungarianMatcher()
    result = SetCriterion(C, matcher)({"pred_logits": logits, "pred_boxes": boxes}, targets)
    ce = l1 = giou = 0.0
    for b, (i, j) in enumerate(matcher(logits, boxes, targets)):
        classes = torch.full((Q,), C)
        classes[i] = targets[b]["labels"][j]
        ce = ce + F.cross_entropy(logits[b], classes) / B
        if i.numel():
            l1 = l1 + F.l1_loss(boxes[b][i], targets[b]["boxes"][j]) / B
            giou = giou + generalized_box_iou_loss(boxes[b][i], targets[b]["boxes"][j]) / B
    expected = {"loss_ce": ce, "loss_bbox": l1, "loss_giou": giou}
    for name, value in expected.items():
        torch.testing.assert_close(result[name], value)
    grads = torch.autograd.grad(sum(result[name] for name in expected), (logits, boxes))
    torch.testing.assert_close(grads, torch.autograd.grad(sum(expected.values()), (logits, boxes)))


@pytest.mark.parametrize("mode", ["softmax", "sigmoid"])
def test_one_to_many_matches_per_image_loop(mode):
    logits, boxes, targets = _case()
    if mode == "sigmoid":
        logits = torch.randn(B, Q, C, requires_grad=True)
    k = 3
    costs = [torch.rand(Q, n) for n in COUNTS]
    assignments = one_to_many_assign(costs, k)
    for cost, (queries, assigned) in zip(costs, assignments):
        expected = [-1] * Q
        best = [float("inf")] * Q
        for target in range(cost.shape[1]):
            for q in cost[:, target].argsort()[:k].tolist():
                if cost[q, target] < best[q]:
                    best[q], expected[q] = float(cost[q, target]), target
        assert queries.tolist() == list(range(Q)) and assigned.tolist() == expected

    losses = OneToManyLoss(mode, w_cls=1, w_l1=1, w_giou=1)(DETROutput(logits, boxes), targets, assignments)
    num_pos = max(sum(int((t >= 0).sum()) for _, t in assignments), 1)
    classes = torch.full((B, Q), C)
    onehot = torch.zeros(B, Q, C)
    l1 = giou = 0.0
    for b, (_, assigned) in enumerate(assignments):
        for q, target in enumerate(assigned.tolist()):
            if target < 0:
                continue
            label = targets[b]["labels"][target]
            classes[b, q] = label
            onehot[b, q, label] = 1
            pred, true = boxes[b, q][None], targets[b]["boxes"][target][None]
            l1 = l1 + (pred - true).abs().sum() / (4 * num_pos)
            giou = giou + generalized_box_iou_loss(pred, true) / num_pos
    if mode == "softmax":
        cls = F.cross_entropy(logits.reshape(B * Q, -1), classes.reshape(-1))
    else:
        cls = sigmoid_focal_loss(logits, onehot) / num_pos
    torch.testing.assert_close(losses["loss_o2m_cls"], cls)
    torch.testing.assert_close(losses["loss_o2m_l1"], l1)
    torch.testing.assert_close(losses["loss_o2m_giou"], giou)


def test_batched_color_jitter_matches_single_image_formula():
    images = torch.rand(6, 3, 8, 10)
    torch.manual_seed(3)
    result = color_jitter(images.clone())
    torch.manual_seed(3)
    apply = torch.rand(6) <= 0.8
    fb, fc, fs = (1 + (torch.rand(6) * 2 - 1) * 0.4 for _ in range(3))
    for i, img in enumerate(images):
        if apply[i]:
            img = img * fb[i]
            mean = img.mean()
            img = (img - mean) * fc[i] + mean
            gray = img.mean(0, keepdim=True)
            img = ((img - gray) * fs[i] + gray).clamp(0, 1)
        torch.testing.assert_close(result[i], img)


def test_random_erase_fills_only_rectangles():
    torch.manual_seed(1)
    images = torch.zeros(8, 3, 32, 48)
    erased, mask = random_erase(images, n=(1, 1), p=1.0)
    assert torch.equal(mask, erased.abs().sum(1) > 0)
    for img in erased:
        ys, xs = img.abs().sum(0).nonzero(as_tuple=True)
        assert len(ys)
        region = img[:, ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        torch.testing.assert_close(region, region[:, :1, :1].expand_as(region))  # one solid rectangle
    assert torch.equal(random_erase(images, p=0.0)[0], images)


def test_device_transform_normalizes_and_flips_boxes_with_pixels():
    images = torch.zeros(2, 3, 4, 4, dtype=torch.uint8)
    images[..., 0] = 255  # left column
    targets = [
        {"boxes": torch.tensor([[0.2, 0.5, 0.1, 0.1]]), "labels": torch.tensor([1])},
        {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)},
    ]
    batch = LabeledBatch(images, torch.zeros(2, 4, 4, dtype=torch.bool), targets)
    transform = SemiTransform(mean=(0, 0, 0), std=(1, 1, 1), flip_p=1.0)
    out = transform.labeled(batch)
    assert out.images.dtype == torch.float32 and out.images[0, 0, 0].tolist() == [0, 0, 0, 1]
    torch.testing.assert_close(out.targets[0]["boxes"], torch.tensor([[0.8, 0.5, 0.1, 0.1]]))
    assert out.targets[1]["boxes"].shape == (0, 4)
    assert images[0, 0, 0].tolist() == [255, 0, 0, 0]  # input untouched
    views = transform.unlabeled(ViewBatch(images, batch.masks, []), two_strong_views=True)
    assert all(v.images.shape == images.shape for v in (views.weak, views.strong, views.strong2))
    assert [m.hflip for m in views.weak.metas] == [True, True]


def test_labeled_batch_survives_worker_pickling():
    _, _, targets = _case()
    batch = LabeledBatch(torch.zeros(B, 3, 2, 2), torch.zeros(B, 2, 2, dtype=torch.bool), targets)
    restored = pickle.loads(pickle.dumps(batch))
    torch.testing.assert_close(restored.targets, targets)


def test_repeat_sampler_crosses_epochs():
    iterator = iter(RepeatSampler(range(3)))
    assert [next(iterator) for _ in range(8)] == [0, 1, 2, 0, 1, 2, 0, 1]


def test_real_detr_loss_is_finite():
    torch.manual_seed(0)
    arch = SimpleNamespace(vit_base_res=32, vit_patch_size=16, embed_dim=32, num_layers=1, num_heads=4, num_queries=4)
    model = DeTrAdapter(DeTr(num_classes=C, arch=arch))
    targets = [{"boxes": torch.rand(n, 4) * 0.3 + 0.3, "labels": torch.randint(0, C, (n,))} for n in (0, 6)]
    losses = model.criterion(model(torch.randn(2, 3, 32, 32)), targets)
    total = sum(losses.values())
    total.backward()
    assert torch.isfinite(total)
