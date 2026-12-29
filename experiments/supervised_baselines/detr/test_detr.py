import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from components.detection.detr import (
    DeTr as SharedDeTr,
)
from components.detection.detr import DetrDecoder as SharedDetrDecoder
from components.detection.detr import DetrEncoder as SharedDetrEncoder
from components.detection.detr import DetrHead as SharedDetrHead
from components.detection.detr import (
    HungarianMatcher,
    SetCriterion,
    _abs_xywh_to_norm_cxcywh,
    _evaluate_validation_proxy,
    _load_teacher_model,
    _restore_training_state,
    box_cxcywh_to_xyxy,
    generalized_box_iou,
    generalized_box_iou_loss,
)
from components.self_supervised.dino_defs import DINOConfig
from components.self_supervised.dino_model import DINOModel
from components.semi_detr.detr_adapter import DeTrAdapter
from experiments.supervised_baselines.detr.detr import train
from experiments.supervised_baselines.detr.detr_dino import FrozenDinoDetr
from experiments.supervised_baselines.detr.detr_dino import main as frozen_dino_main
from PIL import Image
from scipy.optimize import linear_sum_assignment


def test_detr_architecture_components_are_shared_with_frozen_dino_experiment():
    model = FrozenDinoDetr(_SpatialTeacher(), num_classes=2)
    assert type(model.encoder) is SharedDetrEncoder
    assert type(model.decoder) is SharedDetrDecoder
    assert type(model.head) is SharedDetrHead


def test_paired_giou_preserves_loss_and_gradients_without_pairwise_matrix():
    torch.manual_seed(3)
    pred = torch.rand(100, 4, requires_grad=True)
    target = torch.rand(100, 4)
    target[0] = 0
    expected = 1 - generalized_box_iou(box_cxcywh_to_xyxy(pred), box_cxcywh_to_xyxy(target)).diag().mean()
    expected_gradient = torch.autograd.grad(expected, pred)[0]
    with patch("components.detection.detr.generalized_box_iou", side_effect=AssertionError("pairwise allocation")):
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

    with patch("components.detection.detr.torch.cdist", side_effect=cdist):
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


def test_batched_matcher_matches_independent_per_image_costs():
    torch.manual_seed(13)
    logits = torch.randn(4, 5, 4)
    boxes = torch.rand(4, 5, 4)
    targets = [{"boxes": torch.rand(n, 4), "labels": torch.randint(0, 3, (n,))} for n in (0, 3, 8, 1)]
    matcher = HungarianMatcher(class_cost=2, bbox_cost=3, giou_cost=4)
    actual = matcher(logits, boxes, targets)
    for batch, (pred_idx, target_idx) in enumerate(actual):
        labels, target_boxes = targets[batch]["labels"], targets[batch]["boxes"]
        if not len(labels):
            assert pred_idx.numel() == target_idx.numel() == 0
            continue
        cost = (
            -2 * logits[batch].softmax(-1)[:, labels]
            + 3 * torch.cdist(boxes[batch], target_boxes, p=1)
            - 4 * generalized_box_iou(box_cxcywh_to_xyxy(boxes[batch]), box_cxcywh_to_xyxy(target_boxes))
        )
        expected_pred, expected_target = linear_sum_assignment(cost.numpy())
        assert pred_idx.tolist() == expected_pred.tolist()
        assert target_idx.tolist() == expected_target.tolist()
    empty = [{"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.long)}] * 4
    assert all(not len(i) and not len(j) for i, j in matcher(logits, boxes, empty))


def test_improved_criterion_weights_background_and_sums_box_coordinates():
    logits = torch.tensor([[[2.0, -1.0, 0.0], [0.0, 0.0, 1.0]]], requires_grad=True)
    boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2], [0.1, 0.1, 0.1, 0.1]]], requires_grad=True)
    targets = [{"boxes": torch.tensor([[0.4, 0.5, 0.2, 0.3]]), "labels": torch.tensor([0])}]
    matcher = HungarianMatcher()
    criterion = SetCriterion(2, matcher, background_weight=0.1, bbox_coordinate_sum=True)
    losses = criterion({"pred_logits": logits, "pred_boxes": boxes}, targets)
    torch.testing.assert_close(
        losses["loss_ce"], F.cross_entropy(logits.flatten(0, 1), torch.tensor([0, 2]), weight=torch.tensor([1, 1, 0.1]))
    )
    torch.testing.assert_close(losses["loss_bbox"], torch.tensor(0.2))
    losses["loss"].backward()
    assert torch.isfinite(logits.grad).all() and torch.isfinite(boxes.grad).all()
    empty = [{"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.long)}]
    assert torch.isfinite(criterion({"pred_logits": logits, "pred_boxes": boxes}, empty)["loss"])
    with pytest.raises(ValueError, match="background_weight"):
        SetCriterion(2, matcher, background_weight=0)


def test_diagnostics_expose_background_collapse_without_changing_loss_or_gradients():
    logits = torch.tensor([[[-4.0, 4.0]] * 50], requires_grad=True)
    boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2]] * 50])
    targets = [{"boxes": boxes[0, :1], "labels": torch.tensor([0])}]
    output = {"pred_logits": logits, "pred_boxes": boxes}
    criterion = SetCriterion(1, HungarianMatcher())
    ordinary = criterion(output, targets)["loss"]
    losses = criterion(output, targets, return_diagnostics=True)
    torch.testing.assert_close(losses["loss"], ordinary)
    torch.testing.assert_close(
        torch.autograd.grad(losses["loss"], logits, retain_graph=True)[0],
        torch.autograd.grad(ordinary, logits)[0],
    )
    assert losses["loss_ce"] < 0.2
    assert losses["foreground_ce_sum"] > 7.9
    assert losses["background_ce_sum"] / losses["background_count"] < 0.001
    assert losses["foreground_count"] == 1 and losses["background_count"] == 49
    assert losses["foreground_correct"] == 0
    assert not losses["foreground_ce_sum"].requires_grad


def test_validation_diagnostics_weight_foreground_by_matches_not_batches():
    class BackgroundDetector(torch.nn.Module):
        def forward(self, images, with_teacher=True):
            return {
                "pred_logits": torch.tensor([[[-4.0, 4.0]] * 50]),
                "pred_boxes": torch.tensor([[[0.5, 0.5, 0.2, 0.2]] * 50]),
            }, torch.tensor(0.0)

    image = torch.zeros(1, 3, 32, 32)
    labeled = [{"boxes": torch.tensor([[12.8, 12.8, 6.4, 6.4]]), "labels": torch.tensor([0])}]
    empty = [{"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.long)}]
    loss, foreground_rate, _, _, diagnostics = _evaluate_validation_proxy(
        BackgroundDetector(),
        [(image, labeled, [1]), (image, empty, [2])],
        SetCriterion(1, HungarianMatcher()),
        torch.device("cpu"),
        0.0,
        32,
        False,
        torch.float32,
        return_diagnostics=True,
    )
    assert loss < 0.1 and foreground_rate == 0
    assert diagnostics["matched_count"] == 1 and diagnostics["background_count"] == 99
    assert diagnostics["foreground_ce"] > 7.9 and diagnostics["background_ce"] < 0.001
    assert diagnostics["matched_accuracy"] == 0


def test_gradient_checkpointing_preserves_predictions_and_parameter_gradients():
    torch.manual_seed(5)
    ordinary = SharedDeTr(num_classes=2).train()
    checkpointed = SharedDeTr(num_classes=2, gradient_checkpointing=True).train()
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


class _DetectionLoader(list):
    dataset = SimpleNamespace(category_ids=list(range(80)), image_dir="/unused/val2017")
    batch_size = 1
    num_workers = 0
    pin_memory = False
    persistent_workers = False
    prefetch_factor = None


def test_baseline_training_saves_scheduler_and_resumes_without_teacher(tmp_path):
    images = torch.randn(1, 3, 32, 32)
    targets = [{"boxes": torch.tensor([[8.0, 8, 8, 8]]), "labels": torch.tensor([0])}]
    loader = _DetectionLoader([(images, targets, [0])])
    with (
        patch("experiments.supervised_baselines.detr.detr.get_device", return_value=torch.device("cpu")),
        patch("experiments.supervised_baselines.detr.detr._create_detection_loaders", return_value=(loader, loader)),
    ):
        train(
            epochs=2,
            batch_size=1,
            image_size=32,
            save_dir=str(tmp_path),
            use_amp=False,
            eval_map_every=0,
            recipe="legacy",
        )
        state = torch.load(tmp_path / "epoch_001.pth", weights_only=True)
        assert state["scheduler_state_dict"]["last_epoch"] == 1
        del state["training_recipe"]
        torch.save(state, tmp_path / "epoch_001.pth")
        train(
            epochs=1,
            start_epoch=1,
            batch_size=1,
            image_size=32,
            save_dir=str(tmp_path),
            use_amp=False,
            eval_map_every=0,
        )
    resumed = torch.load(tmp_path / "epoch_002.pth", weights_only=True)
    assert resumed["scheduler_state_dict"]["last_epoch"] == 2
    assert resumed["training_recipe"] == "legacy"
    assert "momentum_buffer" in next(iter(resumed["optimizer_state_dict"]["state"].values()))
    assert resumed["optimizer_state_dict"]["param_groups"][0]["lr"] == pytest.approx(0)
    assert not list(tmp_path.glob("*.tmp"))
    with pytest.raises(FileExistsError, match="Checkpoints already exist"):
        train(epochs=1, save_dir=str(tmp_path), use_amp=False, eval_map_every=0)


@pytest.mark.parametrize("with_teacher", [False, True])
def test_improved_recipe_evaluates_map_and_checks_resume(tmp_path, with_teacher):
    images = torch.randn(1, 3, 32, 32)
    targets = [{"boxes": torch.tensor([[8.0, 8, 8, 8]]), "labels": torch.tensor([0])}]

    loader = _DetectionLoader([(images, targets, [0])])
    metrics = {"map": 0.25, "map50": 0.5, "map75": 0.1}
    teacher = _SpatialTeacher() if with_teacher else None

    def evaluate(net):
        assert not net.training and not net.model.training
        calls = teacher.calls if teacher is not None else None
        assert net(images).pred_boxes.shape == (1, 50, 4)
        if teacher is not None:
            assert teacher.calls == calls
        return metrics

    with (
        patch("experiments.supervised_baselines.detr.detr.get_device", return_value=torch.device("cpu")),
        patch("experiments.supervised_baselines.detr.detr._create_detection_loaders", return_value=(loader, loader)),
        patch("experiments.supervised_baselines.detr.detr._load_teacher_model", return_value=teacher),
        patch(
            "experiments.supervised_baselines.detr.evaluation.COCOEvaluator", return_value=evaluate
        ) as evaluator_factory,
    ):
        train(
            epochs=2,
            batch_size=1,
            image_size=32,
            save_dir=str(tmp_path),
            use_amp=False,
        )
        assert evaluator_factory.call_count == 1
        saved = torch.load(tmp_path / "epoch_001.pth", weights_only=True)
        assert saved["training_recipe"] == "improved" and saved["coco_metrics"] == metrics
        assert saved["val_ap"] == 0.25 and saved["val_ap50"] == 0.5
        assert saved["detector_config"]["image_size"] == 32
        assert saved["val_diagnostics"]["matched_count"] == 1
        assert saved["val_diagnostics"]["background_count"] == 49
        assert "exp_avg_sq" in next(iter(saved["optimizer_state_dict"]["state"].values()))
        train(
            epochs=1,
            start_epoch=1,
            batch_size=1,
            image_size=32,
            save_dir=str(tmp_path),
            use_amp=False,
        )
        with pytest.raises(ValueError, match="same DETR training recipe"):
            train(
                epochs=1,
                start_epoch=1,
                batch_size=1,
                image_size=32,
                save_dir=str(tmp_path),
                use_amp=False,
                recipe="legacy",
            )


@pytest.mark.parametrize("augment", [False, True])
def test_improved_recipe_evaluates_real_coco_data(tmp_path, augment):
    root = tmp_path / "coco"
    (root / "annotations").mkdir(parents=True)
    for split in ("train", "val"):
        image_dir = root / f"{split}2017"
        image_dir.mkdir()
        Image.new("RGB", (32, 24), color=(60, 120, 180)).save(image_dir / "1.png")
        annotation = {
            "info": {},
            "images": [{"id": 1, "file_name": "1.png", "width": 32, "height": 24}],
            "categories": [{"id": i, "name": str(i)} for i in range(1, 81)],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 1, "bbox": [4, 4, 12, 12], "area": 144, "iscrowd": 0}
            ],
        }
        (root / "annotations" / f"instances_{split}2017.json").write_text(json.dumps(annotation), encoding="utf-8")
    with patch("experiments.supervised_baselines.detr.detr.get_device", return_value=torch.device("cpu")):
        train(
            data_root=str(root),
            epochs=1,
            batch_size=1,
            image_size=32,
            num_workers=0,
            save_dir=str(tmp_path / "run"),
            use_amp=False,
            recipe="improved",
            eval_map_every=1,
            augment=augment,
        )
    saved = torch.load(tmp_path / "run" / "epoch_001.pth", weights_only=True)
    assert 0 <= saved["coco_metrics"]["map"] <= 1
    assert saved["augmentation"] == augment


class _SpatialTeacher(torch.nn.Module):
    feature_dim = 24
    input_size = 48
    model_name = "test-teacher"

    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Conv2d(3, self.feature_dim, 1)
        self.calls = 0

    def extract_features(self, images):
        self.calls += 1
        assert not torch.is_grad_enabled()
        return self.encoder(torch.nn.functional.adaptive_avg_pool2d(images, (3, 3))), self.feature_dim, 16


@pytest.mark.parametrize("checkpointing", [False, True])
def test_teacher_distillation_aligns_features_and_preserves_detection_outputs(checkpointing):
    teacher = _SpatialTeacher()
    model = SharedDeTr(num_classes=2, teacher_model=teacher, gradient_checkpointing=checkpointing).train()
    assert not teacher.training
    assert not any(p.requires_grad for p in teacher.parameters())
    assert not set(map(id, teacher.parameters())) & set(map(id, model.parameters()))
    assert not any(key.startswith("teacher_model.") for key in model.state_dict())
    images = torch.randn(2, 3, 32, 32)
    out, loss = model(images)
    assert loss.dtype == torch.float32 and torch.isfinite(loss) and loss > 0
    loss.backward()
    assert model.teacher_adapter.weight.grad.abs().sum() > 0
    assert model.backbone.patch_embed.proj.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in teacher.parameters())
    model.eval()
    out, _ = model(images)
    calls = teacher.calls
    skipped, zero_loss = model(images, with_teacher=False)
    assert teacher.calls == calls and zero_loss == 0
    for key in out:
        torch.testing.assert_close(skipped[key], out[key])
    detector = SharedDeTr(num_classes=2).eval()
    detector.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("teacher_adapter.")})
    detected, _ = detector(images)
    for key in detected:
        torch.testing.assert_close(detected[key], out[key])
    with pytest.raises(ValueError, match="teacher_model=None"):
        DeTrAdapter(model)
    calls = teacher.calls
    evaluated = DeTrAdapter(model, allow_teacher=True).eval()(images)
    assert teacher.calls == calls
    torch.testing.assert_close(evaluated.pred_boxes, out["pred_boxes"])


@pytest.mark.parametrize(
    ("name", "norm"), [("dino", "denormalize"), ("dino-v1", "none"), ("dino-v2", "none"), ("mae", "none")]
)
def test_teacher_factory_uses_dataset_normalization_and_explicit_options(name, norm):
    with patch("components.detection.detr.create_teacher_model", return_value=_SpatialTeacher()) as factory:
        teacher = _load_teacher_model(name, "weights.pth", "small", "cpu", input_size=32, random_init=True)
    assert teacher is not None
    assert factory.call_args.kwargs == {
        "teacher_name": name,
        "checkpoint_path": "weights.pth",
        "variant": "small",
        "input_norm": norm,
        "input_size": 32,
        "random_init": True,
    }
    with (
        patch("components.detection.detr.create_teacher_model", return_value=None),
        pytest.raises(RuntimeError, match="Could not create"),
    ):
        _load_teacher_model(name, None, "auto", "cpu")


def test_detr_with_inhouse_dino_checkpoint_and_teacher_free_validation(tmp_path):
    config = DINOConfig(
        embed_dim=192, depth=1, num_heads=3, teacher_base_res=32, out_dim=4, hidden_dim=8, bottleneck_dim=4
    )
    checkpoint_path = tmp_path / "teacher.pth"
    torch.save({"teacher": DINOModel(config).state_dict()}, checkpoint_path)
    teacher = _load_teacher_model("dino", str(checkpoint_path), "auto", "cpu")
    model = SharedDeTr(num_classes=2, teacher_model=teacher).train()
    images = torch.randn(1, 3, 32, 32)
    _, loss = model(images)
    loss.backward()
    assert torch.isfinite(loss) and model.teacher_adapter.weight.grad is not None
    frozen = FrozenDinoDetr(teacher, num_classes=2)
    predictions, _ = frozen(images)
    predictions["pred_logits"].square().mean().backward()
    assert frozen.input_projection.weight.grad is not None
    assert all(parameter.grad is None for parameter in teacher.parameters())
    targets = [{"boxes": torch.tensor([[8.0, 8, 8, 8]]), "labels": torch.tensor([0])}]
    with patch.object(teacher, "extract_features", side_effect=AssertionError("Teacher must be skipped")):
        result = _evaluate_validation_proxy(
            model,
            [(images, targets, [0])],
            SetCriterion(2, HungarianMatcher()),
            torch.device("cpu"),
            0.1,
            32,
            False,
            torch.float16,
            eval_with_teacher=False,
        )
    assert result[3] == 0
    assert model.training and not teacher.encoder.training


def test_teacher_training_saves_only_detector_weights_and_resumes(tmp_path):
    images = torch.randn(1, 3, 32, 32)
    targets = [{"boxes": torch.tensor([[8.0, 8, 8, 8]]), "labels": torch.tensor([0])}]
    loader = _DetectionLoader([(images, targets, [0])])
    with (
        patch("experiments.supervised_baselines.detr.detr.get_device", return_value=torch.device("cpu")),
        patch("experiments.supervised_baselines.detr.detr._create_detection_loaders", return_value=(loader, loader)),
        patch("components.detection.detr.create_teacher_model", side_effect=lambda **kwargs: _SpatialTeacher()),
    ):
        train(
            epochs=2,
            batch_size=1,
            image_size=32,
            save_dir=str(tmp_path),
            use_amp=False,
            teacher_model_name="dino-v2",
            teacher_input_size=28,
            eval_map_every=0,
        )
        state = torch.load(tmp_path / "epoch_001.pth", weights_only=True)
        assert "teacher_adapter.weight" in state["model_state_dict"]
        assert not any(k.startswith("teacher_model.") for k in state["model_state_dict"])
        assert state["teacher_name"] == "dino-v2" and state["teacher_input_norm"] == "none"
        train(
            epochs=1,
            start_epoch=1,
            batch_size=1,
            image_size=32,
            save_dir=str(tmp_path),
            use_amp=False,
            teacher_model_name="dino-v2",
            teacher_input_size=28,
            eval_map_every=0,
        )


@pytest.mark.parametrize("checkpointing", [False, True])
def test_frozen_dino_replaces_backbone_and_trains_only_detector(checkpointing):
    backbone = _SpatialTeacher()
    before = {key: value.clone() for key, value in backbone.state_dict().items()}
    model = FrozenDinoDetr(backbone, num_classes=2, gradient_checkpointing=checkpointing).train()
    assert not backbone.training
    assert all(not parameter.requires_grad for parameter in backbone.parameters())
    assert not set(map(id, backbone.parameters())) & set(map(id, model.parameters()))
    assert not any(key.startswith("backbone.") for key in model.state_dict())
    images = torch.randn(2, 3, 32, 32)
    out, loss = model(images)
    assert loss == 0 and backbone.calls == 1
    assert out["pred_logits"].shape == (2, 50, 3)
    assert out["pred_boxes"].shape == (2, 50, 4)
    targets = [{"boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]), "labels": torch.tensor([0])}] * 2
    detection_loss = SetCriterion(2, HungarianMatcher())(out, targets)["loss"]
    detection_loss.backward()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    optimizer.step()
    assert model.input_projection.weight.grad.abs().sum() > 0
    assert model.encoder.layers[0].linear1.weight.grad.abs().sum() > 0
    assert model.decoder.query_embed.weight.grad.abs().sum() > 0
    assert model.head.class_head.weight.grad.abs().sum() > 0
    for key, value in backbone.state_dict().items():
        torch.testing.assert_close(value, before[key])
    assert all(parameter.grad is None for parameter in backbone.parameters())
    model.eval()
    _, zero = model(images, with_teacher=False)
    assert zero == 0 and backbone.calls == 2  # DINO is still required at inference.
    reloaded = FrozenDinoDetr(backbone, num_classes=2).eval()
    reloaded.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        expected, _ = model(images)
        actual, _ = reloaded(images)
    for key in expected:
        torch.testing.assert_close(expected[key], actual[key])


@pytest.mark.parametrize("recipe", [None, "legacy"])
def test_frozen_dino_script_saves_and_resumes_detector_without_refactoring(tmp_path, monkeypatch, recipe):
    images = torch.randn(1, 3, 32, 32)
    targets = [{"boxes": torch.tensor([[8.0, 8, 8, 8]]), "labels": torch.tensor([0])}]
    loader = _DetectionLoader([(images, targets, [0])])
    common = [
        "detr_dino",
        "--output-dir",
        str(tmp_path),
        "--image-size",
        "32",
        "--backbone",
        "dino-v2",
        "--backbone-input-size",
        "28",
        "--no-amp",
        "--augment",
    ]

    def config_file(name):  # a fresh YAML per start, so that no run inherits the values of an earlier one
        return ["--path-config", str(tmp_path / f"{name}.yaml")]

    with (
        patch("experiments.supervised_baselines.detr.detr_dino.get_device", return_value=torch.device("cpu")),
        patch(
            "experiments.supervised_baselines.detr.detr_dino._create_detection_loaders", return_value=(loader, loader)
        ) as create_loaders,
        patch(
            "experiments.supervised_baselines.detr.detr_dino._load_teacher_model",
            side_effect=lambda *args, **kwargs: _SpatialTeacher(),
        ),
        patch(
            "experiments.supervised_baselines.detr.evaluation.COCOEvaluator",
            return_value=lambda model: {"map": 0.2, "map50": 0.4, "map75": 0.1},
        ),
    ):
        recipe_args = ["--recipe", recipe] if recipe else []
        monkeypatch.setattr("sys.argv", common + config_file("a") + ["--epochs", "2", *recipe_args])
        frozen_dino_main()
        assert create_loaders.call_args.kwargs["augment"] is True
        saved = torch.load(tmp_path / "epoch_001.pth", weights_only=True)
        assert "input_projection.weight" in saved["model_state_dict"]
        assert not any(key.startswith("backbone.") for key in saved["model_state_dict"])
        assert saved["frozen_dino_settings"]["backbone"] == "dino-v2"
        assert saved["val_ap"] == 0.2 and saved["val_ap50"] == 0.4
        assert saved["training_recipe"] == (recipe or "improved")
        assert saved["augmentation"] is True
        assert saved["val_diagnostics"]["matched_count"] == 1
        if recipe == "legacy":
            del saved["training_recipe"]
            torch.save(saved, tmp_path / "epoch_001.pth")
        monkeypatch.setattr("sys.argv", common + config_file("b") + ["--epochs", "1", "--start-epoch", "1"])
        frozen_dino_main()
        monkeypatch.setattr(
            "sys.argv", common + config_file("c") + ["--epochs", "1", "--start-epoch", "1", "--backbone", "dino-v1"]
        )
        with pytest.raises(ValueError, match="same frozen DINO source"):
            frozen_dino_main()
    resumed = torch.load(tmp_path / "epoch_002.pth", weights_only=True)
    assert resumed["scheduler_state_dict"]["last_epoch"] == 2
    assert resumed["training_recipe"] == (recipe or "improved")
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("with_teacher", [False, True])
def test_inference_loads_legacy_detector_without_distillation_teacher(tmp_path, with_teacher):
    from experiments.supervised_baselines.detr.evaluation import load_model

    model = SharedDeTr(num_classes=2, teacher_model=_SpatialTeacher() if with_teacher else None).eval()
    path = tmp_path / "detector.pth"
    torch.save({"model_state_dict": model.state_dict()}, path)
    loaded, image_size, _ = load_model(path, image_size=32)
    images = torch.randn(1, 3, 32, 32)
    with torch.inference_mode():
        expected, _ = model(images, with_teacher=False)
        actual = loaded(images)
    torch.testing.assert_close(actual.pred_logits, expected["pred_logits"])
    torch.testing.assert_close(actual.pred_boxes, expected["pred_boxes"])
    assert image_size == 32
    state = model.state_dict()
    del state["head.class_head.bias"]
    torch.save({"model_state_dict": state}, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        load_model(path, image_size=32)


def test_frozen_dino_inference_reconstructs_required_backbone(tmp_path):
    from experiments.supervised_baselines.detr.evaluation import load_model

    backbone = _SpatialTeacher()
    model = FrozenDinoDetr(backbone, num_classes=2).eval()
    path = tmp_path / "frozen.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "frozen_dino_settings": {
                "backbone": "dino",
                "backbone_checkpoint": "old.pth",
                "backbone_variant": "auto",
                "backbone_input_size": 48,
                "backbone_input_norm": "none",
                "variant": "s",
                "num_classes": 2,
                "image_size": 32,
            },
        },
        path,
    )
    with patch("components.detection.detr._load_teacher_model", return_value=backbone) as load_backbone:
        loaded, size, _ = load_model(path, backbone_checkpoint="relocated.pth")
    assert load_backbone.call_args.args[1] == "relocated.pth" and size == 32
    images = torch.randn(1, 3, 32, 32)
    with torch.inference_mode():
        expected, _ = model(images)
        actual = loaded(images)
    assert backbone.calls == 2
    torch.testing.assert_close(actual.pred_boxes, expected["pred_boxes"])


@pytest.mark.parametrize("teacher_ready", [False, True])
def test_inference_selects_same_mixpl_role_as_training(tmp_path, teacher_ready):
    from experiments.supervised_baselines.detr.evaluation import load_model

    model = SharedDeTr(num_classes=2)
    student_state = model.state_dict()
    teacher_state = {**student_state, "head.class_head.bias": student_state["head.class_head.bias"] + 2}
    path = tmp_path / "mixpl.pt"
    torch.save(
        {
            "teacher_ready": teacher_ready,
            "it": 123,
            "model": {
                **{f"student.detr.{key}": value for key, value in student_state.items()},
                **{f"teacher.detr.{key}": value for key, value in teacher_state.items()},
            },
        },
        path,
    )
    (tmp_path / "config.yaml").write_text(json.dumps({"image_size": 32}))
    loaded, image_size, _ = load_model(path)
    expected_state = teacher_state if teacher_ready else student_state
    torch.testing.assert_close(loaded.detr.head.class_head.bias, expected_state["head.class_head.bias"])
    assert image_size == 32


def test_checkpoint_evaluation_and_inference_cli_with_sparse_categories(tmp_path, monkeypatch):
    from experiments.supervised_baselines.detr.detr_eval import evaluate
    from experiments.supervised_baselines.detr.detr_eval import main as eval_main
    from experiments.supervised_baselines.detr.detr_inference import DETRInference
    from experiments.supervised_baselines.detr.detr_inference import main as inference_main

    (tmp_path / "annotations").mkdir()
    (tmp_path / "val2017").mkdir()
    image_path = tmp_path / "val2017" / "1.png"
    Image.new("RGB", (200, 100), color=(60, 120, 180)).save(image_path)
    annotation = {
        "info": {},
        "images": [{"id": 1, "file_name": "1.png", "width": 200, "height": 100}],
        "categories": [{"id": 17, "name": "animal"}, {"id": 3, "name": "object"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 17, "bbox": [50, 25, 100, 50], "area": 5000, "iscrowd": 0}
        ],
    }
    annotations = tmp_path / "annotations" / "instances_val2017.json"
    annotations.write_text(json.dumps(annotation))
    model = SharedDeTr(num_classes=2)
    with torch.no_grad():
        for parameter in model.head.parameters():
            parameter.zero_()
        model.head.class_head.bias.copy_(torch.tensor([-10.0, 10.0, -10.0]))
    path = tmp_path / "detector.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "detector_config": {"image_size": 32, "category_ids": [3, 17]},
        },
        path,
    )
    output = tmp_path / "metrics.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "detr_eval",
            "--checkpoint",
            str(path),
            "--data-root",
            str(tmp_path),
            "--device",
            "cpu",
            "--num-workers",
            "0",
            "--output",
            str(output),
        ],
    )
    eval_main()
    metrics = json.loads(output.read_text())
    assert metrics == pytest.approx({"map": 1.0, "map50": 1.0, "map75": 1.0})
    engine = DETRInference(path, device="cpu", data_root=tmp_path)
    detections = engine.infer(image_path)
    assert len(detections) == 50
    assert detections[0]["bbox"] == pytest.approx([50, 25, 150, 75])
    assert detections[0]["category_id"] == 17 and detections[0]["class_name"] == "animal"
    engine.conf_threshold = 1
    assert engine.infer(image_path) == []
    drawn = tmp_path / "out" / "detections.png"
    json_output = tmp_path / "out" / "detections.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "detr_inference",
            "--checkpoint",
            str(path),
            "-i",
            str(image_path),
            "-o",
            str(drawn),
            "--device",
            "cpu",
            "--data-root",
            str(tmp_path),
            "--json-output",
            str(json_output),
        ],
    )
    inference_main()
    with Image.open(drawn) as image:
        assert image.size == (200, 100)
    assert json.loads(json_output.read_text()) == detections
    annotation["categories"][0]["id"] = 18
    annotations.write_text(json.dumps(annotation))
    with pytest.raises(ValueError, match="category IDs"):
        evaluate(path, tmp_path, num_workers=0, device="cpu")


@pytest.mark.parametrize("box_refine", [True, False])
def test_deformable_training_saves_config_resumes_and_reloads(tmp_path, box_refine):
    from experiments.supervised_baselines.detr.evaluation import load_model

    images = torch.randn(1, 3, 32, 32)
    targets = [{"boxes": torch.tensor([[8.0, 8, 8, 8]]), "labels": torch.tensor([0])}]
    loader = _DetectionLoader([(images, targets, [0])])
    options = {
        "batch_size": 1,
        "image_size": 32,
        "save_dir": str(tmp_path),
        "use_amp": False,
        "eval_map_every": 0,
        "attention": "deformable",
        "deformable_levels": 2,
        "deformable_points": 3,
        "box_refine": box_refine,
        "deformable_impl": "torch",
    }
    with (
        patch("experiments.supervised_baselines.detr.detr.get_device", return_value=torch.device("cpu")),
        patch("experiments.supervised_baselines.detr.detr._create_detection_loaders", return_value=(loader, loader)),
    ):
        train(epochs=2, **options)
        saved = torch.load(tmp_path / "epoch_001.pth", weights_only=True)
        assert saved["detector_config"]["attention"] == "deformable"
        assert saved["detector_config"]["deformable_points"] == 3
        groups = saved["optimizer_state_dict"]["param_groups"]
        assert len(groups) == 2 and groups[1]["lr"] == pytest.approx(groups[0]["lr"] * 0.1)
        train(epochs=1, start_epoch=1, **options)
        with pytest.raises(RuntimeError, match="Missing key|Unexpected key|size mismatch"):
            train(epochs=1, start_epoch=1, **{**options, "attention": "standard"})
    detector, size, _ = load_model(tmp_path / "epoch_002.pth", deformable_impl="torch")
    assert size == 32 and detector.model.arch.deformable
    assert detector.model.arch.deformable_levels == 2 and detector.model.arch.deformable_points == 3
    assert detector.model.arch.box_refine is box_refine
    assert detector(torch.randn(1, 3, 32, 32)).pred_boxes.shape == (1, 50, 4)


def test_trainer_flags_and_yaml_configure_the_runs(tmp_path):
    import argparse

    from components.detection.detr_train_config import DetrTrainConfig, DetrV2TrainConfig
    from components.utils.config import parse_config_args

    path = tmp_path / "detr.yaml"
    argv = [
        "--path-config",
        str(path),
        "--output-dir",
        "x",
        "--no-eval-teacher",
        "--no-aux-loss",
        "--attention",
        "deformable",
    ]
    cfg = parse_config_args(argparse.ArgumentParser(), DetrTrainConfig, path, argv=argv)
    assert (cfg.output_dir, cfg.eval_teacher, cfg.aux_loss, cfg.attention, cfg.box_refine) == (
        "x",
        False,
        False,
        "deformable",
        True,
    )
    path.write_text("epochs: 7\nlearning_rate: 1e-4\n")  # the file is the base, flags win
    cfg = parse_config_args(
        argparse.ArgumentParser(), DetrTrainConfig, path, argv=["--path-config", str(path), "--epochs", "2"]
    )
    assert (cfg.epochs, cfg.learning_rate) == (2, 1e-4)
    with pytest.raises(ValueError, match="attention"):
        DetrTrainConfig(attention="linear")

    v2 = parse_config_args(
        argparse.ArgumentParser(),
        DetrV2TrainConfig,
        tmp_path / "v2.yaml",
        argv=["--path-config", str(tmp_path / "v2.yaml"), "--tasks", "det,seg", "--no-amp"],
    )
    assert (v2.tasks, v2.amp, v2.scales[0]) == ("det,seg", False, 480)
    with pytest.raises(ValueError, match="tasks"):
        DetrV2TrainConfig(tasks="det depth")
