"""Checkpoint loading, ONNX export and pseudo-label evaluation."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from components.semi_detr import cli
from components.semi_detr.checkpoint import load_detector
from components.semi_detr.detr_adapter import DeTrAdapter
from components.semi_detr.export import DeploymentDetector, check_onnx_parity, export_detector_onnx
from components.semi_detr.pseudo_label_eval import ERRORS, IGNORED, TP, PseudoLabelMetrics, match_image
from components.semi_detr.semi_detr_transform import SemiTransform
from components.semi_detr.split import split_indices
from components.utils.onnx_export import read_onnx_metadata


def _boxes(*rows):
    return np.array(rows, dtype=np.float32).reshape(-1, 4)


def test_match_image_classifies_every_kind_of_prediction():
    gt = _boxes([0, 0, 10, 10], [20, 20, 30, 30], [50, 50, 90, 90])
    gt_labels, crowd = np.array([0, 1, 0]), np.array([False, False, True])
    pred = _boxes(
        [0, 0, 10, 10],  # correct
        [0, 0, 10, 9],  # second box on the same object
        [20, 20, 30, 30],  # right box, wrong class
        [20, 20, 30, 24],  # IoU 0.4 with a box of its class
        [60, 60, 70, 70],  # inside a crowd region of its class
        [100, 100, 110, 110],  # nothing there
    )
    labels = np.array([0, 0, 0, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    match = match_image(pred, labels, scores, gt, gt_labels, crowd, 0.5)
    expected = [TP, *(ERRORS.index(e) for e in ("duplicate", "wrong_class", "poor_localization")), IGNORED]
    assert match.kind.tolist() == [*expected, ERRORS.index("background")]
    assert match.gt_index.tolist() == [0, -1, -1, -1, -1, -1]


def test_metrics_and_threshold_sweep():
    metrics = PseudoLabelMetrics(num_classes=2)
    gt = _boxes([0, 0, 10, 10], [0, 0, 200, 200])  # one small, one large object
    args = (gt, np.array([0, 1]), np.array([False, False]), np.array([100.0, 40000.0]))
    metrics.update(_boxes([0, 0, 10, 10], [300, 300, 310, 310]), np.array([0, 0]), np.array([0.9, 0.3]), *args)
    low, high = metrics.at(0.2), metrics.at(0.5)
    assert (low["tp"], low["fp"], low["fn"], low["precision"], low["recall"]) == (1, 1, 1, 0.5, 0.5)
    assert (high["tp"], high["fp"], high["precision"]) == (1, 0, 1.0)
    assert high["recall_by_size"] == {"small": 1.0, "medium": None, "large": 0.0}
    assert metrics.at(0.95)["precision"] is None
    assert [row["recall"] for row in metrics.per_class(0.5)] == [1.0, 0.0]


def test_matching_agrees_with_pycocotools():
    """Same true positives as COCOeval at IoU 0.5 on random boxes (no crowds, at most 100 per image)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    rng = np.random.default_rng(0)

    def random_boxes(n):
        top_left = rng.uniform(0, 60, (n, 2))
        return np.concatenate((top_left, top_left + rng.uniform(10, 40, (n, 2))), 1)

    for _ in range(20):
        gt, gt_labels = random_boxes(8), rng.integers(0, 2, 8)
        noisy = gt[rng.integers(0, 8, 20)] + rng.normal(0, 3, (20, 4))
        pred = np.concatenate((noisy, random_boxes(10)))
        labels, scores = rng.integers(0, 2, 30), rng.random(30)
        mine = match_image(pred, labels, scores, gt, gt_labels, np.zeros(8, bool), 0.5)

        def coco_ann(i, box, label, **extra):
            w, h = box[2] - box[0], box[3] - box[1]
            return {"id": i + 1, "image_id": 1, "category_id": int(label), "bbox": [box[0], box[1], w, h],
                    "area": w * h, "iscrowd": 0, **extra}  # fmt: skip

        truth = COCO()
        truth.dataset = {
            "images": [{"id": 1}],
            "categories": [{"id": 0}, {"id": 1}],
            "annotations": [coco_ann(i, b, c) for i, (b, c) in enumerate(zip(gt, gt_labels))],
        }
        truth.createIndex()
        detections = truth.loadRes(
            [{k: v for k, v in coco_ann(i, b, c, score=float(s)).items() if k != "id"}
             for i, (b, c, s) in enumerate(zip(pred, labels, scores))]
        )  # fmt: skip
        evaluator = COCOeval(truth, detections, "bbox")
        evaluator.params.iouThrs = np.array([0.5])
        evaluator.evaluate()
        coco_hits = set()
        for result in evaluator.evalImgs:
            if result is not None and result["aRng"] == evaluator.params.areaRng[0]:
                coco_hits |= {d for d, g in zip(result["dtIds"], result["dtMatches"][0]) if g > 0}
        assert {i + 1 for i in np.flatnonzero(mine.kind == TP)} == coco_hits


def test_split_is_the_trainers_permutation():
    labeled, unlabeled = split_indices(100, 0.1, 42)
    order = torch.randperm(100, generator=torch.Generator().manual_seed(42)).tolist()
    assert (labeled, unlabeled) == (order[:10], order[10:])


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("run") / "final.pt"
    student, teacher = DeTrAdapter.from_variant("S", 3), DeTrAdapter.from_variant("S", 3)
    weights = {f"student.detr.{k}": v for k, v in student.detr.state_dict().items()}
    weights |= {f"teacher.detr.{k}": v for k, v in teacher.detr.state_dict().items()}
    torch.save({"it": 7, "model": weights, "opt": {}, "teacher_ready": True}, path)
    (path.parent / "config.yaml").write_text(yaml.safe_dump({"image_size": 64, "score_thr": 0.4, "amp": False}))
    return path, student, teacher


def test_load_detector_picks_the_requested_weights(checkpoint, tmp_path):
    path, student, teacher = checkpoint
    for role, source in (("auto", teacher), ("student", student)):
        loaded = load_detector(path, role)
        assert loaded.variant == "S" and loaded.net.num_classes == 3 and loaded.iteration == 7
        assert torch.equal(loaded.net.detr.head.class_head.weight, source.detr.head.class_head.weight)
    burn_in = tmp_path / "burn_in.pt"
    torch.save(torch.load(path, weights_only=True) | {"teacher_ready": False}, burn_in)
    assert load_detector(burn_in).role == "student"
    with pytest.raises(ValueError, match="burn-in"):
        load_detector(burn_in, "teacher")


def test_deployment_preprocessing_is_the_teachers_weak_view(checkpoint):
    net = load_detector(checkpoint[0]).net
    images = torch.randint(0, 256, (2, 3, 64, 64), dtype=torch.uint8)
    view, _ = SemiTransform(flip_p=0.0).weak(images)
    with torch.inference_mode():
        logits, boxes, _, _ = DeploymentDetector(net)(images)
        expected = net(view)
    torch.testing.assert_close(logits, expected.pred_logits)
    torch.testing.assert_close(boxes, expected.pred_boxes)


def test_onnx_export_matches_pytorch(checkpoint, tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    detector = load_detector(checkpoint[0])
    path = export_detector_onnx(detector, tmp_path / "model.onnx", 64, category_ids=[1, 2, 5], score_thr=0.4)
    assert read_onnx_metadata(path)["category_ids"] == "[1, 2, 5]"
    images = torch.randint(0, 256, (3, 3, 64, 64), dtype=torch.uint8)  # exported with batch 2
    assert max(check_onnx_parity(detector, path, images).values()) < 1e-3


def test_evaluation_recovers_ground_truth_in_original_pixels(checkpoint, tmp_path, monkeypatch):
    """A detector that returns the annotations (in normalized coordinates) must score 100%."""
    data = tmp_path / "coco"
    (data / "val2017").mkdir(parents=True)
    (data / "annotations").mkdir()
    Image.new("RGB", (200, 100)).save(data / "val2017" / "a.jpg")
    annotation = {"id": 1, "image_id": 9, "category_id": 5, "bbox": [20, 10, 60, 40], "area": 2400, "iscrowd": 0}
    (data / "annotations" / "instances_val2017.json").write_text(
        json.dumps(
            {
                "images": [{"id": 9, "file_name": "a.jpg", "width": 200, "height": 100}],
                "categories": [{"id": i, "name": f"c{i}"} for i in (1, 2, 5)],
                "annotations": [annotation],
            }
        )
    )

    class Oracle(torch.nn.Module):
        def __init__(self, _net):
            super().__init__()

        def forward(self, images):
            boxes = torch.tensor([[[0.25, 0.3, 0.3, 0.4], [0.8, 0.8, 0.1, 0.1]]]).expand(len(images), -1, -1)
            scores = torch.tensor([[0.9, 0.2]]).expand(len(images), -1)
            return None, boxes, scores, torch.full((len(images), 2), 2)

    monkeypatch.setattr(cli, "DeploymentDetector", Oracle)
    report = cli.eval_pseudo_main(
        "test",
        ["--checkpoint", str(checkpoint[0]), "--data-root", str(data), "--num-workers", "0",
         "--output-dir", str(tmp_path / "out"), "--device", "cpu"],
    )  # fmt: skip
    result = report["at_score_thr"]
    assert (result["tp"], result["fp"], result["fn"]) == (1, 0, 0)
    assert result["mean_tp_iou"] == pytest.approx(1.0)
    (pseudo,) = json.loads((tmp_path / "out" / "pseudo_labels.json").read_text())
    assert pseudo["image_id"] == 9 and pseudo["category_id"] == 5
    assert pseudo["bbox"] == pytest.approx([20, 10, 60, 40])
    assert (tmp_path / "out" / "images" / "9.jpg").exists()


def test_deformable_checkpoint_reloads_and_exports_to_onnx(tmp_path):
    torch.manual_seed(0)
    options = {
        "attention": "deformable",
        "deformable_levels": 2,
        "deformable_points": 3,
        "box_refine": False,
        "deformable_impl": "torch",
    }
    student = DeTrAdapter.from_variant("S", 3, **options)
    for name, p in student.detr.named_parameters():  # make the sampling offsets matter
        if "sampling_offsets.weight" in name or "attention_weights.weight" in name:
            torch.nn.init.normal_(p, std=0.05)
    weights = {f"student.detr.{k}": v for k, v in student.detr.state_dict().items()}
    path = tmp_path / "final.pt"
    torch.save({"it": 3, "model": weights, "opt": {}, "teacher_ready": False}, path)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"image_size": 64}))
    loaded = load_detector(path, deformable_impl="torch")
    arch = loaded.net.detr.arch
    assert (arch.attention, arch.deformable_levels, arch.deformable_points, arch.box_refine) == (
        "deformable",
        2,
        3,
        False,
    )
    images = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        torch.testing.assert_close(student.eval()(images).pred_boxes, loaded.net(images).pred_boxes)
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    onnx_path = export_detector_onnx(loaded, tmp_path / "model.onnx", 64)
    assert read_onnx_metadata(onnx_path)["attention"] == "deformable"
    for batch in (1, 3):  # dynamic batch axis
        assert (
            max(check_onnx_parity(loaded, onnx_path, (torch.rand(batch, 3, 64, 64) * 255).to(torch.uint8)).values())
            < 1e-3
        )


def test_onnx_export_selects_torch_impl_explicitly_for_a_default_loaded_detector(tmp_path):
    pytest.importorskip("onnx")
    student = DeTrAdapter.from_variant("S", 3, attention="deformable", deformable_levels=1, deformable_impl="torch")
    weights = {f"student.detr.{k}": v for k, v in student.detr.state_dict().items()}
    torch.save({"it": 1, "model": weights, "opt": {}, "teacher_ready": False}, tmp_path / "final.pt")
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"image_size": 64}))
    loaded = load_detector(tmp_path / "final.pt")  # default impl: kernels (CUDA only)
    assert loaded.net.detr.arch.deformable_impl == "kernels"
    export_detector_onnx(loaded, tmp_path / "model.onnx", 64)
    assert (tmp_path / "model.onnx").exists()
    with pytest.raises(RuntimeError, match="deformable_impl='torch'"):  # eval on CPU with the default: an error
        load_detector(tmp_path / "final.pt").net(torch.rand(1, 3, 64, 64))
