"""Export and folder inference tests without pretrained weights or external images."""

from dataclasses import asdict

import numpy as np
import pytest
import torch
from components.utils.checkpoint_io import save_checkpoint
from components.utils.onnx_export import OnnxModel
from PIL import Image

from .config import default_config
from .export_onnx import export_checkpoint
from .model import build_model
from .visualize import FaceEyesDetector, prepare_inputs, visualize


@pytest.fixture(params=[("itracker", True), ("gazetr", True), ("gazetr", False)])
def exported_model(request, tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    arch, use_grid = request.param
    cfg = default_config(arch)
    cfg.data.image_size, cfg.data.grid_size = 64, 7
    cfg.model.conv_channels = (8, 16, 24, 8)
    cfg.gazetr.depth, cfg.gazetr.use_grid = 1, use_grid
    model = build_model(cfg).eval()
    checkpoint, output = tmp_path / "model.pt", tmp_path / "model.onnx"
    save_checkpoint(checkpoint, asdict(cfg), model=model.state_dict())
    export_checkpoint(checkpoint, output)
    return model, output


def test_export_matches_checkpoint_for_dynamic_batches(exported_model):
    model, path = exported_model
    onnx_model = OnnxModel(path)
    for batch in (1, 3):
        image = torch.randint(0, 256, (batch, 3, 64, 64), dtype=torch.uint8)
        left = torch.randint(0, 256, (batch, 3, 64, 64), dtype=torch.uint8)
        right = torch.randint(0, 256, (batch, 3, 64, 64), dtype=torch.uint8)
        grid = torch.rand(batch, 7, 7)
        inputs = {"face": image, "left_eye": left, "right_eye": right, "face_grid": grid}
        with torch.no_grad():
            expected = model(image, left, right, grid)
        actual = onnx_model(*(inputs[name] for name in onnx_model.input_names))["gaze"]
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


def test_detector_eye_order_and_missing_eye():
    class Cascade:
        def __init__(self, boxes):
            self.boxes = boxes

        def detectMultiScale(self, *args, **kwargs):
            return self.boxes

    detector = FaceEyesDetector.__new__(FaceEyesDetector)
    detector.face = Cascade([(10, 10, 80, 80)])
    detector.eye = Cascade([(10, 15, 20, 10), (50, 15, 20, 10)])
    image = Image.new("RGB", (100, 100))
    boxes, error = detector.detect(image, True)
    assert error is None
    assert boxes["right_eye"] == (20, 25, 20, 10)
    assert boxes["left_eye"] == (60, 25, 20, 10)
    detector.eye = Cascade([(10, 15, 20, 10), (12, 16, 19, 9)])
    assert detector.detect(image, True)[1] == "Could not detect both eyes"


def test_preprocessing_uses_face_grid_and_eye_scaling():
    image = Image.new("RGB", (100, 100), (25, 50, 75))
    boxes = {"face": (20, 20, 40, 40), "left_eye": (45, 30, 10, 5), "right_eye": (25, 30, 10, 5)}
    inputs, crops = prepare_inputs(image, boxes, 64, 10, boxes.keys() | {"face_grid"}, 1, 2, True)
    assert inputs["face"].dtype == torch.uint8 and inputs["face"].shape == (1, 3, 64, 64)
    assert crops["left_eye"].tolist() == [40, 22.5, 20, 20]
    assert inputs["face_grid"].sum().item() == 16


def test_visualize_success_and_failure(exported_model, tmp_path, monkeypatch, caplog):
    _, onnx_path = exported_model
    folder, output = tmp_path / "photos", tmp_path / "out"
    folder.mkdir()
    Image.new("RGB", (100, 100), "white").save(folder / "one.jpg")
    Image.new("RGB", (100, 100), "white").save(folder / "two.png")
    boxes = {"face": (20, 20, 60, 60), "left_eye": (55, 35, 10, 10), "right_eye": (35, 35, 10, 10)}
    results = iter([(boxes, None), (None, "No face detected")])
    monkeypatch.setattr(FaceEyesDetector, "__init__", lambda self: None)
    monkeypatch.setattr(FaceEyesDetector, "detect", lambda *args: next(results))
    visualize(folder, onnx_path, output)
    assert "No face detected" in caplog.text
    assert {p.name for p in output.iterdir()} == {"one.jpg.png", "two.png.png"}
    assert Image.open(output / "one.jpg.png").size == (420, 320)
    assert np.asarray(Image.open(output / "one.jpg.png")).shape == (320, 420, 3)
    monkeypatch.setattr(FaceEyesDetector, "detect", lambda *args: (None, "No face detected"))
    with pytest.raises(RuntimeError, match="No gaze predictions"):
        visualize(folder, onnx_path, output)


def test_visualize_rejects_same_directory(tmp_path):
    with pytest.raises(ValueError, match="different"):
        visualize(tmp_path, tmp_path / "unused.onnx", tmp_path)
