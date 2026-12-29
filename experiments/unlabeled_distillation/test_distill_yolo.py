import json

import numpy as np
import torch
from components.detection.yolo import ConvBlock as SharedConvBlock
from experiments.unlabeled_distillation import distill_yolo
from experiments.unlabeled_distillation.distill_yolo import (
    ConvBlock,
    YOLODistillationConfig,
    YOLODistillationModel,
    YOLOLikeBackbone,
    YOLORepresentationLoss,
    _load_student_state_dict,
)
from experiments.unlabeled_distillation.fake_teacher import FakeTeacher
from PIL import Image


def test_yolo_distillation_reuses_shared_conv_block_and_loads_old_checkpoint_keys():
    assert ConvBlock is SharedConvBlock
    model = YOLOLikeBackbone("N", teacher_dim=32)
    original_state = model.state_dict()
    old_state = {key.replace(".bn.", ".norm."): value.clone() for key, value in original_state.items()}

    reloaded = YOLOLikeBackbone("N", teacher_dim=32)
    _load_student_state_dict(reloaded, old_state)
    for key, value in original_state.items():
        torch.testing.assert_close(reloaded.state_dict()[key], value)

    # checkpoints of the first version have no token_head: that is accepted, anything else missing is not
    first_version = {k: v for k, v in old_state.items() if not k.startswith("token_head.")}
    _load_student_state_dict(YOLOLikeBackbone("N", teacher_dim=32), first_version)
    broken = {k: v for k, v in first_version.items() if not k.startswith("stem.")}
    try:
        _load_student_state_dict(YOLOLikeBackbone("N", teacher_dim=32), broken)
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass


def test_yolo_like_backbone_outputs_p3_p4_p5():
    model = YOLOLikeBackbone("N", teacher_dim=32)
    images = torch.randn(2, 3, 224, 224)
    p3, p4, p5 = model(images)
    assert p3.shape == (2, 128, 28, 28)
    assert p4.shape == (2, 256, 14, 14)
    assert p5.shape == (2, 256, 7, 7)
    assert model.adapters["p3"](p3).shape == (2, 32, 28, 28)
    assert model.token_head(p5.mean((2, 3))).shape == (2, 32)
    assert not any(k.startswith(("adapters.", "token_head.")) for k in model.backbone_state_dict())


def test_yolo_representation_loss_matches_native_grids_and_adds_the_token_term():
    criterion = YOLORepresentationLoss({"p3": 0.5, "p4": 1.0, "p5": 0.5, "token": 0.5})
    student_maps = {
        "p3": torch.randn(2, 32, 28, 28, requires_grad=True),
        "p4": torch.randn(2, 32, 14, 14, requires_grad=True),
        "p5": torch.randn(2, 32, 7, 7, requires_grad=True),
    }
    teacher_map = torch.randn(2, 32, 16, 16)
    token = torch.randn(2, 32, requires_grad=True)
    losses = criterion(student_maps, teacher_map, token, torch.randn(2, 32))
    assert set(losses) == {"p3", "p4", "p5", "token", "loss"}
    assert all(torch.isfinite(loss) for loss in losses.values())
    torch.testing.assert_close(losses["loss"], losses["p3"] + losses["p4"] + losses["p5"] + losses["token"])
    losses["loss"].backward()
    assert token.grad is not None
    assert set(criterion(student_maps, teacher_map)) == {"p3", "p4", "p5", "loss"}  # token term optional


def test_config_accepts_the_old_global_weight_name():
    cfg = YOLODistillationConfig(data_dirs=["x"], weights={"global": 0.25, "p4": 2.0})
    cfg.validate()
    assert cfg.weights == {"p3": 0.5, "p4": 2.0, "p5": 0.5, "token": 0.25}
    assert cfg.target_norm == "layernorm"


def test_every_parameter_gets_a_gradient_so_ddp_needs_no_unused_parameter_search():
    model = YOLODistillationModel(
        YOLOLikeBackbone("N", teacher_dim=32), {"p3": 0.5, "p4": 1.0, "p5": 0.5, "token": 0.5}
    )
    out = model(torch.randn(2, 3, 64, 64), torch.randn(2, 32), torch.randn(2, 32, 4, 4))
    out["loss"].backward()
    assert [n for n, p in model.named_parameters() if p.grad is None] == []


def test_yolo_training_run_end_to_end_on_cpu(tmp_path, monkeypatch):
    images = tmp_path / "images"
    images.mkdir()
    rng = np.random.default_rng(0)
    for i in range(40):
        Image.fromarray(rng.integers(0, 255, (72, 72 + i % 5, 3), dtype=np.uint8)).save(images / f"{i}.jpg")
    monkeypatch.setattr(distill_yolo, "create_teacher_model", lambda *args, **kwargs: FakeTeacher())
    out = tmp_path / "run"
    cfg = YOLODistillationConfig(
        data_dirs=[str(images)],
        teacher="dino-v1",
        image_size=64,
        teacher_input_size=64,
        student_variant="N",
        batch_size=8,
        num_workers=0,
        num_epochs=2,
        warmup_epochs=1,
        val_images=4,
        log_every=1,
        save_every=1,
        amp="off",
        output_dir=str(out),
    )
    cfg.validate()
    distill_yolo.train(cfg)

    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and rows[0]["val"] and "token" in rows[0]["val"]
    exported = torch.load(out / "student.pt", weights_only=False)
    YOLOLikeBackbone("N", teacher_dim=32).load_state_dict(exported["backbone"], strict=False)

    cfg.resume = str(out / "epoch_000.pt")
    distill_yolo.train(cfg)
    assert len((out / "metrics.jsonl").read_text().splitlines()) == 3
