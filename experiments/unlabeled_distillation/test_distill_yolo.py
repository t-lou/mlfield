import torch
from components.cnn.yolo import ConvBlock as SharedConvBlock
from experiments.unlabeled_distillation.distill_yolo import (
    ConvBlock,
    YOLOLikeBackbone,
    YOLORepresentationLoss,
    _load_student_state_dict,
)


def test_yolo_distillation_reuses_shared_conv_block_and_loads_old_checkpoint_keys():
    assert ConvBlock is SharedConvBlock
    model = YOLOLikeBackbone("N", teacher_dim=32)
    original_state = model.state_dict()
    old_state = {key.replace(".bn.", ".norm."): value.clone() for key, value in original_state.items()}

    reloaded = YOLOLikeBackbone("N", teacher_dim=32)
    _load_student_state_dict(reloaded, old_state)
    for key, value in original_state.items():
        torch.testing.assert_close(reloaded.state_dict()[key], value)


def test_yolo_like_backbone_outputs_p3_p4_p5():
    model = YOLOLikeBackbone("N", teacher_dim=32)
    images = torch.randn(2, 3, 224, 224)
    p3, p4, p5 = model(images)
    assert p3.shape == (2, 128, 28, 28)
    assert p4.shape == (2, 256, 14, 14)
    assert p5.shape == (2, 256, 7, 7)
    assert model.adapters["p3"](p3).shape == (2, 32, 28, 28)


def test_yolo_representation_loss_matches_native_grids():
    criterion = YOLORepresentationLoss({"p3": 0.5, "p4": 1.0, "p5": 0.5, "global": 0.5})
    student_maps = {
        "p3": torch.randn(2, 32, 28, 28, requires_grad=True),
        "p4": torch.randn(2, 32, 14, 14, requires_grad=True),
        "p5": torch.randn(2, 32, 7, 7, requires_grad=True),
    }
    teacher_map = torch.randn(2, 32, 16, 16)
    losses = criterion(student_maps, teacher_map)
    assert set(losses) == {"p3", "p4", "p5", "global", "loss"}
    assert all(torch.isfinite(loss) for loss in losses.values())
    losses["loss"].backward()
