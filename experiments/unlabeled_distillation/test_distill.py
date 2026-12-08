import torch
from experiments.unlabeled_distillation.distill import RepresentationDistillation


def test_representation_distillation_matches_patch_grid():
    torch.manual_seed(0)
    criterion = RepresentationDistillation(
        student_dim=64,
        teacher_dim=32,
        patch_weight=1.0,
        global_weight=0.5,
    )
    student_tokens = torch.randn(2, 1 + 16, 64)
    teacher_map = torch.randn(2, 32, 4, 4)
    losses = criterion(student_tokens, teacher_map, student_grid=(4, 4))
    assert set(losses) == {"loss", "patch", "global"}
    assert all(torch.isfinite(value) for value in losses.values())
    losses["loss"].backward()
    assert criterion.projector[0].weight.grad is not None
