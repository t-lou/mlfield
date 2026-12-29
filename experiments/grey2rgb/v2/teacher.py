"""Frozen semantic teacher: a self-supervised ViT from ``components.vit`` used only as a training signal."""

import torch
import torch.nn.functional as F
from components.distillation.teacher_models import TeacherModel, create_teacher_model
from torch.utils.checkpoint import checkpoint

from .config import SemanticConfig


class SemanticTeacher:
    """Wraps ``create_teacher_model``. ``features`` returns patch features (B, D, h, w) of an RGB batch in [0, 1].

    The teacher always sees *color* images (the ground truth, or the prediction in the perceptual loss): it is the
    reference for "what is in this scene", which the grayscale student has to infer on its own.
    """

    def __init__(self, cfg: SemanticConfig, device: torch.device):
        teacher: TeacherModel | None = create_teacher_model(
            cfg.teacher,
            cfg.checkpoint,
            cfg.variant,
            input_size=cfg.input_size,
            random_init=cfg.random_init,
            # We pass [0, 1] RGB. The in-house DINO was trained on exactly that (no normalization in
            # ``dino_transform``); MAE, I-JEPA and the official DINO backbones expect ImageNet statistics.
            input_norm="none" if cfg.teacher.lower() == "dino" else "imagenet",
        )
        if teacher is None:
            raise ValueError("SemanticTeacher needs semantic.teacher != 'none'")
        self.recompute_grad = cfg.recompute_grad
        self.teacher = teacher.to(device)
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

    @property
    def dim(self) -> int:
        return self.teacher.feature_dim

    def features(self, rgb: torch.Tensor, grad: bool = False) -> torch.Tensor:
        """``grad=True`` lets gradients flow to ``rgb`` (teacher weights stay frozen), for the perceptual loss.

        NOTE: ``extract_features`` is decorated with ``torch.no_grad``; the grad path calls the undecorated
        function through ``__wrapped__``. Cleaner long-term: a public ``grad`` flag in ``components/vit``.
        """
        if not grad:
            return self.teacher.extract_features(rgb)[0]
        if self.recompute_grad and torch.is_grad_enabled():
            return checkpoint(self._features_with_grad, rgb, use_reentrant=False)
        return self._features_with_grad(rgb)

    def _features_with_grad(self, rgb: torch.Tensor) -> torch.Tensor:
        return type(self.teacher).extract_features.__wrapped__(self.teacher, rgb)[0]


def cosine_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per image: mean over positions of 1 - cos between feature vectors. Inputs (B, D, h, w) -> (B,)."""
    if a.shape[-2:] != b.shape[-2:]:
        a = F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False)
    return (1 - F.cosine_similarity(a.float(), b.float(), dim=1)).mean(dim=(1, 2))
