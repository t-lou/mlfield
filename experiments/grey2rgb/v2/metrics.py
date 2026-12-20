"""v1 metrics plus two measures aimed at semantic color errors."""

import torch
from components.utils.color_space import lab_to_rgb, rgb_to_lab

from experiments.grey2rgb.v1.metrics import compute_metrics

from .teacher import SemanticTeacher, cosine_distance

GROSS_DELTA_E = 20.0  # a pixel this far from the truth is a clearly wrong color, not a plausible alternative


def compute_metrics_v2(
    input_l: torch.Tensor,
    pred_ab: torch.Tensor,
    target_rgb: torch.Tensor,
    teacher: SemanticTeacher | None = None,
    target_features: torch.Tensor | None = None,
) -> dict:
    """All values per image. Adds:

    - ``gross_error``: fraction of pixels with delta E > 20. The mean delta E is dominated by small shifts; wrong
      colors of whole objects (a red sky) show up here.
    - ``sem_dist``: 1 - cosine of teacher features, prediction vs ground truth. Pixel metrics punish plausible but
      different colors; this measures whether the image still reads as the same scene (needs ``teacher``).

    ``target_features``: ``teacher.features(target_rgb)`` if the caller already has it (scoring several predictions
    of one image: the ground-truth features are the same every time).
    """
    metrics = compute_metrics(input_l, pred_ab, target_rgb)
    pred_rgb = lab_to_rgb(torch.cat((input_l, pred_ab), dim=1))
    delta_e = (rgb_to_lab(pred_rgb) - rgb_to_lab(target_rgb)).norm(dim=1)
    metrics["gross_error"] = (delta_e > GROSS_DELTA_E).float().mean(dim=(1, 2))
    if teacher is not None:
        if target_features is None:
            target_features = teacher.features(target_rgb)
        metrics["sem_dist"] = cosine_distance(teacher.features(pred_rgb), target_features)
    return metrics
