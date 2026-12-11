"""Mean-teacher baseline and unfinished MixPL extension."""

from __future__ import annotations

import torch
from components.semi_detr.data_types import UnlabeledBatch
from components.semi_detr.semi_detr import SemiDETR
from components.semi_detr.semi_detr_defs import Stage
from torch import Tensor


class MeanTeacher(SemiDETR):
    """Detection mean teacher with empty pseudo-labeled images filtered out."""

    def unsupervised_losses(
        self, unl: UnlabeledBatch, stage: Stage
    ) -> tuple[dict[str, Tensor], dict[str, float | Tensor]]:
        with torch.no_grad():
            output = self.teacher(unl.weak.images, unl.weak.masks)
            pseudo = self.pl_gen(output)
            targets = pseudo.to_targets(unl.weak.metas, unl.strong.metas)

        valid = [i for i, target in enumerate(targets) if len(target["boxes"]) > 0]
        stats = {
            "pseudo_per_img": pseudo.mean_per_image,
            "pseudo_count": sum(len(scores) for scores in pseudo.scores),
            "pseudo_confidence_sum": sum(scores.sum() for scores in pseudo.scores),
        }
        if not valid:
            return {"unsup_empty": unl.strong.images.new_zeros((), requires_grad=True)}, stats

        output = self.student(unl.strong.images[valid], unl.strong.masks[valid])
        losses = self.student.criterion(output, [targets[i] for i in valid])
        return {f"unsup_{k}": self.cfg.unsup_weight * v for k, v in losses.items()}, stats


class MixedPseudoLabels(MeanTeacher):
    """MixPL extension point.

    The unfinished pipeline must mix strong-view pseudo-labeled images with a
    previous-iteration cache, add four-image mosaics, and sample labeled images
    using category-frequency repeat factors.
    """

    def unsupervised_losses(
        self, unl: UnlabeledBatch, stage: Stage
    ) -> tuple[dict[str, Tensor], dict[str, float | Tensor]]:
        raise NotImplementedError("MixPL pseudo-label cache, Mixup, Mosaic and labeled resampling are not implemented")
