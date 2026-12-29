"""Shared types, config and the DETR contract for Semi-DETR.

Conventions
-----------
* Boxes are always (cx, cy, w, h), normalized to [0, 1] w.r.t. the (unpadded) image.
* A *target* is ``{"labels": LongTensor[N], "boxes": FloatTensor[N, 4]}``.
* The class-logit layout is detector-specific (``class_activation``): "softmax" = ``[B, Q, C+1]`` with
  the no-object class last (components.detection.detr), "sigmoid" = ``[B, Q, C]`` (Deformable/DINO-DETR).
  Framework code only sees foreground probabilities via ``DETRAdapter.class_probs``.

The only thing Semi-DETR needs from the underlying detector is the ``DETRAdapter`` contract below.
Everything else (EMA teacher, pseudo-labels, hybrid matching, query consistency, training loop)
lives in this package and is detector-agnostic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum

from torch import Tensor, nn

Target = dict[str, Tensor]


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class SemiDETRConfig:
    # NOTE: numeric defaults are placeholders; align them with the paper / your DETR recipe.

    # --- detector ---
    detr_variant: str = "S"  # components.detection.detr.DetrVariant name: S / M / L / XL
    gradient_checkpointing: bool = False
    # "deformable" = Deformable DETR (multi-scale deformable attention, much faster convergence);
    # the options below only apply to it. See components.detection.deformable_transformer.
    detr_attention: str = "standard"  # "standard" or "deformable"
    deformable_levels: int = (
        2  # pyramid levels from the stride-16 ViT map: 2 = strides 16/32; 3 adds stride 8 (4x tokens)
    )
    deformable_points: int = 4  # sampled points per attention head and level
    box_refine: bool = True  # iterative box refinement across decoder layers
    aux_loss: bool = True  # one-to-one set loss on every decoder layer (training only)
    deformable_low_memory: bool = False  # recompute sampling in backward: less memory, slower (torch impl only)
    # "kernels": prebuilt hub CUDA kernel (default; needs `pip install kernels` + CUDA; errors instead of falling
    # back). "torch": pure PyTorch, the explicit alternative (CPU, no hub access, slower).
    deformable_impl: str = "kernels"
    detr_loss_recipe: str = "legacy"  # legacy or improved (background weight 0.1 and summed L1)

    # --- data / loading ---
    num_classes: int = 80
    data_root: str = "./data/kaggle/coco/coco2017"
    labeled_split: str = "train"
    exclude_crowd: bool = False
    unlabeled_root: str | None = None
    labeled_ratio: float = 0.1  # fraction labeled without unlabeled_root; 1.0 selects supervised-only training
    split_seed: int = 42
    image_size: int = 640
    batch_labeled: int = 128
    batch_unlabeled: int = 128
    num_workers: int = 8
    prefetch_factor: int = 4
    pin_memory: bool = True
    persistent_workers: bool = True

    # --- schedule ---
    burn_in_iters: int = 30_000  # supervised-only phase before the teacher is created
    hybrid_switch_iter: int = 20_000  # iters after burn-in spent in the one-to-many-only stage
    total_iters: int = 120_000
    warmup_iters: int = 1_000
    lr: float = 2e-4
    weight_decay: float = 1e-4
    grad_clip: float = 0.1
    amp: bool = True  # bf16 autocast
    split_backward: bool = True  # backward supervised and unsupervised losses separately (lower peak memory)

    # --- teacher / pseudo labels ---
    ema_decay: float = 0.999
    score_thr: float = 0.4
    plm_enabled: bool = False  # cost-based pseudo-label mining (needs a cost fn, see model)
    plm_min_samples: int = 32

    # --- stage-wise hybrid matching ---
    o2m_topk: int = 4
    o2o_weight: float = 1.0  # one-to-one weight in the hybrid stage
    o2m_weight: float = 1.0
    o2m_w_cls: float = 1.0
    o2m_w_l1: float = 5.0
    o2m_w_giou: float = 2.0

    # --- cross-view query consistency ---
    cqc_enabled: bool = True
    cqc_weight: float = 1.0
    cqc_temperature: float = 0.1
    cqc_detach_target: bool = False

    # --- unsupervised loss scale ---
    unsup_weight: float = 1.0

    # --- bookkeeping ---
    log_interval: int = 50
    ckpt_interval: int = 5_000
    eval_interval: int = 5_000
    eval_batch_size: int = 8
    output_dir: str = "runs/semi_detr"
    resume: str | None = None


class Stage(StrEnum):
    BURN_IN = "burn_in"  # supervised only, no teacher
    SEMI_O2M = "semi_o2m"  # + unlabeled: one-to-many assignment on pseudo labels
    SEMI_HYBRID = "semi_hybrid"  # + unlabeled: one-to-one and one-to-many together


# --------------------------------------------------------------------------- #
# Views
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ViewMeta:
    """Geometric state of a view relative to the dataset's base image (extend as needed)."""

    hflip: bool = False


# --------------------------------------------------------------------------- #
# DETR contract
# --------------------------------------------------------------------------- #
@dataclass
class DETROutput:
    pred_logits: Tensor  # [B, Q, C]
    pred_boxes: Tensor  # [B, Q, 4] cxcywh in [0, 1]
    query_embeds: Tensor | None = None  # [B, Q, D] final decoder-layer query features
    aux_outputs: list[dict[str, Tensor]] = field(default_factory=list)  # per-layer logits/boxes
    extras: dict = field(default_factory=dict)  # e.g. encoder proposals / denoising outputs

    def split(self, n: int) -> tuple[DETROutput, DETROutput]:
        """Split a batch-concatenated output into [:n] and [n:] (views, graph preserved)."""

        def cut(o: DETROutput, sl: slice) -> DETROutput:
            return DETROutput(
                o.pred_logits[sl],
                o.pred_boxes[sl],
                None if o.query_embeds is None else o.query_embeds[sl],
                [{k: v[sl] for k, v in a.items()} for a in o.aux_outputs],
            )

        return cut(self, slice(0, n)), cut(self, slice(n, None))


class DETRAdapter(nn.Module, ABC):
    """What Semi-DETR requires from the DETR implementation (wrap yours in ``detr_adapter.py``)."""

    num_classes: int
    class_activation: str = "softmax"  # "softmax" (C+1 logits, no-object last) or "sigmoid" (C logits)

    @abstractmethod
    def class_probs(self, output: DETROutput) -> Tensor:
        """Foreground class probabilities [B, Q, C] (float32), no-object excluded."""

    @abstractmethod
    def forward(self, images: Tensor, masks: Tensor | None = None) -> DETROutput:
        """images [B,3,H,W] (normalized), masks [B,H,W] bool with True = padding."""

    @abstractmethod
    def criterion(
        self, output: DETROutput, targets: list[Target], indices: list[tuple[Tensor, Tensor]] | None = None
    ) -> dict[str, Tensor]:
        """Standard one-to-one (Hungarian) set loss incl. aux layers.
        ``indices``: precomputed final-layer matching (from ``hungarian_match``) to avoid matching twice.
        Returns already-weighted scalar loss terms; every entry is summed into the total loss."""

    @abstractmethod
    def hungarian_match(
        self, output: DETROutput, targets: list[Target], costs: list[Tensor] | None = None
    ) -> list[tuple[Tensor, Tensor]]:
        """One-to-one matching of the final layer: per image (query_idx, target_idx).
        ``costs``: optional precomputed ``matching_cost`` result (avoids recomputing it)."""

    @abstractmethod
    def matching_cost(self, output: DETROutput, targets: list[Target]) -> list[Tensor]:
        """Final-layer matching-cost matrices, per image [Q, N_i] (lower = better).
        Used for one-to-many assignment; must not require grad."""
