"""Shared checkpoint loading and COCO evaluation for standalone DETR tools."""

from pathlib import Path

import torch
from components.semi_detr.checkpoint import load_detector
from components.semi_detr.semi_detr_defs import DETROutput, SemiDETRConfig
from components.utils.checkpoint_io import load_checkpoint
from components.utils.logger import logger
from components.vit.detr import DeTr, DetrArchConfig, DetrVariant
from experiments.semi_detr.evaluation import COCOEvaluator


class EvaluationDetector(torch.nn.Module):
    """Expose the evaluation contract without running a distillation teacher."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.num_classes = model.num_classes

    def forward(self, images):
        output, _ = self.model(images, with_teacher=False)
        return DETROutput(output["pred_logits"], output["pred_boxes"])

    @staticmethod
    def class_probs(output):
        return output.pred_logits.float().softmax(-1)[..., :-1]


def build_evaluator(val_loader, category_ids, num_classes, image_size, amp=False):
    cfg = SemiDETRConfig(
        data_root=str(Path(val_loader.dataset.image_dir).parent),
        num_classes=num_classes,
        image_size=image_size,
        eval_batch_size=val_loader.batch_size,
        num_workers=val_loader.num_workers,
        pin_memory=val_loader.pin_memory,
        persistent_workers=val_loader.persistent_workers,
        prefetch_factor=val_loader.prefetch_factor or 2,
        amp=amp,
    )
    return COCOEvaluator(cfg, category_ids)


def load_model(checkpoint_path, device="cpu", image_size=None, backbone_checkpoint=None):
    """Return an eval-mode detector, input size and checkpoint metadata.

    Distillation adapters are training-only. Frozen-DINO models still require
    their backbone at inference; its saved source may be overridden explicitly.
    """
    checkpoint_path = Path(checkpoint_path)
    checkpoint = load_checkpoint(checkpoint_path, mmap=True)
    if "teacher_ready" in checkpoint and "model" in checkpoint:
        detector = load_detector(checkpoint_path)
        logger.info("Evaluating %s at iteration %d (%s)", detector.role, detector.iteration, detector.variant)
        metadata = detector.config
        size = image_size if image_size is not None else metadata.get("image_size")
        model = detector.net
    else:
        state = checkpoint.get("model_state_dict", checkpoint)
        metadata = checkpoint.get("detector_config", {})
        frozen = checkpoint.get("frozen_dino_settings")
        if frozen:
            from components.vit.detr import _load_teacher_model
            from experiments.detr.detr_dino import FrozenDinoDetr

            backbone = _load_teacher_model(
                frozen["backbone"],
                backbone_checkpoint or frozen["backbone_checkpoint"],
                frozen["backbone_variant"],
                device,
                input_size=frozen["backbone_input_size"],
                input_norm=frozen["backbone_input_norm"],
                use_amp=False,
            )
            model = FrozenDinoDetr(
                backbone, frozen["num_classes"], DetrArchConfig(variant=DetrVariant[frozen["variant"].upper()])
            )
            model.load_state_dict(state, strict=True)
            size = image_size if image_size is not None else frozen["image_size"]
        else:
            queries, dim = state["decoder.query_embed.weight"].shape
            variants = [v for v in DetrVariant if (v.num_queries, v.embed_dim) == (queries, dim)]
            if len(variants) != 1:
                raise ValueError(f"Unsupported DETR architecture: {queries} queries, width {dim}")
            patch = state["backbone.patch_embed.proj.weight"].shape[-1]
            grid = state["backbone.pos_embed"].shape[1]
            base_grid = int(grid**0.5)
            if base_grid**2 != grid:
                raise ValueError("DETR positional embeddings must form a square grid")
            arch_options = {}
            if "decoder.reference_points.weight" in state:  # Deformable DETR checkpoint
                levels = state["encoder.level_embed"].shape[0]
                offsets = state["decoder.layers.0.cross_attn.sampling_offsets.weight"].shape[0]
                arch_options = {
                    "attention": "deformable",
                    "deformable_levels": levels,
                    "deformable_points": offsets // (variants[0].num_heads * levels * 2),
                    "box_refine": "head.bbox_heads.1.0.weight" in state,
                }
            model = DeTr(
                num_classes=state["head.class_head.weight"].shape[0] - 1,
                arch=DetrArchConfig(
                    variant=variants[0], vit_patch_size=patch, vit_base_res=base_grid * patch, **arch_options
                ),
            )
            model.load_state_dict(
                {key: value for key, value in state.items() if not key.startswith("teacher_adapter.")}, strict=True
            )
            size = image_size if image_size is not None else metadata.get("image_size")
        model = EvaluationDetector(model)
    if size is None:
        logger.warning("Checkpoint has no input resolution; using 640. Override with --image-size if necessary.")
        size = 640
    if size < 16 or size % 16:
        raise ValueError("image_size must be a positive multiple of 16")
    return model.to(device).eval(), size, metadata
