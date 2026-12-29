"""Train using COCO-format data and, optionally, a separate unlabeled image folder.

Without --unlabeled-root, --labeled-ratio 1.0 uses all images for supervised-only
training. A ratio strictly between 0 and 1 (default 0.1) splits the COCO train split once using
--split-seed (default 42); the labeled count is rounded down. Keep the annotation
file and split options unchanged when resuming or comparing runs. For a supervised
baseline on the same subset, set --burn-in-iters equal to --total-iters.
The improved DETR loss uses background weight 0.1 and coordinate-summed L1.
Exclude crowd boxes from supervised matching with --exclude-crowd true; queries
over crowd regions are still treated as background when unmatched.
With --unlabeled-root, use the whole labeled split and the external folder.
After burn-in, logs include pseudo-labels per image, their count, and their mean
teacher confidence (n/a when none pass the threshold). Confidence is not accuracy.
Evaluate COCO bounding-box mAP on val2017 every --eval-interval iterations and
at the end; --eval-batch-size controls validation memory. The student is evaluated
until the EMA teacher is initialized, then the teacher is evaluated.
Evaluation requires pycocotools and annotations/instances_val2017.json.
Large detection batches with worker prefetching require a higher open-file limit
(e.g. ``ulimit -Sn 65536`` before launching); each target tensor is shared separately.
Custom batches support pinning so queued pinned batches release shared-memory descriptors.

python experiments/semi_detr/train.py --data-root ./data/coco --labeled-ratio 1.0
python experiments/semi_detr/train.py --data-root ./data/coco --labeled-ratio 0.1
python experiments/semi_detr/train.py --data-root ./data/coco --labeled-ratio 0.1 --burn-in-iters 120000 --total-iters 120000
python experiments/semi_detr/train.py --data-root ./data/coco --unlabeled-root ./data/unlabeled
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root -> `components`

import argparse

from components.semi_detr.builders import build_datasets, build_detr, build_evaluator
from components.semi_detr.checkpoint import validate_resume_architecture, validate_resume_training_config
from components.semi_detr.semi_detr import SemiDETR
from components.semi_detr.semi_detr_data import LabeledDataset, UnlabeledDataset
from components.semi_detr.semi_detr_defs import SemiDETRConfig
from components.semi_detr.semi_detr_transform import SemiTransform
from components.semi_detr.trainer import SemiDETRTrainer
from components.utils.config import parse_config_args
from components.utils.logger import logger
from components.utils.run import setup_run


def parse_args() -> SemiDETRConfig:
    p = argparse.ArgumentParser(description="Train Semi-DETR using COCO data and optional external unlabeled images.")
    help_text = {
        "unlabeled_root": "External unlabeled image folder; omit to split the labeled COCO split.",
        "labeled_ratio": "Fraction labeled without an external folder; 1.0 is supervised-only (default: 0.1).",
        "split_seed": "Seed for the fixed COCO split (default: 42).",
        "exclude_crowd": "Exclude COCO crowd annotations from supervised matching (default: false).",
        "detr_loss_recipe": "Set loss recipe: legacy or improved (default: legacy).",
        "burn_in_iters": "Supervised-only iterations before semi-supervised training (default: 30000).",
        "total_iters": "Total training iterations (default: 120000).",
        "eval_interval": "Evaluate on COCO val2017 every N iterations and at the end (default: 5000).",
        "eval_batch_size": "Validation batch size (default: 8).",
        "detr_attention": "standard, or deformable for Deformable DETR (much faster convergence; see deformable_*).",
        "deformable_levels": "Deformable: pyramid levels 1-4 (default: 2 = strides 16/32; 3 adds stride 8, ~4x slower).",
        "deformable_points": "Deformable: sampled points per head and level (default: 4).",
        "box_refine": "Deformable: refine boxes layer by layer (default: true).",
        "aux_loss": "Deformable: one-to-one set loss on every decoder layer (default: true).",
        "deformable_low_memory": "Deformable: recompute sampling in backward; less memory, slower, torch impl (default: false).",
        "deformable_impl": "Deformable: kernels = prebuilt hub CUDA kernel (default, pip install kernels, no fallback); torch = pure PyTorch (slower, explicit).",
    }
    return parse_config_args(p, SemiDETRConfig, "experiments/semi_detr/default_semi_detr.yaml", help_text=help_text)


def main() -> None:
    cfg = parse_args()
    if cfg.image_size < 1:
        raise ValueError("image_size must be positive")
    if cfg.detr_loss_recipe not in ("legacy", "improved"):
        raise ValueError("detr_loss_recipe must be 'legacy' or 'improved'")
    validate_resume_architecture(cfg)
    validate_resume_training_config(cfg)
    output_dir = Path(cfg.output_dir)
    if (
        not cfg.resume
        and output_dir.exists()
        and ((output_dir / "final.pt").exists() or any(output_dir.glob("iter_*.pt")))
    ):
        raise FileExistsError(f"Training checkpoints already exist in {output_dir}; choose a fresh output directory")
    setup_run("semi_detr", cfg.output_dir, cfg)
    tf = SemiTransform()
    labeled_base, unlabeled_base = build_datasets(cfg)
    logger.info(
        "Dataset: labeled=%d unlabeled=%d %s",
        len(labeled_base),
        len(unlabeled_base) if unlabeled_base is not None else 0,
        (
            f"external_unlabeled={cfg.unlabeled_root}"
            if cfg.unlabeled_root
            else f"labeled_ratio={cfg.labeled_ratio} split_seed={cfg.split_seed}"
        ),
    )
    model = SemiDETR(build_detr(cfg), cfg)
    trainer = SemiDETRTrainer(
        model,
        cfg,
        LabeledDataset(labeled_base, tf),
        UnlabeledDataset(unlabeled_base, tf, two_strong_views=cfg.cqc_enabled) if unlabeled_base is not None else None,
        evaluator=build_evaluator(cfg, labeled_base),
    )
    trainer.train()


if __name__ == "__main__":
    main()
