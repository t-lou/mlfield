"""Evaluate a DETR checkpoint on COCO val2017.

python experiments/supervised_baselines/detr/detr_eval.py --checkpoint detr_checkpoints/epoch_100.pth --data-root data/coco

Reports official COCO mAP (IoU 0.50:0.95), AP50 and AP75 in [0, 1].
No visualization threshold or NMS is applied. Supports standalone, frozen-DINO,
and MixPL/Semi-DETR checkpoints. Old standalone checkpoints need --image-size
if they were not trained at 640px. Frozen DINO requires its original backbone.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # project root -> `components`

import argparse
import json

import torch
from components.semi_detr.semi_detr_defs import SemiDETRConfig
from components.utils.device import get_device
from components.utils.logger import configure_logger, logger
from experiments.semi_detr.evaluation import COCOEvaluator
from experiments.supervised_baselines.detr.evaluation import load_model


def evaluate(
    checkpoint,
    data_root,
    image_size=None,
    batch_size=8,
    num_workers=4,
    device=None,
    backbone_checkpoint=None,
    deformable_impl="kernels",
):
    if batch_size < 1 or num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers non-negative")
    device = torch.device(device) if device else get_device()
    model, image_size, metadata = load_model(checkpoint, device, image_size, backbone_checkpoint, deformable_impl)
    with (Path(data_root) / "annotations" / "instances_val2017.json").open() as stream:
        category_ids = sorted(category["id"] for category in json.load(stream)["categories"])
    expected_ids = metadata.get("category_ids")
    if expected_ids is not None and category_ids != expected_ids:
        raise ValueError("Validation category IDs differ from the checkpoint's training categories")
    if expected_ids is None:
        logger.warning("Checkpoint has no category mapping; assuming sorted validation category IDs match training.")
    cfg = SemiDETRConfig(
        data_root=str(data_root),
        num_classes=model.num_classes,
        image_size=image_size,
        eval_batch_size=batch_size,
        num_workers=num_workers,
        amp=False,
        pin_memory=device.type == "cuda",
    )
    metrics = COCOEvaluator(cfg, category_ids)(model)
    logger.info("mAP=%.4f AP50=%.4f AP75=%.4f", metrics["map"], metrics["map50"], metrics["map75"])
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device")
    parser.add_argument("--backbone-checkpoint", help="Override the saved frozen-DINO backbone path")
    parser.add_argument("--output", type=Path, help="Optional JSON metrics file")
    parser.add_argument(
        "--deformable-impl",
        choices=("kernels", "torch"),
        default="kernels",
        help="Deformable DETR sampling: hub CUDA kernel (default, no fallback) or pure PyTorch",
    )
    args = parser.parse_args()
    # the log goes next to the result, else next to the checkpoint (the training run's output directory)
    configure_logger("detr_eval", log_dir=args.output.parent if args.output else Path(args.checkpoint).parent)
    metrics = evaluate(
        args.checkpoint,
        args.data_root,
        args.image_size,
        args.batch_size,
        args.num_workers,
        args.device,
        args.backbone_checkpoint,
        args.deformable_impl,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
