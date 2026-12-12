"""Evaluate v1 or v2 checkpoints on in-distribution and out-of-distribution sets with identical code.

python -m experiments.grey2rgb.v2.evaluate --checkpoint runs/x/best.pt --data /data/test \
    --ood paintings=/data/ood/paintings archive=/data/ood/old_photos --output-dir runs/x/eval

Same data order and center crops for every checkpoint, so ``report.json`` / ``per_image.json`` of different
checkpoints are directly comparable (see ``compare.py``).
"""

import argparse
import json
from pathlib import Path

from components.dataset.crop_dataset import CropDataset, ResizeShorterSide, sample_keys
from components.dataset.image_only_dataset import ImageOnlyDataset
from components.utils.logger import configure_logger, logger
from components.utils.train_utils import get_device

from .checkpoint import load_model
from .config import SemanticConfig
from .engine import build_val_loader, evaluate_loader
from .teacher import SemanticTeacher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", nargs="+", required=True, help="in-distribution held-out folders / .zip / .tar")
    parser.add_argument("--ood", nargs="*", default=[], metavar="NAME=PATH", help="named out-of-distribution sets")
    parser.add_argument("--output-dir", default="runs/grey2rgb_v2_eval")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--teacher", default="none", help="dino / dino-v2 / mae / ijepa: enables sem_dist")
    parser.add_argument("--teacher-checkpoint")
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    configure_logger("colorization v2 evaluate", log_dir=output)
    device = get_device()
    model, cfg = load_model(args.checkpoint, device, use_ema=not args.no_ema)
    d = cfg.data
    teacher = (
        SemanticTeacher(SemanticConfig(args.teacher, args.teacher_checkpoint), device)
        if args.teacher != "none"
        else None
    )
    sets = {"in_dist": args.data, **{n: [p] for n, p in (item.split("=", 1) for item in args.ood)}}

    amp = "off" if device.type == "cpu" else "bf16"
    report, per_image = {}, {}
    for name, paths in sets.items():
        base = ImageOnlyDataset(paths, ResizeShorterSide(d.resize_size), d.prefetch_threads)
        sample_keys(base)  # deterministic folder order
        dataset = CropDataset(base, list(range(len(base))), d.image_size, substitute=False)
        loader = build_val_loader(dataset, args.batch_size or cfg.train.batch_size, cfg.train.num_workers)
        metrics, per_image[name] = evaluate_loader(
            model, loader, device, d.gray_mode, amp, teacher, output / f"preview_{name}.png", keep_per_image=True
        )
        report[name] = {"data": paths, "images": len(dataset), "metrics": metrics}

    version = getattr(cfg, "version", 1)
    (output / "report.json").write_text(
        json.dumps({"checkpoint": args.checkpoint, "version": version, "sets": report}, indent=2)
    )
    (output / "per_image.json").write_text(json.dumps(per_image))
    logger.info(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
