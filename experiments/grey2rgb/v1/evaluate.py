"""Evaluate a checkpoint: python -m experiments.grey2rgb.v1.evaluate --checkpoint best.pt --data /path"""

import argparse
import json
from pathlib import Path

from components.dataset.crop_dataset import CropDataset, ResizeShorterSide, sample_keys
from components.dataset.image_only_dataset import ImageOnlyDataset
from components.utils.logger import configure_logger, logger
from components.utils.train_utils import get_device

from .checkpoint import load_model
from .engine import build_val_loader, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", nargs="+", required=True, help="held-out folders / .zip / .tar")
    parser.add_argument("--output-dir", default="runs/grey2rgb_eval")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--no-ema", action="store_true")
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    configure_logger("colorization evaluate", log_dir=output)
    device = get_device()
    model, cfg = load_model(args.checkpoint, device, use_ema=not args.no_ema)
    d = cfg.data
    base = ImageOnlyDataset(args.data, ResizeShorterSide(d.resize_size), d.prefetch_threads)
    sample_keys(base)  # deterministic folder order
    dataset = CropDataset(base, list(range(len(base))), d.image_size, substitute=False)
    loader = build_val_loader(dataset, args.batch_size or cfg.train.batch_size, cfg.train.num_workers)

    amp = "off" if device.type == "cpu" else "bf16"
    metrics = evaluate(model, loader, device, d.gray_mode, amp, output / "preview.png")
    report = {"checkpoint": args.checkpoint, "data": args.data, "images": len(dataset), "metrics": metrics}
    (output / "report.json").write_text(json.dumps(report, indent=2))
    logger.info(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
