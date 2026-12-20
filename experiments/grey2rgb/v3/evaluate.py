"""Evaluate v1, v2 or v3 checkpoints on the same data.

python -m experiments.grey2rgb.v3.evaluate --checkpoint runs/x/best.pt --data /data/test --output-dir runs/x/eval

``report.json`` / ``per_image.json`` have the v2 format, so ``v2.compare`` works on them. v1/v2 checkpoints are
scored by the v2 code; v3 checkpoints are sampled and additionally get diversity metrics.
"""

import argparse
import json
from pathlib import Path

from components.dataset.crop_dataset import CropDataset, ResizeShorterSide, sample_keys
from components.dataset.image_only_dataset import ImageOnlyDataset
from components.utils.logger import configure_logger, logger
from components.utils.train_utils import get_device

from experiments.grey2rgb.v2.config import SemanticConfig
from experiments.grey2rgb.v2.engine import evaluate_loader
from experiments.grey2rgb.v2.teacher import SemanticTeacher

from .checkpoint import load_model
from .engine import build_val_loader, evaluate_samples
from .model import FlowColorizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", nargs="+", required=True, help="in-distribution held-out folders / .zip / .tar")
    parser.add_argument("--ood", nargs="*", default=[], metavar="NAME=PATH", help="named out-of-distribution sets")
    parser.add_argument("--output-dir", default="runs/grey2rgb_v3_eval")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-samples", type=int, help="v3 only")
    parser.add_argument("--steps", type=int, help="v3 only: sampler steps")
    parser.add_argument(
        "--bin-guidance",
        type=float,
        help="v3 + loss.kind=color_bins only: share of the color-bin estimate in the sampler (0 = pure flow), "
        "needs no retraining: run once per value into different --output-dir folders",
    )
    parser.add_argument(
        "--cfg",
        type=float,
        help="v3 trained with flow.cond_dropout > 0 only: classifier-free guidance scale (1 = off), "
        "needs no retraining",
    )
    parser.add_argument("--parallel", type=int, default=1, help="v3 only: samples per forward pass (more memory)")
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--teacher", default="none", help="dino / dino-v2 / mae / ijepa: enables sem_dist")
    parser.add_argument(
        "--teacher-checkpoint",
        help="weights of the teacher; also replaces the stored path of a model trained with model.semantic_input",
    )
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    configure_logger("colorization v3 evaluate", log_dir=output)
    device = get_device()
    model, cfg = load_model(args.checkpoint, device, not args.no_ema, args.teacher_checkpoint)
    generative = isinstance(model, FlowColorizer)
    if generative and args.steps:
        model.cfg.sample_steps = args.steps
    if args.bin_guidance is not None:
        if not generative or model.bins is None:
            parser.error("--bin-guidance needs a v3 checkpoint trained with loss.kind=color_bins")
        if not 0 <= args.bin_guidance <= 1:
            parser.error("--bin-guidance must be in [0, 1]")
        model.cfg.bin_guidance = args.bin_guidance
    if args.cfg is not None:
        if not generative or getattr(model.net, "null_emb", None) is None:
            parser.error("--cfg needs a v3 checkpoint trained with flow.cond_dropout > 0")
        if args.cfg < 0:
            parser.error("--cfg must be >= 0")
        model.cfg.guidance_scale = args.cfg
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
        preview = output / f"preview_{name}.png"
        if generative:
            metrics, per_image[name] = evaluate_samples(
                model,
                loader,
                device,
                d.gray_mode,
                amp,
                args.num_samples or cfg.flow.num_samples,
                teacher=teacher,
                preview_path=preview,
                keep_per_image=True,
                parallel=args.parallel,
            )
        else:
            metrics, per_image[name] = evaluate_loader(
                model, loader, device, d.gray_mode, amp, teacher, preview, keep_per_image=True
            )
        report[name] = {"data": paths, "images": len(dataset), "metrics": metrics}

    version = getattr(cfg, "version", 1)
    (output / "report.json").write_text(
        json.dumps(
            {
                "checkpoint": args.checkpoint,
                "version": version,
                "bin_guidance": model.cfg.bin_guidance if generative and model.bins is not None else None,
                "guidance_scale": model.cfg.guidance_scale if generative else None,
                "sets": report,
            },
            indent=2,
        )
    )
    (output / "per_image.json").write_text(json.dumps(per_image))
    logger.info(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
