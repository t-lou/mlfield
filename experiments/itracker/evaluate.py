"""Evaluate a checkpoint: python -m experiments.itracker.evaluate --checkpoint best.pt --gazecapture ROOT"""

import argparse
import json
from pathlib import Path

from components.utils.logger import configure_logger, logger
from components.utils.train_utils import get_device, resolve_amp

from .checkpoint import load_model
from .data import build_concat, build_val_loader
from .engine import evaluate
from .train import add_source_arguments, sources_from_args

SOURCE_KEYS = {"name", "root", "split", "held_out"}  # everything else is a preprocessing option of the dataset


def _key(name: str) -> str:
    return name.lower().replace("_", "").replace("-", "")


def inherit_dataset_options(sources: list[dict], cfg) -> list[dict]:
    """Add the preprocessing options (``eye_scale``, ``face_scale``, ``project``, ...) used in training.

    The command line only names roots and splits. Without this, a model trained with e.g. ``eye_scale: 1.2``
    would silently be evaluated on differently cropped eyes.
    """
    trained = {}
    for source in [*cfg.data.val_sources, *cfg.data.train_sources]:  # training sources win
        trained[_key(source["name"])] = {k: v for k, v in source.items() if k not in SOURCE_KEYS}
    return [{**trained.get(_key(s["name"]), {}), **s} for s in sources]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    add_source_arguments(parser)
    parser.add_argument("--split", default="test", help="GazeCapture split (MPIIGaze: the --held-out participants)")
    parser.add_argument("--output-dir", default="runs/itracker_eval")
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    configure_logger("itracker evaluate", log_dir=output)
    device = get_device()
    model, cfg = load_model(args.checkpoint, device)
    sources = sources_from_args(args, args.split, "test")
    if not sources:
        parser.error("give --gazecapture and/or --mpiigaze (with --held-out)")
    sources = inherit_dataset_options(sources, cfg)
    dataset = build_concat(sources, cfg.data)
    loader = build_val_loader(dataset, args.batch_size or cfg.train.batch_size, cfg.train.num_workers)

    metrics = evaluate(model, loader, device, resolve_amp(device, cfg.train.amp))
    report = {"checkpoint": args.checkpoint, "sources": sources, "samples": len(dataset), "metrics": metrics}
    (output / "report.json").write_text(json.dumps(report, indent=2))
    logger.info(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
