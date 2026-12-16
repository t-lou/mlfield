"""Compare trained models on the same data:
python -m experiments.itracker.compare --checkpoints runs/itracker/best.pt runs/gazetr/best.pt --gazecapture ROOT
"""

import argparse
import json
from pathlib import Path

from components.utils.logger import configure_logger, logger

from .evaluate import evaluate_checkpoint
from .train import add_source_arguments, sources_from_args


def format_table(reports: list[dict]) -> str:
    rows = [("arch", "params (M)", "samples", "error (cm)", "loss", "checkpoint")]
    for r in reports:
        m = r["metrics"]
        rows.append(
            (
                r["arch"],
                f"{r['parameters'] / 1e6:.1f}",
                str(r["samples"]),
                f"{m['error_cm']:.3f}",
                f"{m['loss']:.3f}",
                r["checkpoint"],
            )
        )
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(cell.ljust(w) for cell, w in zip(row, widths)) for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    add_source_arguments(parser)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output-dir", default="runs/compare")
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    configure_logger("itracker compare", log_dir=output)
    sources = sources_from_args(args, args.split, "test")
    if not sources:
        parser.error("give --gazecapture and/or --mpiigaze (with --held-out)")
    cache: dict = {}
    reports = [evaluate_checkpoint(path, sources, args.batch_size, cache) for path in args.checkpoints]
    (output / "comparison.json").write_text(json.dumps(reports, indent=2))
    logger.info("\n" + format_table(reports))


if __name__ == "__main__":
    main()
