"""Compare saved Sonata checkpoints on a fixed set of point clouds.

By default, checkpoints are discovered in ``train.out_dir`` and point clouds in
``data.data_dir`` from the experiment YAML. The report includes metrics per
checkpoint, changes from the previous checkpoint, and per-cloud metrics in JSON.

Example:
    python -m experiments.ssl.eval_sonata --config experiments/ssl/sonata_config.yml
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from components.utils.config import load_yaml  # noqa: E402
from components.utils.device import get_device  # noqa: E402
from experiments.ssl.export_sonata import _load_checkpoint_model  # noqa: E402
from experiments.ssl.sonata import Sonata, SonataExperimentConfig, SonataFullExport  # noqa: E402
from experiments.ssl.vis_sonata import (  # noqa: E402
    _effective_config,
    _load_cloud,
    _read_teacher_temperature,
    _select_points,
    _voxelize_cloud,
    build_verdict,
    compute_metrics,
    output_point_map,
)

_STEP_RE = re.compile(r"^step_(\d+)$")


@dataclass
class EvalSample:
    path: Path
    xyz: np.ndarray
    feat: np.ndarray
    grid_coord: np.ndarray


def _checkpoint_sort_key(path: Path) -> tuple[int, int, str]:
    match = _STEP_RE.fullmatch(path.stem)
    if match is None:
        return (1, 0, path.name)
    return (0, int(match.group(1)), path.name)


def _discover_checkpoints(directory: Path, explicit: list[Path] | None = None) -> list[Path]:
    paths = explicit if explicit else sorted(directory.glob("step_*.pt"), key=_checkpoint_sort_key)
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"checkpoint file does not exist: {missing[0]}")
    if not paths:
        raise FileNotFoundError(f"no step_*.pt checkpoints found in {directory}")
    return sorted(paths, key=_checkpoint_sort_key)


def _discover_clouds(directory: Path, explicit: list[Path] | None = None) -> list[Path]:
    if explicit:
        paths = explicit
    elif directory.is_file():
        paths = [directory]
    else:
        paths = sorted(
            (path for path in directory.rglob("*") if path.suffix.lower() in {".pcd", ".ply"}),
            key=lambda path: str(path),
        )
    invalid = [path for path in paths if not path.is_file() or path.suffix.lower() not in {".pcd", ".ply"}]
    if invalid:
        raise ValueError(f"evaluation input must be an existing .pcd or .ply file: {invalid[0]}")
    if not paths:
        raise FileNotFoundError(f"no PCD or PLY point clouds found in {directory}")
    return list(paths)


def _load_eval_clouds(
    paths: list[Path],
    config: SonataExperimentConfig,
    seed: int,
) -> list[EvalSample]:
    _, grid = _effective_config(config.model, None)
    samples = []
    for cloud_index, path in enumerate(paths):
        xyz, feat, _ = _load_cloud(path, config.data.coord_fields, config.data.feature_fields)
        xyz, feat, grid_coord = _voxelize_cloud(xyz, feat, grid)
        count = min(len(xyz), config.data.points_per_cloud)
        xyz, feat, indices = _select_points(xyz, feat, count, seed + cloud_index)
        samples.append(EvalSample(path, xyz, feat, grid_coord[indices]))
    return samples


def _stride_factors(model: Sonata) -> tuple[int, ...] | None:
    config = model.cfg
    strides = config.backbone.stride or (2,) * (len(config.backbone.enc_depths) - 1)
    stage = len(config.backbone.enc_depths) - 1 - config.up_cast_level
    if not 0 <= stage < len(config.backbone.enc_depths):
        return None
    return (1, *np.cumprod(strides[:stage]).astype(int).tolist())


def _evaluate_cloud(
    model: Sonata,
    exported: SonataFullExport,
    sample: EvalSample,
    device: torch.device,
    temperature: float,
) -> dict:
    feat = torch.as_tensor(sample.feat, dtype=torch.float32, device=device)
    grid_coord = torch.as_tensor(sample.grid_coord, dtype=torch.long, device=device)
    batch = torch.zeros(len(grid_coord), dtype=torch.long, device=device)
    with torch.inference_mode():
        mask_logits, unmask_logits, features = exported(feat, grid_coord, batch)

    grid_np = sample.grid_coord
    output_count = int(mask_logits.shape[0])
    mapping = output_point_map(grid_np, output_count, _stride_factors(model))
    mask_np = mask_logits.cpu().numpy()[mapping]
    unmask_np = unmask_logits.cpu().numpy()[mapping]
    features_np = features.cpu().numpy()
    metrics, _ = compute_metrics(
        sample.xyz,
        mask_np,
        unmask_np,
        features_np,
        teacher_temp=temperature,
    )
    return metrics


def _aggregate_metrics(cloud_metrics: list[dict]) -> dict:
    if not cloud_metrics:
        raise ValueError("cannot aggregate an empty set of cloud metrics")
    keys = set.intersection(*(set(metrics) for metrics in cloud_metrics))
    aggregate = {
        "n_points": sum(int(metrics["n_points"]) for metrics in cloud_metrics),
        "n_prototypes": int(cloud_metrics[0]["n_prototypes"]),
        "assignment_temperature": float(cloud_metrics[0]["assignment_temperature"]),
        "finite": all(bool(metrics["finite"]) for metrics in cloud_metrics),
    }
    for key in sorted(keys - {"n_points", "n_prototypes", "assignment_temperature", "finite"}):
        values = [float(metrics[key]) for metrics in cloud_metrics]
        mean = float(np.mean(values))
        aggregate[key] = int(round(mean)) if key.startswith("n_used_") else mean
    return aggregate


def _format_metric(metrics: dict, key: str, suffix: str = "") -> str:
    value = metrics.get(key)
    return "n/a" if value is None else f"{value:.3f}{suffix}"


def _write_markdown_report(path: Path, results: list[dict], clouds: list[Path]) -> None:
    columns = (
        "Checkpoint",
        "Overall",
        "Top-1 share",
        "Assignment entropy",
        "Feature rank",
        "Locality gap",
        "Δ top-1",
        "Δ entropy",
        "Δ rank",
        "Δ locality",
    )
    lines = [
        "# Sonata checkpoint evaluation",
        "",
        f"Evaluated {len(results)} checkpoint(s) on {len(clouds)} fixed point cloud(s).",
        "Changes are relative to the previous checkpoint in sorted step order.",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    previous = None
    for result in results:
        metrics = result["metrics"]
        top1 = max(metrics["top1_share_mask"], metrics["top1_share_unmask"])
        current_values = {
            "top1": top1,
            "entropy": metrics["entropy_norm_unmask"],
            "rank": metrics.get("effective_rank"),
            "locality": metrics.get("locality_gap"),
        }

        def delta(
            name: str,
            values: dict[str, float | None] = current_values,
            prior: dict[str, float | None] | None = previous,
        ) -> str:
            current, earlier = values[name], prior[name] if prior else None
            if current is None or earlier is None:
                return "-"
            return f"{current - earlier:+.3f}"

        values = (
            result["checkpoint"],
            result["overall"],
            f"{top1:.3f}",
            f"{metrics['entropy_norm_unmask']:.3f}",
            _format_metric(metrics, "effective_rank"),
            _format_metric(metrics, "locality_gap"),
            delta("top1"),
            delta("entropy"),
            delta("rank"),
            delta("locality"),
        )
        lines.append("| " + " | ".join(str(value).replace("|", "\\|") for value in values) + " |")
        previous = current_values

    lines.extend(["", "## Evaluation inputs", ""])
    lines.extend(f"- `{cloud}`" for cloud in clouds)
    lines.extend(
        [
            "",
            "## Check details",
            "",
            (
                "The JSON companion contains all aggregate checks and per-cloud metrics. "
                "Mask/unmask view agreement is not assessed because the exported heads both "
                "run on unmasked teacher features."
            ),
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("sonata_config.yml"),
        help="Sonata experiment YAML (default: sonata_config.yml beside this script)",
    )
    parser.add_argument("--checkpoint-dir", type=Path, help="Override the YAML train.out_dir")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        action="append",
        dest="checkpoints",
        help="Evaluate this checkpoint instead of discovering step_*.pt (repeatable)",
    )
    parser.add_argument("--cloud", type=Path, action="append", help="Evaluate these clouds instead of data.data_dir")
    parser.add_argument("--output", type=Path, help="Markdown report path (default: <train.out_dir>/eval_sonata.md)")
    parser.add_argument("--device", help="Torch device (defaults to project device selection)")
    parser.add_argument("--seed", type=int, default=0, help="Seed for fixed point sampling")
    args = parser.parse_args()

    try:
        config = load_yaml(args.config, SonataExperimentConfig)
        checkpoint_dir = args.checkpoint_dir or Path(config.train.out_dir)
        checkpoints = _discover_checkpoints(checkpoint_dir, args.checkpoints)
        clouds = _discover_clouds(Path(config.data.data_dir), args.cloud)
        samples = _load_eval_clouds(clouds, config, args.seed)
        temperature = _read_teacher_temperature(args.config)
        device = torch.device(args.device) if args.device else get_device()

        results = []
        for checkpoint_path in checkpoints:
            print(f"Evaluating {checkpoint_path} on {len(samples)} cloud(s)...")
            model, _ = _load_checkpoint_model(checkpoint_path, args.config, device)
            model.eval()
            exported = SonataFullExport(model.teacher, model.cfg.up_cast_level).to(device).eval()
            per_cloud = [
                {
                    "cloud": str(sample.path),
                    "metrics": _evaluate_cloud(model, exported, sample, device, temperature),
                }
                for sample in samples
            ]
            metrics = _aggregate_metrics([item["metrics"] for item in per_cloud])
            overall, checks = build_verdict(metrics)
            results.append(
                {
                    "checkpoint": checkpoint_path.stem,
                    "path": str(checkpoint_path),
                    "overall": overall,
                    "metrics": metrics,
                    "checks": [
                        {"level": level, "check": name, "value": value, "hint": hint}
                        for level, name, value, hint in checks
                    ],
                    "per_cloud": per_cloud,
                }
            )
            print(f"  {overall} | entropy={metrics['entropy_norm_unmask']:.3f}")
            del exported, model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        output_path = args.output or checkpoint_dir / "eval_sonata.md"
        _write_markdown_report(output_path, results, clouds)
        json_path = output_path.with_suffix(".json")
        json_path.write_text(
            json.dumps(
                {
                    "config": str(args.config),
                    "device": str(device),
                    "teacher_temperature": temperature,
                    "clouds": [str(path) for path in clouds],
                    "results": results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Markdown report: {output_path}")
        print(f"Detailed metrics: {json_path}")
        return 0
    except (FileNotFoundError, ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
