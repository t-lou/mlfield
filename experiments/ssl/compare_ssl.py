"""Compare frozen Sonata and Point-JEPA representations using the same LiDAR clouds.

Point-JEPA patch features are mapped to the nearest input point's patch center. Sonata
features are upcast to the input voxels. Geometry probes split by cloud, not by point.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from components.utils.config import load_yaml
from components.utils.device import get_device
from experiments.ssl.export_sonata import _load_checkpoint_model
from experiments.ssl.point_jepa import load_checkpoint
from experiments.ssl.sonata import SonataExperimentConfig, SonataPCDDataset, to_device
from experiments.ssl.sonata_metrics import geometry_targets, ridge_probe_r2


@torch.no_grad()
def point_features(model, xyz: torch.Tensor, encoder: str = "context") -> torch.Tensor:
    centers, features = model.extract_features(xyz, encoder)
    nearest = torch.cdist(xyz.float(), centers.float()).argmin(dim=1)
    return features[nearest]


def evaluate(sonata, jepa, samples: list[tuple[str, dict]], device: torch.device, encoder: str = "context") -> dict:
    if len(samples) < 2:
        raise ValueError("comparison requires at least two clouds for held-out-by-cloud probes")
    feature_sets: dict[str, list[np.ndarray]] = {"sonata": [], "point_jepa": []}
    targets = []
    clouds = []
    for path, sample in samples:
        view = to_device(sample["global_views"][0], device)
        xyz = view["origin_coord"].float()
        target = geometry_targets(xyz.cpu().numpy())
        if target is None:
            raise RuntimeError("geometry targets require scipy and at least four points per cloud")
        sonata_features = sonata.extract_features(view).feat
        jepa_features = point_features(jepa, xyz, encoder)
        if len(sonata_features) != len(xyz) or len(jepa_features) != len(xyz):
            raise RuntimeError(f"feature rows do not align with points for {path}")
        for name, features in (("sonata", sonata_features), ("point_jepa", jepa_features)):
            array = features.detach().float().cpu().numpy()
            if not np.isfinite(array).all():
                raise ValueError(f"{name} produced non-finite features for {path}")
            feature_sets[name].append(array)
        targets.append(target)
        clouds.append({"path": path, "points": len(xyz)})
    metrics = {name: ridge_probe_r2(features, targets) for name, features in feature_sets.items()}
    return {"clouds": clouds, "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sonata-checkpoint", type=Path, required=True)
    parser.add_argument("--point-jepa-checkpoint", type=Path, required=True)
    parser.add_argument("--sonata-config", type=Path, default=Path(__file__).with_name("sonata_config.yml"))
    parser.add_argument("--data-dir", type=Path, required=True, help="Held-out PCD/PLY directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--points-per-cloud", type=int, default=1024)
    parser.add_argument("--max-clouds", type=int, default=8)
    parser.add_argument("--point-jepa-encoder", choices=("context", "target"), default="context")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device")
    args = parser.parse_args()
    if args.points_per_cloud < 4 or args.max_clouds < 2:
        parser.error("--points-per-cloud must be >= 4 and --max-clouds must be >= 2")
    if not args.sonata_config.is_file():
        raise FileNotFoundError(f"Sonata data configuration not found: {args.sonata_config}")
    device = torch.device(args.device) if args.device else get_device()
    experiment = load_yaml(args.sonata_config, SonataExperimentConfig)
    sonata, _ = _load_checkpoint_model(args.sonata_checkpoint, args.sonata_config, device)
    if sonata.cfg.input_grid != experiment.model.input_grid:
        raise ValueError("Sonata checkpoint input grid differs from --sonata-config")
    jepa, _ = load_checkpoint(args.point_jepa_checkpoint, device)
    jepa.eval()
    dataset = SonataPCDDataset(
        str(args.data_dir),
        points_per_cloud=args.points_per_cloud,
        coord_fields=experiment.data.coord_fields,
        feature_fields=experiment.data.feature_fields,
        input_grid=experiment.model.input_grid,
    )
    indices = np.linspace(0, len(dataset) - 1, min(args.max_clouds, len(dataset))).round().astype(int)
    samples = []
    for index in indices:
        torch.manual_seed(args.seed + int(index))
        samples.append((str(dataset.paths[index]), dataset._load_sample(int(index))))
    report = evaluate(sonata, jepa, samples, device, args.point_jepa_encoder)
    report["settings"] = {
        "sonata_checkpoint": str(args.sonata_checkpoint),
        "point_jepa_checkpoint": str(args.point_jepa_checkpoint),
        "sonata_config": str(args.sonata_config),
        "points_per_cloud": args.points_per_cloud,
        "seed": args.seed,
        "sonata_representation": "teacher, upcast to input voxels",
        "point_jepa_representation": f"{args.point_jepa_encoder} encoder, nearest patch center",
        "probe": "ridge regression, held out by cloud",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
