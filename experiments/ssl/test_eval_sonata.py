import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
import yaml
from components.mmperc.encoder.point_transformer_v3 import PointGridSpec, PointTransformerV3Config
from experiments.ssl.eval_sonata import (
    _aggregate_metrics,
    _discover_checkpoints,
    _write_markdown_report,
    main,
)
from experiments.ssl.sonata import (
    Sonata,
    SonataConfig,
    SonataDataConfig,
    SonataExperimentConfig,
    SonataTrainConfig,
    SonataTrainer,
)


def test_checkpoint_discovery_sorts_by_numeric_step():
    with TemporaryDirectory() as temp_dir:
        directory = Path(temp_dir)
        (directory / "step_0000010.pt").touch()
        (directory / "step_0000002.pt").touch()
        (directory / "other.pt").touch()

        checkpoints = _discover_checkpoints(directory)

    assert [path.name for path in checkpoints] == ["step_0000002.pt", "step_0000010.pt"]


def test_metric_aggregation_averages_cloud_values_and_sums_points():
    metrics = _aggregate_metrics(
        [
            {
                "n_points": 10,
                "n_prototypes": 4,
                "assignment_temperature": 0.07,
                "finite": True,
                "n_used_mask": 3,
                "entropy_norm_unmask": 0.2,
            },
            {
                "n_points": 20,
                "n_prototypes": 4,
                "assignment_temperature": 0.07,
                "finite": True,
                "n_used_mask": 4,
                "entropy_norm_unmask": 0.6,
            },
        ]
    )

    assert metrics["n_points"] == 30
    assert metrics["n_used_mask"] == 4
    assert metrics["entropy_norm_unmask"] == 0.4
    assert metrics["finite"]


def test_markdown_report_includes_changes_from_previous_checkpoint():
    def result(checkpoint: str, top1: float, entropy: float) -> dict:
        return {
            "checkpoint": checkpoint,
            "overall": "PASS",
            "metrics": {
                "top1_share_mask": top1,
                "top1_share_unmask": top1,
                "entropy_norm_unmask": entropy,
                "effective_rank": 12.0,
                "locality_gap": 0.2,
            },
        }

    with TemporaryDirectory() as temp_dir:
        report = Path(temp_dir) / "evaluation.md"
        _write_markdown_report(
            report,
            [result("step_0000001", 0.4, 0.6), result("step_0000002", 0.3, 0.4)],
            [Path("sample.ply")],
        )
        contents = report.read_text(encoding="utf-8")

    assert "step_0000001" in contents
    assert "step_0000002" in contents
    assert "-0.100" in contents
    assert "sample.ply" in contents


def test_evaluator_runs_checkpoint_inference_and_writes_reports():
    backbone = PointTransformerV3Config(
        in_channels=1,
        order=("z",),
        enc_depths=(1, 1),
        enc_channels=(4, 8),
        enc_num_head=(1, 2),
        enc_patch_size=(8, 8),
        stride=(2,),
        drop_path=0.0,
        serial_depth=8,
        stem_kernel=3,
        enc_mode=True,
    )
    model_config = SonataConfig(
        backbone=backbone,
        input_grid=PointGridSpec((0, 0, 0), (4, 4, 4), (1, 1, 1)),
        up_cast_level=1,
        num_prototypes=4,
        head_hidden=8,
        head_bottleneck=4,
    )

    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        checkpoint_dir = root / "checkpoints"
        data_dir = root / "clouds"
        checkpoint_dir.mkdir()
        data_dir.mkdir()
        cloud = data_dir / "sample.ply"
        cloud.write_text(
            "ply\n"
            "format ascii 1.0\n"
            "element vertex 8\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property float intensity\n"
            "end_header\n"
            "0 0 0 0\n"
            "1 0 0 1\n"
            "0 1 0 2\n"
            "0 0 1 3\n"
            "1 1 0 4\n"
            "1 0 1 5\n"
            "0 1 1 6\n"
            "1 1 1 7\n",
            encoding="ascii",
        )
        experiment = SonataExperimentConfig(
            model=model_config,
            train=SonataTrainConfig(max_steps=1, out_dir=str(checkpoint_dir)),
            data=SonataDataConfig(
                data_dir=str(data_dir),
                points_per_cloud=8,
                coord_fields=("x", "y", "z"),
                feature_fields=("intensity",),
            ),
        )
        config_path = root / "config.yml"
        config_path.write_text(yaml.safe_dump(asdict(experiment)), encoding="utf-8")
        trainer = SonataTrainer(Sonata(model_config), [], SonataTrainConfig(max_steps=1), device="cpu")
        trainer.save(str(checkpoint_dir / "step_0000001.pt"))

        with patch(
            "sys.argv",
            [
                "eval_sonata",
                "--config",
                str(config_path),
                "--device",
                "cpu",
                "--output",
                str(root / "evaluation.md"),
            ],
        ):
            assert main() == 0

        markdown = (root / "evaluation.md").read_text(encoding="utf-8")
        report = json.loads((root / "evaluation.json").read_text(encoding="utf-8"))

    assert "step_0000001" in markdown
    assert report["results"][0]["metrics"]["n_points"] == 8
    assert report["results"][0]["per_cloud"][0]["cloud"] == str(cloud)


def test_evaluator_exposes_config_loading_error():
    with TemporaryDirectory() as temp_dir:
        missing_config = Path(temp_dir) / "missing.yml"
        with (
            patch("sys.argv", ["eval_sonata", "--config", str(missing_config)]),
            pytest.raises(FileNotFoundError),
        ):
            main()
