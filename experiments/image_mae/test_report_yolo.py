import json

from experiments.image_mae.report_yolo import collect_experiment, generate_report


def test_json_metrics_take_precedence_and_text_logs_fill_missing_epochs(tmp_path):
    experiment_dir = tmp_path / "teacher_a"
    experiment_dir.mkdir()
    (experiment_dir / "training_report.json").write_text(
        json.dumps(
            {
                "metadata": {"teacher_name": "mae", "batch_size": 8},
                "epochs": [
                    {
                        "epoch": 1,
                        "train": {"loss": 1.0},
                        "validation": {"loss": 1.2, "ap50": 0.4, "map": 0.2},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (experiment_dir / "yolo.log").write_text(
        "Epoch 1/2 | train_loss=9.0000 (det=8.0000, dist=1.0000) | "
        "val_loss=9.5000 (det=9.0000, dist=0.5000) | AP50=0.1000 AP=0.0500\n"
        "Epoch 2/2 | train_loss=0.8000 (det=0.7000, dist=0.1000) | "
        "val_loss=0.9000 (det=0.8500, dist=0.0500) | AP50=0.5000 AP=0.3000\n",
        encoding="utf-8",
    )

    experiment = collect_experiment(experiment_dir)

    assert experiment.metadata["teacher_name"] == "mae"
    assert experiment.epochs[1]["train_loss"] == 1.0
    assert experiment.epochs[2]["train_loss"] == 0.8
    assert experiment.epochs[2]["map"] == 0.3


def test_report_writes_setup_table_and_comparison_plots(tmp_path):
    experiment_dir = tmp_path / "baseline"
    experiment_dir.mkdir()
    (experiment_dir / "training_report.json").write_text(
        json.dumps(
            {
                "metadata": {"teacher_name": "none", "batch_size": 4, "learning_rate": 0.001},
                "epochs": [
                    {
                        "epoch": 1,
                        "train": {"loss": 1.0},
                        "validation": {"loss": 1.1, "ap50": 0.3, "map": 0.15},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    report_path = generate_report(tmp_path)

    assert report_path.is_file()
    report = report_path.read_text(encoding="utf-8")
    assert "| baseline | none |" in report
    assert "![Training and validation loss](comparison_report_loss.png)" in report
    assert "![Validation AP50 and mAP](comparison_report_precision.png)" in report
    assert (tmp_path / "comparison_report_loss.png").is_file()
    assert (tmp_path / "comparison_report_precision.png").is_file()


def test_report_handles_missing_metadata(tmp_path):
    experiment_dir = tmp_path / "older_run"
    experiment_dir.mkdir()
    (experiment_dir / "training_report.json").write_text(
        json.dumps(
            {
                "epochs": [
                    {
                        "epoch": 1,
                        "train": {"loss": 1.0},
                        "validation": {"loss": 1.1},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    experiment = collect_experiment(experiment_dir)
    report_path = generate_report(tmp_path)

    assert experiment.metadata == {"teacher_name": "none"}
    assert experiment.epochs[1]["train_loss"] == 1.0
    assert report_path.is_file()
    assert "| older_run | none |" in report_path.read_text(encoding="utf-8")
