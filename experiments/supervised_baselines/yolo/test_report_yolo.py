import json

from experiments.supervised_baselines.yolo.report_yolo import (
    Experiment,
    _write_plot,
    collect_experiment,
    generate_report,
)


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
                "metadata": {
                    "teacher_name": "none",
                    "batch_size": 4,
                    "learning_rate": 0.001,
                    "training_dataset_samples": 20,
                    "validation_dataset_samples": 5,
                    "samples_per_epoch": 8,
                    "total_samples_processed": 8,
                },
                "epochs": [
                    {
                        "epoch": 1,
                        "samples": 8,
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
    assert "## Data volume" in report
    assert "| baseline | 20 | 5 | 8 | 8 | 1 |" in report
    assert "![Training and evaluation loss](comparison_report_loss.png)" in report
    assert "![Validation mAP](comparison_report_map.png)" in report
    assert "![Validation AP50](comparison_report_ap50.png)" in report
    assert (tmp_path / "comparison_report_loss.png").is_file()
    assert (tmp_path / "comparison_report_map.png").is_file()
    assert (tmp_path / "comparison_report_ap50.png").is_file()


def test_report_handles_missing_metadata(tmp_path):
    experiment_dir = tmp_path / "older_run"
    experiment_dir.mkdir()
    (experiment_dir / "training_report.json").write_text(
        json.dumps(
            {
                "epochs": [
                    {
                        "epoch": 1,
                        "samples": 7,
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
    report = report_path.read_text(encoding="utf-8")
    assert "| older_run | none |" in report
    assert "| older_run | — | — | — | 7 | 1 |" in report


def test_loss_plot_keeps_experiment_colors_and_distinguishes_train_eval(tmp_path, monkeypatch):
    import experiments.supervised_baselines.yolo.report_yolo as report_yolo

    experiments = [
        Experiment("first", tmp_path, {}, {1: {"train_loss": 1.0, "val_loss": 0.8}}),
        Experiment("second", tmp_path, {}, {1: {"train_loss": 2.0, "val_loss": 1.8}}),
    ]
    figures = []
    monkeypatch.setattr(report_yolo.plt, "close", figures.append)

    _write_plot(
        experiments,
        tmp_path / "loss.png",
        (("train_loss", "train"), ("val_loss", "eval")),
        "Loss",
        "Loss",
    )

    lines = figures[0].axes[0].lines
    assert lines[0].get_color() == lines[1].get_color()
    assert lines[2].get_color() == lines[3].get_color()
    assert lines[0].get_color() != lines[2].get_color()
    assert [line.get_marker() for line in lines] == ["o", "x", "+", "o"]
    assert lines[0].get_linestyle() == "-"
    assert all(line.get_linestyle() == "-" for line in lines)


def test_report_splits_large_experiment_sets_into_distinguishable_color_groups(tmp_path):
    for index in range(9):
        experiment_dir = tmp_path / f"run_{index:02d}"
        experiment_dir.mkdir()
        (experiment_dir / "training_report.json").write_text(
            json.dumps(
                {
                    "metadata": {},
                    "epochs": [
                        {
                            "epoch": 1,
                            "train": {"loss": 1.0},
                            "validation": {"loss": 0.9, "ap50": 0.4, "map": 0.2},
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    report_path = generate_report(tmp_path)
    report = report_path.read_text(encoding="utf-8")

    assert "Experiments 1–8:" in report
    assert "Experiments 9–9:" in report
    for metric in ("loss", "map", "ap50"):
        assert (tmp_path / f"comparison_report_{metric}_part_01-08.png").is_file()
        assert (tmp_path / f"comparison_report_{metric}_part_09-09.png").is_file()


def test_yaml_groups_generate_separate_metric_comparisons_and_warn_for_ungrouped(tmp_path):
    for name in ("exp1", "exp2", "exp3"):
        experiment_dir = tmp_path / name
        experiment_dir.mkdir()
        (experiment_dir / "training_report.json").write_text(
            json.dumps(
                {
                    "metadata": {},
                    "epochs": [
                        {
                            "epoch": 1,
                            "train": {"loss": 1.0},
                            "validation": {"loss": 0.9, "ap50": 0.4, "map": 0.2},
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
    groups_path = tmp_path / "groups.yaml"
    groups_path.write_text(
        "- name: group1\n  experiments:\n    - exp1\n    - exp2\n",
        encoding="utf-8",
    )

    import pytest

    with pytest.warns(UserWarning, match="exp3"):
        report_path = generate_report(tmp_path, groups_path=groups_path)

    report = report_path.read_text(encoding="utf-8")
    assert "### group1" in report
    assert "![group1: Training and evaluation loss](comparison_report_group1_1_loss.png)" in report
    assert "![group1: Validation mAP](comparison_report_group1_1_map.png)" in report
    assert "![group1: Validation AP50](comparison_report_group1_1_ap50.png)" in report
    assert (tmp_path / "comparison_report_group1_1_loss.png").is_file()
    assert not (tmp_path / "comparison_report_loss.png").exists()
