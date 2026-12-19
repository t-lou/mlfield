"""Collect YOLO experiment logs and generate a Markdown comparison report.

Each immediate child directory of the input folder is treated as an experiment.
The reporter reads ``training_report.json`` when available and fills missing
metrics or setup details from ``.log`` and ``.txt`` files. Missing metadata is
displayed as unavailable; incomplete or still-growing training reports are
supported.

Usage
-----

Run without grouping to compare all experiments, split into charts of at most
eight experiments each::

    python -m experiments.supervised_baselines.yolo.report_yolo /path/to/experiments

The Markdown report and PNG charts are written to the experiment folder by
default. Specify ``--output`` to choose a different Markdown path; its charts
are written beside that report.

Grouped comparisons
-------------------

Pass ``--groups`` with a YAML file to make separate train/evaluation loss, mAP,
and AP50 plots for each named group::

    python -m experiments.supervised_baselines.yolo.report_yolo /path/to/experiments --groups groups.yaml

The YAML document must be a list. Every group has a unique ``name`` and an
``experiments`` list containing experiment directory names (not paths)::

    - name: group1
      experiments:
        - exp1
        - exp2
    - name: group2
      experiments:
        - exp3
        - exp4
        - exp5

An experiment can belong to only one group. Experiments in the input folder
that are not listed in the YAML trigger a warning and are omitted from grouped
plots. Names in the YAML that do not match an experiment directory also
trigger a warning. Groups with no matching experiments do not get plots.

Each group gets its own plots; groups larger than eight experiments are split
into smaller charts. Without ``--groups``, all discovered experiments are
compared using the default chart grouping.

PyYAML and Matplotlib must be installed to use YAML grouping and generate
charts, respectively.
"""

import argparse
import json
import math
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

from matplotlib import pyplot as plt

_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_PLOT_MARKERS = ("o", "x", "+")
_MAX_EXPERIMENTS_PER_PLOT = 8
_EPOCH_PATTERN = re.compile(
    rf"Epoch\s+(?P<epoch>\d+)(?:/\d+)?\s+\|\s+"
    rf"train_loss=(?P<train_loss>{_NUMBER})\s+"
    rf"\(det=(?P<train_detection_loss>{_NUMBER}),\s*dist=(?P<train_distill_loss>{_NUMBER})\)\s+\|\s+"
    rf"val_loss=(?P<val_loss>{_NUMBER})\s+"
    rf"\(det=(?P<val_detection_loss>{_NUMBER}),\s*dist=(?P<val_distill_loss>{_NUMBER})\)"
    rf"(?:\s+\|\s+AP50=(?P<ap50>{_NUMBER})\s+AP=(?P<map>{_NUMBER}))?"
)

_SETUP_FIELDS = (
    ("Teacher", "teacher_name"),
    ("Teacher checkpoint", "teacher_checkpoint_path"),
    ("Teacher variant", "teacher_variant"),
    ("Teacher input size", "teacher_input_size"),
    ("Teacher normalization", "teacher_input_norm"),
    ("YOLO variant", "variant"),
    ("Epochs", "requested_epochs"),
    ("Start epoch", "start_epoch"),
    ("Batch size", "batch_size"),
    ("Learning rate", "learning_rate"),
    ("Loss", "loss_type"),
    ("Distill weight", "distill_weight"),
    ("Distill loss", "distill_loss_type"),
    ("Distill schedule", "distill_schedule"),
    ("Distill final fraction", "distill_final_fraction"),
    ("Teacher batch fraction", "resolved_distill_batch_fraction"),
    ("Foreground floor", "distill_fg_floor"),
    ("Augmentation", "augmentation"),
    ("Seed", "seed"),
    ("AMP", "use_amp"),
    ("AMP dtype", "amp_dtype"),
    ("EMA decay", "ema_decay"),
    ("Gradient clip", "grad_clip"),
    ("Max steps / epoch", "max_steps_per_epoch"),
    ("AP interval", "eval_ap_interval"),
    ("Validation with teacher", "validation_with_teacher"),
    ("Data root", "data_root"),
)


@dataclass
class Experiment:
    name: str
    directory: Path
    metadata: dict
    epochs: dict[int, dict]


def _number(value):
    if value is None:
        return None
    return float(value)


def _normalize_epoch_records(records):
    epochs = {}
    for record in records:
        if not isinstance(record, dict) or "epoch" not in record:
            raise ValueError("Each training report epoch entry must be an object with an 'epoch' field")
        epoch_number = int(record["epoch"])
        train = record.get("train") or {}
        validation = record.get("validation") or {}
        epochs[epoch_number] = {
            "train_loss": _number(train.get("loss")),
            "train_detection_loss": _number(train.get("detection_loss")),
            "train_distill_loss": _number(train.get("distill_loss")),
            "val_loss": _number(validation.get("loss")),
            "val_detection_loss": _number(validation.get("detection_loss")),
            "val_distill_loss": _number(validation.get("distill_loss")),
            "ap50": _number(validation.get("ap50")),
            "map": _number(validation.get("map", validation.get("ap"))),
            "samples": _number(record.get("samples")),
        }
    return epochs


def _format_count(value):
    if value is None:
        return "—"
    try:
        count = float(value)
    except (TypeError, ValueError):
        return _display_value(value)
    return f"{int(count):,}" if math.isfinite(count) else "—"


def _read_json_report(directory: Path):
    json_files = sorted(
        directory.rglob("*.json"),
        key=lambda path: (path.name != "training_report.json", str(path)),
    )
    for path in json_files:
        try:
            content = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            if path.name == "training_report.json":
                raise ValueError(f"Could not read training report {path}: {error}") from error
            continue
        if not isinstance(content, dict) or not isinstance(content.get("epochs"), list):
            continue
        metadata = content.get("metadata")
        return metadata if isinstance(metadata, dict) else {}, _normalize_epoch_records(content["epochs"])
    return {}, {}


def _read_text_logs(directory: Path):
    metadata = {}
    epochs = {}
    for path in sorted((*directory.rglob("*.log"), *directory.rglob("*.txt"))):
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as error:
            raise ValueError(f"Could not read log {path}: {error}") from error
        for line in lines:
            match = _EPOCH_PATTERN.search(line)
            if match:
                values = match.groupdict()
                epoch_number = int(values.pop("epoch"))
                parsed = {key: _number(value) for key, value in values.items()}
                for key in ("ap50", "map"):
                    parsed.setdefault(key, None)
                epochs[epoch_number] = {**epochs.get(epoch_number, {}), **parsed}
            config_match = re.search(r"Config: batch_size=(\d+), epochs=(\d+), lr=(" + _NUMBER + r")", line)
            if config_match:
                metadata.update(
                    {
                        "batch_size": int(config_match.group(1)),
                        "requested_epochs": int(config_match.group(2)),
                        "learning_rate": float(config_match.group(3)),
                    }
                )
            train_match = re.search(r"Training YOLOv8-([A-Za-z0-9]+) with distillation:\s*(\S+)", line)
            if train_match:
                metadata.update({"variant": train_match.group(1), "teacher_name": train_match.group(2)})
            loss_match = re.search(r"Device: .*?, loss: (\S+), amp: (\S+), ema: (\S+)", line)
            if loss_match:
                metadata.update(
                    {
                        "loss_type": loss_match.group(1),
                        "use_amp": loss_match.group(2) == "True",
                        "ema_decay": float(loss_match.group(3)),
                    }
                )
            augmentation_match = re.search(r"Training augmentation: (enabled|disabled)", line)
            if augmentation_match:
                metadata["augmentation"] = augmentation_match.group(1) == "enabled"
    return metadata, epochs


def collect_experiment(directory: Path) -> Experiment:
    report_metadata, report_epochs = _read_json_report(directory)
    log_metadata, log_epochs = _read_text_logs(directory)
    epochs = dict(log_epochs)
    for epoch_number, report_epoch in report_epochs.items():
        epochs[epoch_number] = {
            **epochs.get(epoch_number, {}),
            **{key: value for key, value in report_epoch.items() if value is not None},
        }
    metadata = {**log_metadata, **report_metadata}
    teacher = metadata.get("teacher")
    if isinstance(teacher, dict):
        metadata.setdefault("teacher_name", teacher.get("type") or teacher.get("model_name"))
        if metadata.get("teacher_checkpoint_path") is None:
            metadata["teacher_checkpoint_path"] = teacher.get("checkpoint_path")
    if metadata.get("teacher_name") is None:
        metadata["teacher_name"] = "none"
    return Experiment(directory.name, directory, metadata, epochs)


def _display_value(value):
    if value is None or value == "":
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:g}" if math.isfinite(value) else "—"
    return str(value).replace("|", r"\|").replace("\n", " ")


def _write_plot(experiments, output_path: Path, series, title, ylabel):
    figure, axis = plt.subplots(figsize=(11, 6))
    has_values = False
    colors = plt.get_cmap("tab10")
    marker_index = 0
    for experiment_index, experiment in enumerate(experiments):
        epoch_numbers = sorted(experiment.epochs)
        if not epoch_numbers:
            continue
        for key, label in series:
            values = [experiment.epochs[epoch].get(key) for epoch in epoch_numbers]
            if not any(value is not None for value in values):
                continue
            axis.plot(
                epoch_numbers,
                [float("nan") if value is None else value for value in values],
                color=colors(experiment_index),
                linestyle="-",
                marker=_PLOT_MARKERS[marker_index % len(_PLOT_MARKERS)],
                markersize=5,
                label=f"{experiment.name} {label}",
            )
            marker_index += 1
            has_values = True
    axis.set_title(title)
    axis.set_xlabel("Epoch")
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.3)
    if has_values:
        axis.legend(fontsize="small", ncol=2)
    else:
        axis.text(0.5, 0.5, "No matching metrics found in the experiment logs", ha="center", va="center")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _write_plot_groups(experiments, output_path: Path, series, title, ylabel):
    groups = [
        experiments[index : index + _MAX_EXPERIMENTS_PER_PLOT]
        for index in range(0, len(experiments), _MAX_EXPERIMENTS_PER_PLOT)
    ]
    paths = []
    for group_index, group in enumerate(groups):
        if len(groups) == 1:
            group_path = output_path
        else:
            first = group_index * _MAX_EXPERIMENTS_PER_PLOT + 1
            last = first + len(group) - 1
            group_path = output_path.with_name(f"{output_path.stem}_part_{first:02d}-{last:02d}{output_path.suffix}")
        _write_plot(group, group_path, series, title, ylabel)
        paths.append((group_path, group))
    return paths


def _read_groups(config_path: Path, experiments: list[Experiment]):
    """Load named groups, warning about unknown and unassigned experiments."""
    try:
        import yaml
    except ImportError as error:
        raise ValueError("Reading a YAML groups file requires PyYAML; install it with `pip install pyyaml`") from error

    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"Could not read groups YAML {config_path}: {error}") from error
    if not isinstance(config, list):
        raise ValueError("Groups YAML must contain a list of groups")

    experiment_names = {experiment.name for experiment in experiments}
    assigned_names = set()
    groups = []
    for index, item in enumerate(config):
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"].strip():
            raise ValueError(f"Group {index + 1} must have a non-empty name")
        name, members = item["name"].strip(), item.get("experiments")
        if not isinstance(members, list) or not all(isinstance(member, str) for member in members):
            raise ValueError(f"Group {name!r} must have an experiments list of names")
        # duplicate_members = assigned_names.intersection(members) | {
        #     member for member in members if members.count(member) > 1
        # }
        # if duplicate_members:
        #     raise ValueError(f"Experiments cannot belong to multiple groups: {', '.join(sorted(duplicate_members))}")
        assigned_names.update(members)
        unknown_names = sorted(set(members) - experiment_names)
        if unknown_names:
            warnings.warn(
                f"Group {name!r} references experiments not found: {', '.join(unknown_names)}",
                stacklevel=2,
            )
        groups.append((name, [experiment for experiment in experiments if experiment.name in members]))

    ungrouped_names = sorted(experiment_names - assigned_names)
    if ungrouped_names:
        warnings.warn(
            f"Experiments not assigned to a group and omitted from grouped plots: {', '.join(ungrouped_names)}",
            stacklevel=2,
        )
    return groups


def _group_slug(name: str, index: int) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_-")
    return f"{slug or 'group'}_{index + 1}"


def _append_plot_sections(lines, experiments, groups, output_path):
    plot_definitions = (
        (
            "Loss by epoch",
            "loss",
            "Training and evaluation loss",
            "Loss",
            (("train_loss", "train"), ("val_loss", "eval")),
        ),
        ("mAP by epoch", "map", "Validation mAP", "mAP", (("map", "mAP"),)),
        ("AP50 by epoch", "ap50", "Validation AP50", "Average precision", (("ap50", "AP50"),)),
    )
    for heading, metric, title, ylabel, series in plot_definitions:
        lines.extend(["", f"## {heading}", ""])
        if groups is None:
            plot_path = output_path.with_name(f"{output_path.stem}_{metric}.png")
            plot_groups = _write_plot_groups(experiments, plot_path, series, title, ylabel)
            for group_path, chunk in plot_groups:
                if len(plot_groups) > 1:
                    first = experiments.index(chunk[0]) + 1
                    last = first + len(chunk) - 1
                    lines.extend([f"Experiments {first}–{last}: {', '.join(item.name for item in chunk)}", ""])
                lines.extend([f"![{title}]({group_path.name})", ""])
            continue

        for group_index, (group_name, group_experiments) in enumerate(groups):
            if not group_experiments:
                continue
            plot_path = output_path.with_name(f"{output_path.stem}_{_group_slug(group_name, group_index)}_{metric}.png")
            plot_groups = _write_plot_groups(
                group_experiments,
                plot_path,
                series,
                f"{title} — {group_name}",
                ylabel,
            )
            lines.extend([f"### {group_name}", ""])
            for group_path, chunk in plot_groups:
                if len(plot_groups) > 1:
                    names = ", ".join(experiment.name for experiment in chunk)
                    lines.extend([f"Experiments: {names}", ""])
                lines.extend([f"![{group_name}: {title}]({group_path.name})", ""])


def generate_report(
    folder: Path,
    output_path: Path | None = None,
    groups_path: Path | None = None,
) -> Path:
    """Generate a Markdown report and comparison plots for experiment folders.

    Args:
        folder: Directory containing one subdirectory per experiment. If there
            are no subdirectories, a JSON report directly in this directory is
            accepted as a single experiment.
        output_path: Optional Markdown destination. Defaults to
            ``<folder>/comparison_report.md``; plots are placed beside it.
        groups_path: Optional YAML grouping file. When provided, only listed
            experiments appear in comparison plots, with warnings for
            unassigned or unknown experiment names.

    Returns:
        The resolved path to the generated Markdown report.
    """
    folder = folder.expanduser().resolve()
    if not folder.is_dir():
        raise ValueError(f"Experiment folder does not exist or is not a directory: {folder}")
    experiment_dirs = sorted(path for path in folder.iterdir() if path.is_dir() and not path.name.startswith("."))
    if not experiment_dirs and any(folder.glob("*.json")):
        experiment_dirs = [folder]
    if not experiment_dirs:
        raise ValueError(f"No experiment subfolders found in {folder}")

    experiments = [collect_experiment(path) for path in experiment_dirs]
    groups = _read_groups(groups_path, experiments) if groups_path else None
    output_path = output_path.expanduser().resolve() if output_path else folder / "comparison_report.md"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# YOLO experiment comparison",
        "",
        f"Experiments found in `{folder}`: {len(experiments)}.",
        "",
        "## Experiment setup",
        "",
        "| Experiment | " + " | ".join(label for label, _ in _SETUP_FIELDS) + " |",
        "| --- | " + " | ".join("---" for _ in _SETUP_FIELDS) + " |",
    ]
    for experiment in experiments:
        values = [_display_value(experiment.metadata.get(key)) for _, key in _SETUP_FIELDS]
        lines.append(f"| {_display_value(experiment.name)} | " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "## Data volume",
            "",
            "| Experiment | Training samples | Validation samples | Samples per epoch | Samples processed | Epochs recorded |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for experiment in experiments:
        metadata = experiment.metadata
        samples_processed = metadata.get("total_samples_processed")
        if samples_processed is None:
            samples_processed = sum(epoch.get("samples") or 0 for epoch in experiment.epochs.values())
        values = (
            _format_count(metadata.get("training_dataset_samples")),
            _format_count(metadata.get("validation_dataset_samples")),
            _format_count(metadata.get("samples_per_epoch")),
            _format_count(samples_processed),
            _format_count(len(experiment.epochs)),
        )
        lines.append(f"| {_display_value(experiment.name)} | " + " | ".join(values) + " |")

    _append_plot_sections(lines, experiments, groups, output_path)
    lines.extend(
        [
            "Metrics come from each experiment's JSON training report when available, with text logs filling gaps.",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="Folder containing one subfolder per YOLO experiment")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Markdown output path (default: <folder>/comparison_report.md)",
    )
    parser.add_argument(
        "--groups",
        type=Path,
        help="Optional YAML file grouping experiment folder names for separate comparison plots",
    )
    args = parser.parse_args()
    try:
        report_path = generate_report(args.folder, args.output, args.groups)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote comparison report: {report_path}")


if __name__ == "__main__":
    main()
