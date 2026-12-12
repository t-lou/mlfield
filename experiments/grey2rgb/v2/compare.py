"""Compare evaluation runs (baseline first) with paired bootstrap confidence intervals.

python -m experiments.grey2rgb.v2.compare --run v1=runs/v1/eval v2=runs/v2/eval --output comparison.md

Each ``--run`` is an ``evaluate`` output directory. Images are paired by position (same order and crops).
"""

import argparse
import json
from pathlib import Path

import numpy as np

LOWER_IS_BETTER = {"delta_e", "ab_mae", "sem_dist", "gross_error"}
HIGHER_IS_BETTER = {"ab_acc_10", "psnr", "ssim"}
DEFAULT_METRICS = ["delta_e", "gross_error", "sem_dist", "ab_acc_10", "ab_mae", "psnr", "ssim", "colorfulness"]


def paired_bootstrap(diff: np.ndarray, rounds: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval of the mean of per-image differences."""
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(rounds, len(diff)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def verdict(metric: str, low: float, high: float) -> str:
    better_when_negative = metric in LOWER_IS_BETTER
    if metric not in LOWER_IS_BETTER | HIGHER_IS_BETTER:
        return ""
    if low > 0 or high < 0:
        improved = (high < 0) if better_when_negative else (low > 0)
        return "better" if improved else "WORSE"
    return "n.s."


def append_generalization_gap(lines: list[str], runs: dict, names: list[str]) -> None:
    if "in_dist" not in runs[names[0]] or len(runs[names[0]]) <= 1:
        return
    lines += [
        "### Generalization gap (OOD mean - in_dist mean, delta_e; smaller is better)\n",
        "| run | set | gap |",
        "|---|---|---|",
    ]
    for name in names:
        ref = np.mean(runs[name]["in_dist"]["delta_e"])
        for set_name, data in runs[name].items():
            if set_name != "in_dist":
                lines.append(f"| {name} | {set_name} | {np.mean(data['delta_e']) - ref:+.3f} |")
    lines.append("")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs="+", required=True, metavar="NAME=EVAL_DIR")
    parser.add_argument("--metrics", nargs="*", default=DEFAULT_METRICS)
    parser.add_argument("--output", default="comparison.md")
    args = parser.parse_args()

    runs = {}
    for item in args.run:
        name, path = item.split("=", 1)
        runs[name] = json.loads((Path(path) / "per_image.json").read_text())
    names = list(runs)
    base = names[0]

    lines = [
        f"Baseline: `{base}`. Delta = run - baseline, with paired bootstrap 95% CI (n.s. = interval contains 0).\n"
    ]
    for set_name in runs[base]:
        lines += [f"### {set_name} ({len(next(iter(runs[base][set_name].values())))} images)\n"]
        lines += ["| run | metric | mean | delta | 95% CI | verdict |", "|---|---|---|---|---|---|"]
        for name in names:
            for metric in args.metrics:
                if metric not in runs[name].get(set_name, {}) or metric not in runs[base][set_name]:
                    continue
                values, ref = np.array(runs[name][set_name][metric]), np.array(runs[base][set_name][metric])
                if name == base:
                    lines.append(f"| {name} | {metric} | {values.mean():.4f} | | | |")
                    continue
                low, high = paired_bootstrap(values - ref)
                lines.append(
                    f"| {name} | {metric} | {values.mean():.4f} | {values.mean() - ref.mean():+.4f} "
                    f"| [{low:+.4f}, {high:+.4f}] | {verdict(metric, low, high)} |"
                )
        lines.append("")

    # Success criterion of the v2 brief: better on out-of-distribution sets, and a smaller in->OOD gap.
    append_generalization_gap(lines, runs, names)

    Path(args.output).write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
