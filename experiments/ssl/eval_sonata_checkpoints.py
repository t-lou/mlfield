"""Track Sonata SSL health over training: evaluate every checkpoint in a folder on a fixed set of
point clouds and write one JSON/YAML report with per-checkpoint metrics and per-metric trends.

Unlike ``vis_sonata.py`` (one exported ONNX model, synthetic export lattice), this runs the PyTorch
checkpoints directly with the *training* preprocessing (``SonataPCDDataset``: ROI filter,
voxelization, per-cloud feature normalisation, real ``grid_coord``), so the numbers are
comparable with what the model saw during training.

Which metrics are meaningful (and which are not)
  A random-init PTv3 already gives smooth, local, high-rank features (sparse convs + pooling), so locality,
  coherence and effective rank only detect *failure*. A random-init reference model is therefore evaluated with
  the same code (report key ``baseline``) and evidence of *learning* comes from signals it cannot fake:
  * student/teacher information gain on masked regions: KL(teacher || context-free prior) - KL(teacher || student),
    in nats; ~0 for random init and for a collapsed teacher (unlike top-k agreement or "explained KL" against a
    uniform prior, which a collapsed teacher inflates), plus argmax agreement lift over chance
  * prototype usage *pooled over all clouds* (collapse is a data-set property; per-cloud usage with thousands of
    prototypes and a few thousand points is strongly biased)
  * label-free geometry probe: ridge regression of frozen features onto height, |normal_z|, planarity,
    linearity and surface variation, R^2 held out by cloud (should not fall below random init)
  * correspondence retrieval under augmentation (nearest neighbour in centred-cosine feature space between a view
    and a sub-sampled "light" / rotated+scaled "full" view of the same scene, vs. chance)
  * centred cosine locality (random pairs ~0; raw cosines of post-activation features share a large mean
    direction) as AUC P(neighbour pair > random pair)
Also: eval losses (``Sonata.forward`` in eval mode; the teacher targets move, so only roughly comparable across
steps), Sinkhorn target entropy, EMA gap ||teacher - student|| / ||teacher||, local -> global agreement.

Views and masks are generated with fixed seeds per cloud, so every checkpoint sees identical inputs
and repeated runs give identical numbers.

Report layout (JSON, or YAML when --output ends in .yml/.yaml):
  meta         settings, clouds, assignment temperature
  summary      verdict per step, failed checkpoints, number of alerts
  alerts       regressions between consecutive checkpoints (collapse onset, verdict got worse, ...)
  checkpoints  per step: verdict + checks, mean/std over clouds, ema_gap, optional per-cloud details
  trends       per metric: series over steps, first/last/delta, min/max, improved / best_step
  ranking      composite learning score per checkpoint and the recommended checkpoint (sonata_report.py)
  convergence  per metric: still improving / plateau / degrading over the last checkpoints
  --html / --csv  standalone HTML page with trend charts, CSV with one row per checkpoint

If the two global views feed identical grid_coord/feat to the model (the current SonataPCDDataset only
jitters ``coord``), the cross-view check is reported as INFO "trivial" instead of PASS.

Examples:
    python -m experiments.ssl.eval_sonata_checkpoints checkpoints/sonata data/val_pcds \\
        --max-clouds 8 --output checkpoints/sonata/ssl_report.yaml
    # while training runs: only evaluate checkpoints that are new since the last report
    python -m experiments.ssl.eval_sonata_checkpoints checkpoints/sonata data/val_pcds \\
        --output checkpoints/sonata/ssl_report.yaml --incremental
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from components.utils.config import load_yaml
from components.utils.device import get_device
from experiments.ssl.export_sonata import _load_checkpoint_model
from experiments.ssl.sonata import (
    Sonata,
    SonataExperimentConfig,
    SonataPCDDataset,
    match_points,
    to_device,
)
from experiments.ssl.sonata_metrics import (
    FAIL,
    WARN,
    agreement_chance,
    build_verdict,
    compute_metrics,
    correspondence_retrieval,
    geometry_targets,
    ridge_probe_r2,
    usage_stats,
)
from experiments.ssl.sonata_report import enrich, write_csv, write_html

CHECKPOINT_SUFFIXES = (".pt", ".pth")
METRICS_VERSION = 3  # bump when metric definitions change; invalidates --incremental reuse
_NUMBER = re.compile(r"(\d+)")

# Which direction counts as "better" in the trend summary (metrics not listed are reported neutrally).
HIGHER_IS_BETTER = {
    "perplexity_mask",
    "perplexity_unmask",
    "n_used_mask",
    "n_used_unmask",
    "pooled_perplexity_mask",
    "pooled_perplexity_unmask",
    "pooled_n_used_mask",
    "pooled_n_used_unmask",
    "proto_coherence_lift",
    "locality_gap",
    "locality_auc",
    "effective_rank",
    "feature_spread",
    "st_agree_masked_lift",
    "st_kl_explained_masked",
    "st_info_gain_masked",
    "st_top5_masked",
    "local_global_lift",
    "corr_recall",
    "corr_recall_lift",
    "corr_light_recall",
    "corr_light_recall_lift",
    "corr_pair_cos",
    "probe_r2_mean",
    "probe_r2_height",
    "probe_r2_normal_z",
    "probe_r2_planarity",
    "probe_r2_linearity",
    "probe_r2_surface_variation",
    "sinkhorn_proto_usage",
}
LOWER_IS_BETTER = {
    "eval_loss_total",
    "eval_loss_mask",
    "eval_loss_roll_mask",
    "eval_loss_unmask",
    "st_kl_masked",
    "corr_median_rank_pct",
    "top1_share_mask",
    "top1_share_unmask",
    "pooled_top1_share_mask",
    "pooled_top1_share_unmask",
    "entropy_norm_unmask",
}


# --------------------------------------------------------------------------- #
# Discovery / data
# --------------------------------------------------------------------------- #
def find_checkpoints(folder: Path) -> list[tuple[int, Path]]:
    """``(step, path)`` sorted by step; the step is the last number in the file name."""
    found = []
    for path in folder.iterdir():
        if not path.is_file() or path.suffix.lower() not in CHECKPOINT_SUFFIXES:
            continue
        numbers = _NUMBER.findall(path.stem)
        if not numbers:
            print(f"skipping {path.name}: no step number in the file name", file=sys.stderr)
            continue
        found.append((int(numbers[-1]), path))
    return sorted(found, key=lambda item: item[0])


def build_eval_samples(
    pcd_dir: Path,
    experiment: SonataExperimentConfig,
    points_per_cloud: int,
    max_clouds: int | None,
    seed: int,
) -> tuple[int, list[tuple[str, dict]]]:
    """Fixed evaluation views (CPU), generated once with a per-cloud seed and reused for every checkpoint."""
    dataset = SonataPCDDataset(
        str(pcd_dir),
        points_per_cloud=points_per_cloud,
        coord_fields=experiment.data.coord_fields,
        feature_fields=experiment.data.feature_fields,
        input_grid=experiment.model.input_grid,
    )
    n = len(dataset)
    indices = range(n) if not max_clouds or max_clouds >= n else np.linspace(0, n - 1, max_clouds).round().astype(int)
    samples = []
    for i in dict.fromkeys(int(i) for i in indices):
        torch.manual_seed(seed + i)
        try:
            samples.append((str(dataset.paths[i]), dataset._load_sample(i)))
        except (OSError, ValueError) as exc:
            print(f"skipping cloud {dataset.paths[i]}: {exc}", file=sys.stderr)
    if not samples:
        raise ValueError(f"no usable point clouds in {pcd_dir}")
    return dataset.in_channels, samples


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def ema_gap(model: Sonata) -> float:
    num = den = 0.0
    for t, s in zip(model.teacher.parameters(), model.student.parameters(), strict=True):
        num += float((t.float() - s.float()).pow(2).sum())
        den += float(t.float().pow(2).sum())
    return math.sqrt(num) / max(math.sqrt(den), 1e-12)


def _file_id(path: Path) -> dict:
    """Identity of a checkpoint file, used by ``--incremental`` to detect unchanged results."""
    stat = path.stat()
    return {"checkpoint": str(path), "checkpoint_size": stat.st_size, "checkpoint_mtime": stat.st_mtime}


def _np(x: torch.Tensor) -> np.ndarray:
    return x.detach().float().cpu().numpy()


@torch.no_grad()
def augment_view(
    view: dict, voxel_size: tuple[float, float, float], depth: int, gen: torch.Generator, full: bool = True
) -> dict | None:
    """Evaluation-time augmentation of a view. ``full``: random z-rotation, scale 0.9-1.1, 30 % point dropout,
    re-voxelisation; otherwise only the 30 % dropout (no geometric change).

    The training dataset currently feeds identical inputs to both global views, so cross-view consistency cannot
    be measured from them. This builds a genuinely different view of the same scene. ``origin_coord`` stays the
    un-augmented frame (averaged per new voxel), so correspondences with the base view remain known.
    """
    origin, feat = view["origin_coord"], view["feat"]
    dev = origin.device
    keep = torch.rand(origin.shape[0], generator=gen, device="cpu").to(dev) < 0.7
    if int(keep.sum()) < 32:
        return None
    if not full:  # light: only drop 30 % of the voxels, same frame and same voxel grid (density robustness)
        return {
            "coord": view["coord"][keep],
            "origin_coord": origin[keep],
            "feat": feat[keep],
            "grid_coord": view["grid_coord"][keep],
            "batch": torch.zeros(int(keep.sum()), dtype=torch.long, device=dev),
        }
    angle = float(torch.rand(1, generator=gen) * 2 * math.pi - math.pi)
    scale = float(0.9 + 0.2 * torch.rand(1, generator=gen))
    rot = origin.new_tensor(
        [[math.cos(angle), -math.sin(angle), 0.0], [math.sin(angle), math.cos(angle), 0.0], [0, 0, 1]]
    )
    coord = scale * origin[keep] @ rot.T
    vs = origin.new_tensor(voxel_size)
    grid = torch.floor((coord - coord.min(0).values) / vs).long()
    inside = (grid < (1 << depth)).all(1)  # a rotated cloud can leave the serialisation grid: crop like the ROI would
    if int(inside.sum()) < 32:
        return None
    coord, grid, o, f = coord[inside], grid[inside], origin[keep][inside], feat[keep][inside]
    side = int(grid.max()) + 2
    key = (grid[:, 0] * side + grid[:, 1]) * side + grid[:, 2]
    uniq, inv = torch.unique(key, return_inverse=True)
    cnt = torch.bincount(inv, minlength=uniq.numel()).clamp_min(1).to(coord.dtype)[:, None]

    def mean(x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(uniq.numel(), x.shape[1], device=dev, dtype=x.dtype).index_add_(0, inv, x) / cnt

    first = torch.zeros(uniq.numel(), dtype=torch.long, device=dev).scatter_(0, inv, torch.arange(len(inv), device=dev))
    return {
        "coord": mean(coord),
        "origin_coord": mean(o),
        "feat": mean(f),
        "grid_coord": grid[first],
        "batch": torch.zeros(uniq.numel(), dtype=torch.long, device=dev),
    }


def coarse_voxel_size(model: Sonata) -> float:
    """Edge length (world units) of a cell at the ``up_cast_level`` resolution."""
    cfg = model.cfg
    strides = tuple(cfg.backbone.stride or (2,) * (len(cfg.backbone.enc_depths) - 1))
    stage = len(cfg.backbone.enc_depths) - 1 - cfg.up_cast_level
    base = max(cfg.input_grid.voxel_size) if cfg.input_grid is not None else 1.0
    return float(base * math.prod(strides[:stage]))


def _held_out_losses(model: Sonata, batch: dict, teacher_temp: float, seed: int) -> dict:
    torch.manual_seed(seed)
    out = model(batch, teacher_temp=teacher_temp)
    return dict(
        eval_loss_total=float(out["loss"]),
        eval_loss_mask=float(out["mask"]),
        eval_loss_roll_mask=float(out["roll_mask"]),
        eval_loss_unmask=float(out["unmask"]),
        sinkhorn_target_entropy=float(out["target_entropy"]),
        sinkhorn_proto_usage=float(out["proto_usage"]),
    )


def _masked_metrics(model: Sonata, s_logits, s_pid, masked, t0_mask, t0_pid, teacher_temp: float) -> dict:
    """Agreement of the masked student with the teacher."""
    c = model.cfg
    k = c.num_prototypes
    m: dict = {}
    m["coarse_mask_fraction"] = float(masked.float().mean())
    if masked.any():
        sp, tp = _np(s_pid[masked]).astype(int), _np(t0_pid[masked]).astype(int)
        m["st_agree_masked"] = float((sp == tp).mean())
        m["st_agree_chance"] = agreement_chance(sp, tp, k)
        m["st_agree_masked_lift"] = m["st_agree_masked"] - m["st_agree_chance"]
        # soft version, robust for thousands of prototypes where argmax agreement is nearly always ~0.
        # Baseline = best context-free predictor (the cloud's mean teacher distribution): information gain in nats is
        # how much better the student does by actually using the visible context. Collapse (one-hot teacher) or a
        # student that only learned the prototype prior gives ~0, so this cannot be gamed by degenerate prototypes.
        log_pt = F.log_softmax(t0_mask[masked].float() / teacher_temp, dim=-1)
        log_ps = F.log_softmax(s_logits[masked].float() / c.student_temp, dim=-1)
        pt = log_pt.exp()
        log_marg = pt.mean(0, keepdim=True).clamp_min(1e-12).log()
        kl = (pt * (log_pt - log_ps)).sum(-1).mean()
        kl_prior = (pt * (log_pt - log_marg)).sum(-1).mean()
        m["st_kl_masked"] = float(kl)
        m["st_info_gain_masked"] = float(kl_prior - kl)
        if float(kl_prior) > 1e-3:  # teacher carries information beyond its prior
            m["st_kl_explained_masked"] = float(1.0 - kl / kl_prior)
        top5 = s_logits[masked].topk(min(5, k), dim=-1).indices
        m["st_top5_masked"] = float((top5 == t0_pid[masked][:, None]).any(-1).float().mean())
    if (~masked).any():
        m["st_agree_unmasked"] = float((s_pid[~masked] == t0_pid[~masked]).float().mean())
    return m


def _cross_view_metrics(model: Sonata, gviews: list, t0, t0_pid) -> dict:
    c = model.cfg
    k = c.num_prototypes
    m: dict = {}
    a, b = gviews[0], gviews[1]
    m["cross_view_inputs_identical"] = bool(
        a["grid_coord"].shape == b["grid_coord"].shape
        and torch.equal(a["grid_coord"], b["grid_coord"])
        and torch.equal(a["feat"], b["feat"])
    )
    t1 = model._encode(model.teacher, [gviews[1]], masked=False)
    ia, ib = match_points(t0.origin, t0.scene, t1.origin, t1.scene, 1, c.match_radius)
    if ia.numel():
        pa = _np(t0_pid[ia]).astype(int)
        pb = _np(model.teacher.mask_head(t1.feat).argmax(1)[ib]).astype(int)
        m["cross_view_match_fraction"] = float(ia.numel() / max(t0.feat.shape[0], 1))
        m["cross_view_proto_agree"] = float((pa == pb).mean())
        m["cross_view_chance"] = agreement_chance(pa, pb, k)
        m["cross_view_lift"] = m["cross_view_proto_agree"] - m["cross_view_chance"]
    return m


def _correspondence_metrics(model: Sonata, view: dict, t0, seed: int) -> dict:
    c = model.cfg
    m: dict = {}
    voxel = tuple(c.input_grid.voxel_size) if c.input_grid is not None else (1.0, 1.0, 1.0)
    radius = 1.5 * coarse_voxel_size(model)
    for full, prefix in ((False, "corr_light_"), (True, "corr_")):
        gen = torch.Generator().manual_seed(seed + 7)
        aug = augment_view(view, voxel, model.teacher.backbone.serial_depth, gen, full)
        if aug is None:
            continue
        ta = model._encode(model.teacher, [aug], masked=False)
        res = correspondence_retrieval(_np(ta.feat), _np(ta.origin), _np(t0.feat), _np(t0.origin), radius)
        m.update({prefix + key.removeprefix("corr_"): value for key, value in res.items()})
    return m


def _local_global_metrics(model: Sonata, local_view: dict, t0, t0_unmask) -> dict:
    """Local view (student, unmask head) vs. teacher global view 0."""
    c = model.cfg
    k = c.num_prototypes
    m: dict = {}
    sl = model._encode(model.student, [local_view], masked=False)
    ia, ib = match_points(sl.origin, sl.scene, t0.origin, t0.scene, 1, c.match_radius)
    if ia.numel():
        pl = _np(model.student.unmask_head(sl.feat).argmax(1)[ia]).astype(int)
        pg = _np(t0_unmask.argmax(1)[ib]).astype(int)
        m["local_global_agree"] = float((pl == pg).mean())
        m["local_global_lift"] = m["local_global_agree"] - agreement_chance(pl, pg, k)
    return m


@torch.no_grad()
def evaluate_cloud(
    model: Sonata,
    sample: dict,
    device: torch.device,
    teacher_temp: float,
    seed: int,
    knn: int,
    probe_points: int = 3000,
) -> tuple[dict, dict]:
    """Metrics of one cloud and the arrays that are pooled over clouds (prototype ids, features, probe targets)."""
    batch = to_device(sample, device)
    gviews, lviews = batch["global_views"], batch.get("local_views") or []
    m: dict = {}
    pool: dict = {}
    rng = np.random.default_rng(seed)

    # 1) held-out training objective (eval mode -> no drop-path; masks / subsampling seeded).
    # NOTE: the teacher targets move during training, so these losses are not strictly comparable across steps.
    m.update(_held_out_losses(model, batch, teacher_temp, seed))

    # 2) teacher prototypes + features at the loss level (up_cast_level) of global view 0
    t0 = model._encode(model.teacher, [gviews[0]], masked=False)
    t0_mask = model.teacher.mask_head(t0.feat)
    t0_unmask = model.teacher.unmask_head(t0.feat)
    health, _ = compute_metrics(_np(t0.origin), _np(t0_mask), _np(t0_unmask), _np(t0.feat), knn, seed, teacher_temp)
    m.update(health)
    t0_pid = t0_mask.argmax(1)
    pool["pid_mask"], pool["pid_unmask"] = _np(t0_pid).astype(np.int32), _np(t0_unmask.argmax(1)).astype(np.int32)

    # 2b) rows for the geometry probe (targets from the neighbourhood of every coarse point)
    targets = geometry_targets(_np(t0.origin))
    if targets is not None:
        rows = rng.choice(len(targets), size=min(probe_points, len(targets)), replace=False)
        pool["probe_feat"], pool["probe_target"] = _np(t0.feat)[rows], targets[rows]

    # 3) masked student vs. teacher (rows align: same view -> same grid_coord -> same pooling)
    torch.manual_seed(seed + 1)
    s0 = model._encode(model.student, [gviews[0]], masked=True)
    s_logits = model.student.mask_head(s0.feat)
    s_pid = s_logits.argmax(1)
    masked = s0.mask
    m.update(_masked_metrics(model, s_logits, s_pid, masked, t0_mask, t0_pid, teacher_temp))

    # 4) cross-view teacher consistency between the two *training* global views (nearest matched point)
    if len(gviews) > 1:
        m.update(_cross_view_metrics(model, gviews, t0, t0_pid))

    # 4b) correspondence retrieval against augmented views of the same scene. "light" = voxel dropout only (what a
    # density-robust encoder should survive), full = additionally rotation + scale + re-voxelisation (invariance that
    # the current training never asks for, so it is informational).
    m.update(_correspondence_metrics(model, gviews[0], t0, seed))

    # 5) local view (student, unmask head) vs. teacher global view 0 (unmask head)
    if lviews:
        m.update(_local_global_metrics(model, lviews[0], t0, t0_unmask))
    return m, pool


def aggregate(per_cloud: list[dict]) -> tuple[dict, dict]:
    """Mean / std over clouds for every numeric metric.

    ``finite`` is AND-ed, other booleans are OR-ed (any cloud affected), and integers that are equal on every
    cloud (prototype count, feature dimension) stay integers.
    """
    mean, std = {}, {}
    keys = dict.fromkeys(key for d in per_cloud for key in d)
    for key in keys:
        values = [d[key] for d in per_cloud if key in d]
        if all(isinstance(v, bool) for v in values):
            mean[key] = all(values) if key == "finite" else any(values)
            continue
        if all(isinstance(v, int) for v in values) and len(set(values)) == 1:
            mean[key], std[key] = values[0], 0.0
            continue
        arr = np.asarray(values, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if len(arr):
            mean[key], std[key] = float(arr.mean()), float(arr.std())
    return mean, std


def evaluate_model(
    model: Sonata,
    args: argparse.Namespace,
    device: torch.device,
    samples: list[tuple[str, dict]],
    teacher_temp: float,
    reference: dict | None = None,
) -> tuple[list[dict], dict, dict]:
    """Evaluate all clouds; returns (per-cloud entries, mean metrics, std over clouds).

    Metrics that are properties of the whole data set rather than of a single cloud are computed on pooled
    rows: prototype usage (``pooled_*``) and the geometry probe (held-out by cloud).
    """
    model.eval()
    per_cloud, pools = [], []
    for i, (cloud_path, sample) in enumerate(samples):
        try:
            metrics, pool = evaluate_cloud(model, sample, device, teacher_temp, args.seed + i, args.knn)
            overall, _ = build_verdict(metrics, reference)
            per_cloud.append({"cloud": cloud_path, "verdict": overall, "metrics": metrics})
            pools.append(pool)
        except (RuntimeError, ValueError) as exc:  # e.g. OOM on one huge cloud: keep going
            per_cloud.append({"cloud": cloud_path, "error": str(exc)})
    ok = [entry["metrics"] for entry in per_cloud if "metrics" in entry]
    if not ok:
        return per_cloud, {}, {}
    mean, std = aggregate(ok)

    k = int(mean["n_prototypes"])
    for head in ("mask", "unmask"):
        pid = np.concatenate([p[f"pid_{head}"] for p in pools])
        for key, value in usage_stats(pid, k).items():
            mean[f"pooled_{key}_{head}"] = value
    probe = [(p["probe_feat"], p["probe_target"]) for p in pools if "probe_feat" in p]
    if probe:
        mean.update(ridge_probe_r2([f for f, _ in probe], [t for _, t in probe]))
        mean["probe_single_cloud"] = len(probe) < 2  # single cloud: rows interleaved, optimistic
    return per_cloud, mean, std


def build_baseline(
    checkpoint: Path,
    args: argparse.Namespace,
    device: torch.device,
    samples: list[tuple[str, dict]],
    teacher_temp: float,
) -> dict:
    """Randomly initialised model with the architecture of ``checkpoint``: the reference for "did it learn?"."""
    model, _ = _load_checkpoint_model(checkpoint, args.path_config, device, args.small_gpu)
    torch.manual_seed(args.seed)
    fresh = Sonata(model.cfg).to(device)
    del model
    per_cloud, mean, std = evaluate_model(fresh, args, device, samples, teacher_temp)
    overall, rows = build_verdict(mean)
    result = {"note": "random initialisation, same architecture; reference for lifts", "mean": mean, "std": std}
    result.update(verdict=overall, checks=[{"level": a, "check": b, "value": c} for a, b, c, _ in rows])
    return result


def evaluate_checkpoint(
    path: Path,
    step: int,
    args: argparse.Namespace,
    device: torch.device,
    in_channels: int,
    samples: list[tuple[str, dict]],
    teacher_temp: float,
    reference: dict | None = None,
) -> dict:
    t_start = time.time()
    model, ckpt_in_channels = _load_checkpoint_model(path, args.path_config, device, args.small_gpu)
    if ckpt_in_channels != in_channels:
        raise ValueError(f"checkpoint expects {ckpt_in_channels} input channels, eval data provides {in_channels}")

    per_cloud, mean, std = evaluate_model(model, args, device, samples, teacher_temp, reference)
    result: dict = {"step": step, **_file_id(path), "ema_gap": ema_gap(model)}
    if mean:
        overall, rows = build_verdict(mean, reference)
        result.update(
            verdict=overall,
            checks=[{"level": a, "check": b, "value": c} for a, b, c, _ in rows],
            clouds_fail=sum(e.get("verdict") == FAIL for e in per_cloud),
            clouds_warn=sum(e.get("verdict") == WARN for e in per_cloud),
            mean=mean,
            std=std,
        )
    else:
        result["error"] = "no cloud could be evaluated"
    if not args.no_per_cloud:
        result["per_cloud"] = per_cloud
    result["seconds"] = round(time.time() - t_start, 2)

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def build_trends(results: list[dict], baseline: dict | None = None) -> dict:
    """Per metric: series over steps, first/last/delta, extremes, whether it improved and, when a random-init
    ``baseline`` exists, the baseline value and the last checkpoint's lift over it."""
    ok = [r for r in results if "mean" in r]
    keys = dict.fromkeys(["ema_gap", *(key for r in ok for key in r["mean"])])
    trends = {}
    for key in keys:
        series = [(r["step"], r["ema_gap"] if key == "ema_gap" else r["mean"].get(key)) for r in ok]
        series = [(s, v) for s, v in series if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if len(series) < 1:
            continue
        steps, values = zip(*series, strict=True)
        i_min, i_max = int(np.argmin(values)), int(np.argmax(values))
        entry = {
            "steps": list(steps),
            "values": list(values),
            "first": values[0],
            "last": values[-1],
            "delta": values[-1] - values[0],
            "min": values[i_min],
            "min_step": steps[i_min],
            "max": values[i_max],
            "max_step": steps[i_max],
        }
        if key in HIGHER_IS_BETTER:
            entry.update(better="higher", improved=values[-1] > values[0], best_step=steps[i_max])
        elif key in LOWER_IS_BETTER:
            entry.update(better="lower", improved=values[-1] < values[0], best_step=steps[i_min])
        ref = (baseline or {}).get("mean", {}).get(key)
        if isinstance(ref, (int, float)) and not isinstance(ref, bool) and "better" in entry:
            sign = 1.0 if entry["better"] == "higher" else -1.0
            entry.update(
                baseline=ref, last_vs_baseline=sign * (values[-1] - ref), beats_baseline=sign * (values[-1] - ref) > 0
            )
        trends[key] = entry
    return trends


# (metric, kind, threshold): "rel_drop" = relative decrease, "abs_rise" / "rel_rise" = increase between
# consecutive checkpoints that is flagged as a possible regression / collapse onset.
ALERT_RULES = (
    ("perplexity_unmask", "rel_drop", 0.3),
    ("perplexity_mask", "rel_drop", 0.3),
    ("effective_rank", "rel_drop", 0.3),
    ("feature_spread", "rel_drop", 0.5),
    ("proto_coherence_lift", "abs_drop", 0.1),
    ("st_agree_masked_lift", "abs_drop", 0.1),
    ("top1_share_unmask", "abs_rise", 0.2),
    ("entropy_norm_unmask", "abs_rise", 0.15),
    ("pooled_perplexity_unmask", "rel_drop", 0.3),
    ("pooled_top1_share_unmask", "abs_rise", 0.2),
    ("probe_r2_mean", "abs_drop", 0.1),
    ("corr_light_recall", "abs_drop", 0.1),
    ("st_info_gain_masked", "abs_drop", 0.1),
    ("eval_loss_total", "rel_rise", 0.1),
)
_VERDICT_RANK = {"PASS": 0, "WARN": 1, "FAIL": 2}


def build_alerts(results: list[dict]) -> list[dict]:
    """Regressions between consecutive successfully evaluated checkpoints."""
    ok = [r for r in results if "mean" in r]
    alerts = []
    for prev, cur in zip(ok, ok[1:], strict=False):
        if _VERDICT_RANK.get(cur["verdict"], 0) > _VERDICT_RANK.get(prev["verdict"], 0):
            alerts.append(
                {"step": cur["step"], "metric": "verdict", "previous": prev["verdict"], "current": cur["verdict"]}
            )
        for key, kind, threshold in ALERT_RULES:
            a, b = prev["mean"].get(key), cur["mean"].get(key)
            if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
                continue
            change = {
                "rel_drop": (a - b) / max(abs(a), 1e-12),
                "rel_rise": (b - a) / max(abs(a), 1e-12),
                "abs_drop": a - b,
                "abs_rise": b - a,
            }[kind]
            if change > threshold:
                alerts.append(
                    {
                        "step": cur["step"],
                        "metric": key,
                        "previous": a,
                        "current": b,
                        "rule": f"{kind} > {threshold:g}",
                    }
                )
    return alerts


def learning_evidence(results: list[dict], baseline: dict | None) -> dict:
    """Does the last checkpoint beat the random-init reference on the metrics where that is meaningful?

    Only metrics a random PTv3 cannot already fill are used: student/teacher information gain and agreement on
    masked regions and prototype diversity. The geometry probe is listed with a tolerance (a random PTv3 already
    preserves local geometry, so "not worse" is the realistic expectation). Retrieval and locality are excluded:
    random features are strong there and a collapsed teacher inflates top-k agreement.
    """
    ok = [r for r in results if "mean" in r]
    if not ok or not baseline:
        return {}
    last, ref = ok[-1]["mean"], baseline["mean"]
    keys = (  # (metric, higher_is_better sign, tolerance)
        ("st_info_gain_masked", 1, 0.0),
        ("st_agree_masked_lift", 1, 0.0),
        ("pooled_perplexity_unmask", 1, 0.0),
        ("probe_r2_mean", 1, 0.02),
    )
    rows = {
        key: {"last": last[key], "random_init": ref[key], "ok": sign * (last[key] - ref[key]) > -tol}
        for key, sign, tol in keys
        if key in last and key in ref
    }
    return {
        "step": ok[-1]["step"],
        "metrics": rows,
        "passed": sum(v["ok"] for v in rows.values()),
        "of": len(rows),
    }


def read_report(path: Path) -> dict | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file) if path.suffix.lower() in {".yml", ".yaml"} else json.load(file)


def reusable_results(previous: dict | None, meta: dict) -> dict[str, dict]:
    """Results of an earlier report whose settings and checkpoint files are unchanged, keyed by path."""
    if not previous:
        return {}
    keys = (
        "pcd_dir",
        "clouds",
        "points_per_cloud",
        "assignment_temperature",
        "seed",
        "knn",
        "config",
        "baseline",
        "metrics_version",
    )
    if any(_to_builtin(previous.get("meta", {}).get(k)) != _to_builtin(meta.get(k)) for k in keys):
        print("incremental: evaluation settings changed, re-evaluating everything", file=sys.stderr)
        return {}
    reuse = {}
    for result in previous.get("checkpoints", []):
        path = Path(result.get("checkpoint", ""))
        if "error" in result or not path.is_file():
            continue
        current = _file_id(path)
        if all(result.get(k) == current[k] for k in ("checkpoint_size", "checkpoint_mtime")):
            reuse[str(path)] = result
    return reuse


def _to_builtin(obj):
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def write_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _to_builtin(report)
    with path.open("w", encoding="utf-8") as file:
        if path.suffix.lower() in {".yml", ".yaml"}:
            yaml.safe_dump(data, file, sort_keys=False, width=120)
        else:
            json.dump(data, file, indent=2)


def print_summary(results: list[dict], baseline: dict | None = None) -> None:
    cols = (
        ("loss", ("eval_loss_total",), "{:.3f}"),
        ("perp", ("pooled_perplexity_unmask", "perplexity_unmask"), "{:.1f}"),
        ("top1", ("pooled_top1_share_unmask", "top1_share_unmask"), "{:.0%}"),
        ("infogain", ("st_info_gain_masked",), "{:.3f}"),
        ("recall", ("corr_light_recall",), "{:.0%}"),
        ("recallR", ("corr_recall",), "{:.0%}"),
        ("probe", ("probe_r2_mean",), "{:.2f}"),
        ("locAUC", ("locality_auc",), "{:.2f}"),
        ("rank", ("effective_rank",), "{:.1f}"),
    )

    def row(label, verdict, mean, tail):
        cells = []
        for _, keys, fmt in cols:
            key = next((k for k in keys if k in mean), None)
            cells.append(fmt.format(mean[key]) if key else "-")
        print(f"{label:>9} {verdict:>7} " + " ".join(f"{c:>7}" for c in cells) + f" {tail:>8}")

    print("\n" + f"{'step':>9} {'verdict':>7} " + " ".join(f"{name:>7}" for name, _, _ in cols) + f" {'ema_gap':>8}")
    if baseline:
        row("rand-init", baseline["verdict"], baseline["mean"], "-")
    for r in results:
        if "mean" not in r:
            print(f"{r['step']:>9} {'ERROR':>7}  {r.get('error', '')}")
            continue
        row(r["step"], r["verdict"], r["mean"], f"{r['ema_gap']:.4f}")
    print()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint_dir", type=Path, help="Folder with Sonata training checkpoints (step_*.pt/.pth)")
    parser.add_argument("pcd_dir", type=Path, help="Folder with evaluation PCD/PLY clouds (searched recursively)")
    parser.add_argument(
        "--path-config",
        "--cfg",
        dest="path_config",
        type=Path,
        default=Path("./experiments/ssl/sonata_config.yml"),
        help="Sonata experiment YAML (data fields, input grid, teacher temperature)",
    )
    parser.add_argument(
        "--output", type=Path, help="Report path, .json or .yaml (default: <checkpoint_dir>/ssl_report.json)"
    )
    parser.add_argument("--max-clouds", type=int, default=8, help="Evenly spaced subset of clouds (0 = all)")
    parser.add_argument("--num-points", type=int, help="Points per cloud (default: data.points_per_cloud)")
    parser.add_argument(
        "--teacher-temp", type=float, help="Fixed assignment temperature (default: train.teacher_temp_end)"
    )
    parser.add_argument("--knn", type=int, default=8, help="Neighbours for spatial-coherence metrics")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--every", type=int, default=1, help="Evaluate every n-th checkpoint (last one always)")
    parser.add_argument(
        "--small-gpu", action="store_true", help="Legacy checkpoints without model_config, trained with --small-gpu"
    )
    parser.add_argument("--no-per-cloud", action="store_true", help="Omit per-cloud details from the report")
    parser.add_argument("--html", type=Path, help="Also write a self-contained HTML report with trend charts")
    parser.add_argument("--csv", type=Path, help="Also write one CSV row per checkpoint")
    parser.add_argument(
        "--no-baseline", action="store_true", help="Skip the randomly initialised reference model (not recommended)"
    )
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Reuse results of unchanged checkpoints from an existing report at --output (same settings)",
    )
    parser.add_argument("--device", help="Torch device (default: project device selection)")
    return parser


def _evaluate_checkpoints(
    checkpoints: list, reuse: dict, args, device, in_channels: int, samples: list, teacher_temp: float, reference
) -> list[dict]:
    results = []
    for step, path in checkpoints:
        if str(path) in reuse:
            results.append(reuse[str(path)])
            continue
        print(f"  step {step:>8}: {path.name} ...", flush=True)
        try:
            results.append(evaluate_checkpoint(path, step, args, device, in_channels, samples, teacher_temp, reference))
        except Exception as exc:  # one unreadable/incompatible checkpoint must not abort the sweep
            message = f"{type(exc).__name__}: {str(exc).strip().splitlines()[0][:160] if str(exc).strip() else ''}"
            print(f"    failed: {message}", file=sys.stderr)
            results.append({"step": step, "checkpoint": str(path), "error": message})
    return results


def _write_and_print(report: dict, args, output: Path, results: list, baseline) -> None:
    write_report(report, output)
    if args.html:
        write_html(report, args.html)
        print(f"Saved HTML report to {args.html}")
    if args.csv:
        write_csv(report, args.csv)
        print(f"Saved CSV to {args.csv}")
    print_summary(results, baseline)
    rec = report["ranking"]["recommended"]
    if rec:
        print(f"Recommended checkpoint: step {rec['step']} (score {rec.get('score')})")
    print(f"Convergence: {report['convergence'].get('_overall', {}).get('suggestion', 'n/a (need >= 3 checkpoints)')}")
    for alert in report["alerts"]:
        print(f"ALERT step {alert['step']}: {alert['metric']} {alert['previous']} -> {alert['current']}")
    print(f"Saved report to {output}")


def main() -> int:
    args = _parser().parse_args()

    try:
        experiment = load_yaml(args.path_config, SonataExperimentConfig)
        teacher_temp = args.teacher_temp or experiment.train.teacher_temp_end
        device = torch.device(args.device) if args.device else get_device()

        checkpoints = find_checkpoints(args.checkpoint_dir)
        if not checkpoints:
            raise ValueError(f"no *.pt / *.pth checkpoints with a step number in {args.checkpoint_dir}")
        if args.every > 1:
            checkpoints = checkpoints[:-1][:: args.every] + checkpoints[-1:]

        points = args.num_points or experiment.data.points_per_cloud
        in_channels, samples = build_eval_samples(args.pcd_dir, experiment, points, args.max_clouds, args.seed)
        output = args.output or args.checkpoint_dir / "ssl_report.json"
        meta = {
            "checkpoint_dir": str(args.checkpoint_dir),
            "pcd_dir": str(args.pcd_dir),
            "config": str(args.path_config),
            "clouds": [p for p, _ in samples],
            "points_per_cloud": points,
            "assignment_temperature": teacher_temp,
            "seed": args.seed,
            "knn": args.knn,
            "baseline": not args.no_baseline,
            "metrics_version": METRICS_VERSION,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "note": "heuristic label-free collapse/consistency signals; confirm with a probe",
        }
        reuse = reusable_results(read_report(output), meta) if args.incremental else {}
        print(
            f"Evaluating {len(checkpoints)} checkpoints on {len(samples)} clouds ({device}, T={teacher_temp:g})"
            + (f", reusing {sum(str(p) in reuse for _, p in checkpoints)}" if reuse else "")
        )

        baseline = None
        if not args.no_baseline:
            print("  random-init baseline ...", flush=True)
            baseline = build_baseline(checkpoints[-1][1], args, device, samples, teacher_temp)
        reference = baseline["mean"] if baseline else None

        results = _evaluate_checkpoints(checkpoints, reuse, args, device, in_channels, samples, teacher_temp, reference)

        alerts = build_alerts(results)
        report = {
            "meta": meta,
            "summary": {
                "evaluated": sum("mean" in r for r in results),
                "failed": [r["step"] for r in results if "mean" not in r],
                "verdicts": {r["step"]: r["verdict"] for r in results if "verdict" in r},
                "alerts": len(alerts),
            },
            "learning_evidence": learning_evidence(results, baseline),
            "alerts": alerts,
            "baseline": baseline,
            "checkpoints": results,
            "trends": build_trends(results, baseline),
        }
        enrich(report)  # adds ranking (recommended checkpoint) and convergence
        _write_and_print(report, args, output, results, baseline)
        return 0
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
