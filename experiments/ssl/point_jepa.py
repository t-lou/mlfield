"""Point-JEPA pretraining on the same PCD/PLY data pipeline as Sonata.

The model follows the patch/transformer design in https://arxiv.org/abs/2404.16432.
The object-centric method is applied to subsampled scenes; it does not use intensity.

All clouds of a batch are processed together: farthest point sampling, the patch sequencer, the block masks and
the transformers run on ``(B, ...)`` tensors, so one step costs a fixed number of kernel launches instead of one
Python loop per cloud. Clouds are centered and scaled to the unit ball inside the model (``normalize_scene``) and the
regression targets are layer-normalized, as in I-JEPA, so the loss cannot be lowered by shrinking the features.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from components.utils.config import load_config, load_yaml
from components.utils.device import get_device
from experiments.ssl.sonata import SonataExperimentConfig, build_train_loader


@dataclass
class PointJEPAConfig:
    num_patches: int = 64
    patch_size: int = 32
    embed_dim: int = 384
    encoder_depth: int = 12
    encoder_heads: int = 6
    predictor_dim: int = 192
    predictor_depth: int = 6
    predictor_heads: int = 6
    target_blocks: int = 4
    target_ratio: tuple[float, float] = (0.15, 0.2)
    context_ratio: tuple[float, float] = (0.4, 0.75)
    min_context_patches: int = 8  # masks leaving a smaller context are resampled
    normalize_scene: bool = True  # center each cloud and divide by its radius before patching
    normalize_patches: bool = True  # unit-radius patch shapes plus a learned embedding of the patch radius
    target_norm: str = "layer"  # "layer" | "global" (center over the batch, one scale) | "dim" (per-dimension scale)

    def __post_init__(self) -> None:
        self.target_ratio = tuple(self.target_ratio)
        self.context_ratio = tuple(self.context_ratio)
        if self.num_patches < 2 or self.patch_size < 1 or self.target_blocks < 1:
            raise ValueError("num_patches must be >= 2; patch_size and target_blocks must be positive")
        if min(self.encoder_depth, self.predictor_depth, self.encoder_heads, self.predictor_heads) < 1:
            raise ValueError("transformer depths and head counts must be positive")
        if self.embed_dim < 1 or self.predictor_dim < 1:
            raise ValueError("embedding dimensions must be positive")
        if self.embed_dim % self.encoder_heads or self.predictor_dim % self.predictor_heads:
            raise ValueError("embedding dimensions must be divisible by their head counts")
        if self.target_norm not in ("layer", "global", "dim"):
            raise ValueError("target_norm must be 'layer', 'global' or 'dim'")
        if not 1 <= self.min_context_patches < self.num_patches:
            raise ValueError("min_context_patches must be in [1, num_patches)")
        for name, ratio in (("target_ratio", self.target_ratio), ("context_ratio", self.context_ratio)):
            if len(ratio) != 2 or not 0 < ratio[0] <= ratio[1] <= 1:
                raise ValueError(f"{name} must be a range in (0, 1]")


@dataclass
class PointJEPATrainConfig:
    sonata_config: str = "experiments/ssl/sonata_config.yml"
    points_per_cloud: int = 1024
    batch_size: int = 8
    num_workers: int = 4
    max_steps: int = 100_000
    lr: float = 0.0005
    min_lr: float = 0.000001
    warmup_steps: int = 2000
    weight_decay: float = 0.05
    momentum_start: float = 0.996
    momentum_end: float = 1.0
    grad_clip: float = 3.0
    log_every: int = 100
    save_every: int = 5000
    out_dir: str = "checkpoints/point_jepa"
    amp: bool = True  # bfloat16 autocast on CUDA devices that support it
    resume: str | None = None

    def __post_init__(self) -> None:
        if min(self.points_per_cloud, self.batch_size, self.max_steps, self.log_every, self.save_every) < 1:
            raise ValueError("point count, batch size, max steps and intervals must be positive")
        if self.num_workers < 0 or self.warmup_steps < 0:
            raise ValueError("num_workers and warmup_steps must be non-negative")
        if not 0 <= self.momentum_start <= self.momentum_end <= 1:
            raise ValueError("EMA momenta must satisfy 0 <= start <= end <= 1")
        if self.lr <= 0 or not 0 <= self.min_lr <= self.lr or self.weight_decay < 0 or self.grad_clip <= 0:
            raise ValueError("invalid optimizer settings")


@dataclass
class PointJEPAExperimentConfig:
    model: PointJEPAConfig = field(default_factory=PointJEPAConfig)
    train: PointJEPATrainConfig = field(default_factory=PointJEPATrainConfig)


@torch.no_grad()
def batched_patch_indices(
    xyz: torch.Tensor, count: int, size: int, return_selected: bool = False
) -> tuple[torch.Tensor, ...]:
    """Farthest-point centers ``(B, count, 3)`` and nearest-neighbor indices ``(B, count, size)`` per cloud."""
    if xyz.ndim != 3 or xyz.shape[2] != 3 or xyz.shape[1] < max(count, size):
        raise ValueError(f"expected (B, N, 3) with N >= max({count}, {size}), got {tuple(xyz.shape)}")
    batch, points, _ = xyz.shape
    rows = torch.arange(batch, device=xyz.device)
    selected = torch.empty(batch, count, dtype=torch.long, device=xyz.device)
    distance = torch.full((batch, points), float("inf"), device=xyz.device)
    current = xyz.sum(dim=2).argmin(dim=1)
    for i in range(count):
        selected[:, i] = current
        distance = torch.minimum(distance, (xyz - xyz[rows, current][:, None]).square().sum(dim=2))
        distance[rows, current] = -1  # a chosen point is never farthest again
        current = distance.argmax(dim=1)
    centers = xyz[rows[:, None], selected]
    neighbors = torch.cdist(centers.float(), xyz.float()).topk(size, largest=False).indices
    return (centers, neighbors, selected) if return_selected else (centers, neighbors)


@torch.no_grad()
def patch_indices(xyz: torch.Tensor, count: int, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Farthest-point centers and nearest neighbors for one cloud."""
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < max(count, size):
        raise ValueError(f"expected (N, 3) with N >= max({count}, {size}), got {tuple(xyz.shape)}")
    centers, neighbors = batched_patch_indices(xyz[None], count, size)
    return centers[0], neighbors[0]


@torch.no_grad()
def batched_sequence_order(centers: torch.Tensor) -> torch.Tensor:
    """Greedy nearest-neighbor walk through the patch centers ``(B, P, 3)``; returns ``(B, P)`` indices."""
    batch, count, _ = centers.shape
    rows = torch.arange(batch, device=centers.device)
    distance = torch.cdist(centers.float(), centers.float())
    order = torch.empty(batch, count, dtype=torch.long, device=centers.device)
    available = torch.ones(batch, count, dtype=torch.bool, device=centers.device)
    current = centers.sum(dim=2).argmin(dim=1)
    for i in range(count):
        order[:, i] = current
        available[rows, current] = False
        current = distance[rows, current].masked_fill(~available, float("inf")).argmin(dim=1)
    return order


@torch.no_grad()
def sequence_centers(centers: torch.Tensor) -> torch.Tensor:
    return batched_sequence_order(centers[None])[0]


def _block_length(n: int, ratio: tuple[float, float]) -> int:
    value = ratio[0] + (ratio[1] - ratio[0]) * torch.rand(()).item()
    return min(n, max(1, round(n * value)))


def _sample_blocks(n: int, cfg: PointJEPAConfig, lengths: list[int] | None = None):
    """CPU sampling: ordered target blocks and a context window without the targets' union."""
    for _ in range(128):
        sizes = lengths or [min(n - 1, _block_length(n, cfg.target_ratio)) for _ in range(cfg.target_blocks)]
        excluded = torch.zeros(n, dtype=torch.bool)
        targets = []
        for length in sizes:
            start = torch.randint(n - length + 1, ()).item()
            block = torch.arange(start, start + length)
            targets.append(block)
            excluded[block] = True
        length = _block_length(n, cfg.context_ratio)
        starts = torch.arange(n - length + 1)
        free = ~excluded[starts[:, None] + torch.arange(length)]
        valid_starts = starts[free.sum(dim=1) >= cfg.min_context_patches]
        if len(valid_starts):
            candidates = valid_starts[torch.randint(len(valid_starts), ())] + torch.arange(length)
            return candidates[~excluded[candidates]], targets
    raise ValueError("could not sample a large enough context; reduce target ratios or target_blocks")


def sample_blocks(n: int, cfg: PointJEPAConfig, device: torch.device) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Sample ordered target blocks and a context block (at least ``min_context_patches``) disjoint from them."""
    context, targets = _sample_blocks(n, cfg)
    return context.to(device), [block.to(device) for block in targets]


def sample_batch_blocks(
    batch: int, n: int, cfg: PointJEPAConfig, device: torch.device
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Masks for a batch, I-JEPA style: block sizes are shared, positions are drawn per cloud.

    Returns the context indices ``(B, M)`` (all clouds cut to the smallest context) and one ``(B, L_t)`` index tensor
    per target block, so the whole batch runs through the transformers at once.
    """
    lengths = [min(n - 1, _block_length(n, cfg.target_ratio)) for _ in range(cfg.target_blocks)]
    samples = [_sample_blocks(n, cfg, lengths) for _ in range(batch)]
    keep = min(len(context) for context, _ in samples)
    contexts = []
    for context, _ in samples:
        chosen = torch.randperm(len(context))[:keep].sort().values
        contexts.append(context[chosen])
    targets = [torch.stack([blocks[k] for _, blocks in samples]) for k in range(cfg.target_blocks)]
    return torch.stack(contexts).to(device), [block.to(device) for block in targets]


def effective_rank(features: torch.Tensor) -> float:
    """exp(entropy) of the normalized singular values of ``(T, D)`` features; low values mean (partial) collapse."""
    values = torch.linalg.svdvals(features.float() - features.float().mean(dim=0, keepdim=True))
    share = values.square() / values.square().sum().clamp_min(1e-12)
    return float(torch.exp(-(share * share.clamp_min(1e-12).log()).sum()))


class PatchEncoder(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.first = nn.Sequential(nn.Linear(3, 128), nn.GELU(), nn.Linear(128, 256))
        self.second = nn.Sequential(nn.Linear(512, 512), nn.GELU(), nn.Linear(512, dim))

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """``(..., S, 3)`` patches to ``(..., dim)`` tokens (mini PointNet, max pooled over the S points)."""
        local = self.first(patches)
        pooled = local.amax(dim=-2, keepdim=True).expand_as(local)
        return self.second(torch.cat((local, pooled), dim=-1)).amax(dim=-2)


def _transformer(dim: int, heads: int, depth: int) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        dim, heads, dim_feedforward=4 * dim, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
    )
    return nn.TransformerEncoder(layer, depth, norm=nn.LayerNorm(dim), enable_nested_tensor=False)


class PointJEPA(nn.Module):
    def __init__(self, cfg: PointJEPAConfig):
        super().__init__()
        self.cfg = cfg
        self.patch_encoder = PatchEncoder(cfg.embed_dim)
        self.position = nn.Sequential(nn.Linear(3, 128), nn.GELU(), nn.Linear(128, cfg.embed_dim))
        self.patch_radius = nn.Linear(1, cfg.embed_dim) if cfg.normalize_patches else None
        self.context_encoder = _transformer(cfg.embed_dim, cfg.encoder_heads, cfg.encoder_depth)
        self.target_encoder = copy.deepcopy(self.context_encoder)
        self.target_encoder.requires_grad_(False)
        self.target_encoder.eval()
        self.predict_in = nn.Linear(cfg.embed_dim, cfg.predictor_dim)
        self.predict_position = nn.Sequential(nn.Linear(3, 128), nn.GELU(), nn.Linear(128, cfg.predictor_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, cfg.predictor_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        self.predictor = _transformer(cfg.predictor_dim, cfg.predictor_heads, cfg.predictor_depth)
        self.predict_out = nn.Linear(cfg.predictor_dim, cfg.embed_dim)
        self.last_stats: dict[str, torch.Tensor] = {}

    def train(self, mode: bool = True) -> PointJEPA:
        super().train(mode)
        self.target_encoder.eval()
        return self

    def tokenize(self, xyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(B, N, 3)`` clouds to patch centers (input units), tokens, position embeddings and normalized centers."""
        if self.cfg.normalize_scene:
            offset = xyz.mean(dim=1, keepdim=True)
            scale = (xyz - offset).norm(dim=2).amax(dim=1).clamp_min(1e-6)[:, None, None]
        else:
            offset, scale = torch.zeros_like(xyz[:, :1]), torch.ones_like(xyz[:, :1, :1])
        centers, neighbors = batched_patch_indices(xyz, self.cfg.num_patches, self.cfg.patch_size)
        order = batched_sequence_order(centers)
        rows = torch.arange(len(xyz), device=xyz.device)[:, None]
        centers, neighbors = centers[rows, order], neighbors[rows, order]
        normalized = (centers - offset) / scale
        patches = (xyz[rows[:, :, None], neighbors] - centers[:, :, None]) / scale[:, :, None]
        if self.patch_radius is None:
            return centers, self.patch_encoder(patches), self.position(normalized), normalized
        radius = patches.norm(dim=-1).amax(dim=-1, keepdim=True).clamp_min(1e-6)
        tokens = self.patch_encoder(patches / radius[..., None]) + self.patch_radius(radius.log())
        return centers, tokens, self.position(normalized), normalized

    def forward(self, xyz: torch.Tensor, collect_stats: bool = True) -> torch.Tensor:
        """Mean block-prediction loss over a batch of clouds ``(B, N, 3)`` (or one cloud ``(N, 3)``)."""
        xyz = xyz[None] if xyz.ndim == 2 else xyz
        _, tokens, positions, normalized = self.tokenize(xyz)
        rows = torch.arange(len(xyz), device=xyz.device)[:, None]
        context, targets = sample_batch_blocks(len(xyz), tokens.shape[1], self.cfg, xyz.device)
        with torch.no_grad():
            target_features = self.target_encoder((tokens + positions).detach())
            target_features = F.layer_norm(target_features.float(), target_features.shape[-1:])
            if self.cfg.target_norm != "layer":
                flat = target_features.flatten(0, 1)
                centered = target_features - flat.mean(dim=0)
                scale = centered.std() if self.cfg.target_norm == "global" else flat.std(dim=0)
                target_features = centered / scale.clamp_min(1e-3)
        context_features = self.context_encoder(tokens[rows, context] + positions[rows, context])
        context_features = self.predict_in(context_features) + self.predict_position(normalized[rows, context])
        losses, predictions = [], []
        for length in sorted({block.shape[1] for block in targets}):
            blocks = [block for block in targets if block.shape[1] == length]
            indices = torch.cat(blocks, dim=0)
            block_rows = rows.repeat(len(blocks), 1)
            mask = self.mask_token + self.predict_position(normalized[block_rows, indices])
            predictor_input = torch.cat((context_features.repeat(len(blocks), 1, 1), mask), dim=1)
            predicted = self.predict_out(self.predictor(predictor_input)[:, context.shape[1] :]).float()
            expected = target_features[block_rows, indices]
            losses.extend(
                F.smooth_l1_loss(p, e) for p, e in zip(predicted.chunk(len(blocks)), expected.chunk(len(blocks)))
            )
            if collect_stats:
                predictions.append(predicted.detach())
        if collect_stats:
            predicted = torch.cat([p.flatten(0, 1) for p in predictions], dim=0)
            self.last_stats = {
                "target_std": target_features.detach().flatten(0, 1).std(dim=0).mean(),
                "pred_std": predicted.std(dim=0).mean(),
                "target": target_features.detach().flatten(0, 1),
            }
        else:
            self.last_stats = {}
        return torch.stack(losses).mean()

    @torch.no_grad()
    def extract_features(self, xyz: torch.Tensor, encoder: str = "context") -> tuple[torch.Tensor, torch.Tensor]:
        """Patch centers and features of one cloud ``(N, 3)`` (or a batch ``(B, N, 3)``) from all patches.

        ``encoder`` is ``"context"`` (default) or ``"target"``; the EMA target encoder is what I-JEPA evaluates.
        """
        if encoder not in ("context", "target"):
            raise ValueError("encoder must be 'context' or 'target'")
        single = xyz.ndim == 2
        centers, tokens, positions, _ = self.tokenize(xyz[None] if single else xyz)
        net = self.context_encoder if encoder == "context" else self.target_encoder
        features = net(tokens + positions)
        return (centers[0], features[0]) if single else (centers, features)

    @torch.no_grad()
    def ema_update(self, momentum: float) -> None:
        torch._foreach_lerp_(
            list(self.target_encoder.parameters()), list(self.context_encoder.parameters()), 1 - momentum
        )


def load_checkpoint(path: Path, device: torch.device) -> tuple[PointJEPA, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("method") != "point_jepa":
        raise ValueError(f"{path} is not a Point-JEPA training checkpoint")
    model_config = dict(checkpoint["model_config"])
    model_config.setdefault("normalize_scene", False)  # checkpoints from before scene normalization
    model_config.setdefault("target_norm", "layer")
    model_config.setdefault("normalize_patches", False)
    model_config.setdefault("min_context_patches", 1)
    model = PointJEPA(PointJEPAConfig(**model_config))
    model.load_state_dict(checkpoint["model"])
    return model.to(device), checkpoint


def save_checkpoint(
    path: Path, model: PointJEPA, optimizer: torch.optim.Optimizer, train_cfg: PointJEPATrainConfig, step: int
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "method": "point_jepa",
            "model": model.state_dict(),
            "model_config": asdict(model.cfg),
            "train_config": asdict(train_cfg),
            "optimizer": optimizer.state_dict(),
            "step": step,
        },
        temporary,
    )
    os.replace(temporary, path)


def _schedule(step: int, config: PointJEPATrainConfig) -> tuple[float, float]:
    progress = step / max(1, config.max_steps - 1)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    lr = config.min_lr + (config.lr - config.min_lr) * cosine
    if step < config.warmup_steps:
        lr = config.lr * (step + 1) / config.warmup_steps
    momentum = config.momentum_end - (config.momentum_end - config.momentum_start) * cosine
    return lr, momentum


def build_optimizer(model: PointJEPA, config: PointJEPATrainConfig) -> torch.optim.AdamW:
    """AdamW without weight decay on biases, norm scales and the mask token."""
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (no_decay if parameter.ndim < 2 or name == "mask_token" else decay).append(parameter)
    groups = [{"params": decay, "weight_decay": config.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=config.lr)


def _restore_training(
    model: PointJEPA, optimizer: torch.optim.Optimizer, path: str | None, device: torch.device
) -> int:
    if path is None:
        return 0
    restored, checkpoint = load_checkpoint(Path(path), device)
    if asdict(restored.cfg) != asdict(model.cfg):
        raise ValueError("resume checkpoint model configuration does not match current configuration")
    model.load_state_dict(restored.state_dict())
    if len(checkpoint["optimizer"]["param_groups"]) == len(optimizer.param_groups):
        optimizer.load_state_dict(checkpoint["optimizer"])
    else:
        warnings.warn("checkpoint optimizer layout is outdated; optimizer state is restarted", stacklevel=2)
    return checkpoint["step"]


def cloud_batch(view: dict, minimum: int) -> torch.Tensor | None:
    """Stack the clouds of a collated view into ``(B, n, 3)``; ``n`` is the smallest cloud size of the batch.

    Clouds with fewer than ``minimum`` points are dropped, larger ones are randomly cut to ``n`` points.
    Returns ``None`` if no cloud is large enough.
    """
    _, counts = view["batch"].unique_consecutive(return_counts=True)
    clouds = [c for c in torch.split(view["coord"], counts.tolist()) if len(c) >= minimum]
    if not clouds:
        return None
    size = min(len(c) for c in clouds)
    return torch.stack([c[torch.randperm(len(c), device=c.device)[:size]] for c in clouds])


def _check_inputs(config: PointJEPAExperimentConfig) -> tuple[int, SonataExperimentConfig]:
    """(minimum points per cloud, data configuration)"""
    c, t = config.model, config.train
    minimum = max(c.num_patches, c.patch_size)
    if t.points_per_cloud < minimum:
        raise ValueError("points_per_cloud must be at least num_patches and patch_size")
    sonata_path = Path(t.sonata_config)
    if not sonata_path.is_file():
        raise FileNotFoundError(f"Sonata data configuration not found: {sonata_path}")
    sonata = load_yaml(sonata_path, SonataExperimentConfig)
    return minimum, sonata


def _train_step(model, optimizer, xyz: torch.Tensor, step: int, t, amp: bool) -> tuple:
    """One optimizer and EMA step; returns (loss, gradient norm, learning rate, EMA momentum)."""
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(xyz.device.type, dtype=torch.bfloat16, enabled=amp):
        loss = model(xyz, collect_stats=(step + 1) % t.log_every == 0)
    if not torch.isfinite(loss):
        raise RuntimeError(f"non-finite loss at step {step}")
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip)
    lr, momentum = _schedule(step, t)
    for group in optimizer.param_groups:
        group["lr"] = lr
    if torch.isfinite(grad_norm):
        optimizer.step()
        model.ema_update(momentum)
    else:
        warnings.warn(f"step {step}: non-finite grad norm, update skipped", stacklevel=2)
    return loss, grad_norm, lr, momentum


def _log_step(model, step: int, t, values: tuple, started: float, data_time: float) -> None:
    loss, grad_norm, lr, momentum = values
    stats = model.last_stats
    print(
        f"step {step} | loss {loss.item():.5f} | tgt_std {stats['target_std'].item():.3f} "
        f"pred_std {stats['pred_std'].item():.3f} rank {effective_rank(stats['target']):.1f} "
        f"| gn {float(grad_norm):.2f} | lr {lr:.3g} | ema {momentum:.5f} "
        f"| {(time.perf_counter() - started) / t.log_every:.3f} s/step "
        f"(data wait {data_time / t.log_every:.3f} s/step)",
        flush=True,
    )


def train(config: PointJEPAExperimentConfig, device: torch.device) -> None:
    c, t = config.model, config.train
    minimum, sonata = _check_inputs(config)
    _, loader = build_train_loader(
        sonata.data.data_dir,
        points_per_cloud=t.points_per_cloud,
        batch_size=t.batch_size,
        coord_fields=sonata.data.coord_fields,
        feature_fields=sonata.data.feature_fields,
        input_grid=sonata.model.input_grid,
        num_workers=t.num_workers,
        prefetch_factor=sonata.data.prefetch_factor,
        xyz_only=True,
    )
    model = PointJEPA(c).to(device)
    optimizer = build_optimizer(model, t)
    step = _restore_training(model, optimizer, t.resume, device)
    amp = t.amp and device.type == "cuda" and torch.cuda.is_bf16_supported()
    model.train()
    skipped, started, data_time = 0, time.perf_counter(), 0.0
    print(f"Point-JEPA: device {device}, AMP {'bf16' if amp else 'off'}, loader workers {t.num_workers}", flush=True)
    while step < t.max_steps:
        data_started = time.perf_counter()
        for batch in loader:
            data_time += time.perf_counter() - data_started
            xyz = cloud_batch(batch["global_views"][0], minimum)
            if xyz is None:
                skipped += 1
                if skipped > 1000:
                    raise RuntimeError(f"no cloud has the {minimum} points needed for one patch layout")
                data_started = time.perf_counter()
                continue
            skipped = 0
            xyz = xyz.to(device, non_blocking=True)
            loss, grad_norm, lr, momentum = _train_step(model, optimizer, xyz, step, t, amp)
            step += 1
            if step % t.log_every == 0:
                _log_step(model, step, t, (loss, grad_norm, lr, momentum), started, data_time)
                started = time.perf_counter()
                data_time = 0.0
            if step % t.save_every == 0 or step == t.max_steps:
                path = Path(t.out_dir) / f"step_{step:07d}.pt"
                save_checkpoint(path, model, optimizer, t, step)
            if step == t.max_steps:
                break
            data_started = time.perf_counter()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("default_point_jepa.yml"))
    parser.add_argument("--device", help="Torch device; defaults to the project device")
    args = parser.parse_args()
    config = load_config(args.config, PointJEPAExperimentConfig)
    train(config, torch.device(args.device) if args.device else get_device())


if __name__ == "__main__":
    main()
