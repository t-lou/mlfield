"""Point-JEPA pretraining on the same PCD/PLY data pipeline as Sonata.

The model follows the patch/transformer design in https://arxiv.org/abs/2404.16432.
The object-centric method is applied to subsampled scenes; it does not use intensity.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from components.utils.config import load_config, load_yaml
from components.utils.device import get_device
from experiments.ssl.sonata import SonataExperimentConfig, build_train_loader, to_device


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
def patch_indices(xyz: torch.Tensor, count: int, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Farthest-point centers and nearest neighbors for one cloud."""
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < max(count, size):
        raise ValueError(f"expected (N, 3) with N >= max({count}, {size}), got {tuple(xyz.shape)}")
    selected = torch.empty(count, dtype=torch.long, device=xyz.device)
    distance = torch.full((len(xyz),), float("inf"), device=xyz.device)
    current = xyz.sum(dim=1).argmin()
    for i in range(count):
        selected[i] = current
        distance = torch.minimum(distance, (xyz - xyz[current]).square().sum(dim=1))
        distance[selected[: i + 1]] = -1
        current = distance.argmax()
    centers = xyz[selected]
    neighbors = torch.cdist(centers.float(), xyz.float()).topk(size, largest=False).indices
    return centers, neighbors


@torch.no_grad()
def sequence_centers(centers: torch.Tensor) -> torch.Tensor:
    distance = torch.cdist(centers.float(), centers.float())
    order = torch.empty(len(centers), dtype=torch.long, device=centers.device)
    available = torch.ones(len(centers), dtype=torch.bool, device=centers.device)
    current = centers.sum(dim=1).argmin()
    for i in range(len(centers)):
        order[i] = current
        available[current] = False
        current = distance[current].masked_fill(~available, float("inf")).argmin()
    return order


def _block_length(n: int, ratio: tuple[float, float], device: torch.device) -> int:
    value = ratio[0] + (ratio[1] - ratio[0]) * torch.rand((), device=device).item()
    return min(n, max(1, round(n * value)))


def sample_blocks(n: int, cfg: PointJEPAConfig, device: torch.device) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Sample ordered target blocks and a context block disjoint from their union."""
    for _ in range(128):
        targets = []
        excluded = torch.zeros(n, dtype=torch.bool, device=device)
        for _ in range(cfg.target_blocks):
            length = min(n - 1, _block_length(n, cfg.target_ratio, device))
            start = torch.randint(n - length + 1, (), device=device).item()
            block = torch.arange(start, start + length, device=device)
            targets.append(block)
            excluded[block] = True
        if not excluded.all():
            break
    else:
        raise ValueError("could not sample a nonempty context; reduce target ratios or target_blocks")
    length = _block_length(n, cfg.context_ratio, device)
    starts = torch.arange(n - length + 1, device=device)
    windows = starts[:, None] + torch.arange(length, device=device)
    valid_starts = starts[(~excluded[windows]).any(dim=1)]
    start = valid_starts[torch.randint(len(valid_starts), (), device=device)]
    candidates = start + torch.arange(length, device=device)
    return candidates[~excluded[candidates]], targets


class PatchEncoder(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.first = nn.Sequential(nn.Linear(3, 128), nn.GELU(), nn.Linear(128, 256))
        self.second = nn.Sequential(nn.Linear(512, 512), nn.GELU(), nn.Linear(512, dim))

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        local = self.first(patches)
        pooled = local.amax(dim=1, keepdim=True).expand_as(local)
        return self.second(torch.cat((local, pooled), dim=-1)).amax(dim=1)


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

    def train(self, mode: bool = True) -> PointJEPA:
        super().train(mode)
        self.target_encoder.eval()
        return self

    def tokenize(self, xyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        centers, neighbors = patch_indices(xyz, self.cfg.num_patches, self.cfg.patch_size)
        order = sequence_centers(centers)
        centers, neighbors = centers[order], neighbors[order]
        tokens = self.patch_encoder(xyz[neighbors] - centers[:, None, :])
        return centers, tokens

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        centers, tokens = self.tokenize(xyz)
        positions = self.position(centers)
        context, targets = sample_blocks(len(centers), self.cfg, xyz.device)
        with torch.no_grad():
            target_features = self.target_encoder((tokens + positions).detach().unsqueeze(0))[0]
        context_features = self.context_encoder((tokens[context] + positions[context]).unsqueeze(0))
        context_features = self.predict_in(context_features) + self.predict_position(centers[context]).unsqueeze(0)
        losses = []
        for block in targets:
            mask = self.mask_token + self.predict_position(centers[block]).unsqueeze(0)
            predicted = self.predictor(torch.cat((context_features, mask), dim=1))[:, len(context) :]
            losses.append(F.smooth_l1_loss(self.predict_out(predicted)[0], target_features[block]))
        return torch.stack(losses).mean()

    @torch.no_grad()
    def extract_features(self, xyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        centers, tokens = self.tokenize(xyz)
        features = self.context_encoder((tokens + self.position(centers)).unsqueeze(0))[0]
        return centers, features

    @torch.no_grad()
    def ema_update(self, momentum: float) -> None:
        for target, context in zip(self.target_encoder.parameters(), self.context_encoder.parameters(), strict=True):
            target.lerp_(context, 1 - momentum)


def load_checkpoint(path: Path, device: torch.device) -> tuple[PointJEPA, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("method") != "point_jepa":
        raise ValueError(f"{path} is not a Point-JEPA training checkpoint")
    model = PointJEPA(PointJEPAConfig(**checkpoint["model_config"]))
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


def _restore_training(
    model: PointJEPA, optimizer: torch.optim.Optimizer, path: str | None, device: torch.device
) -> int:
    if path is None:
        return 0
    restored, checkpoint = load_checkpoint(Path(path), device)
    if asdict(restored.cfg) != asdict(model.cfg):
        raise ValueError("resume checkpoint model configuration does not match current configuration")
    model.load_state_dict(restored.state_dict())
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["step"]


def train(config: PointJEPAExperimentConfig, device: torch.device) -> None:
    c, t = config.model, config.train
    if t.points_per_cloud < max(c.num_patches, c.patch_size):
        raise ValueError("points_per_cloud must be at least num_patches and patch_size")
    sonata_path = Path(t.sonata_config)
    if not sonata_path.is_file():
        raise FileNotFoundError(f"Sonata data configuration not found: {sonata_path}")
    sonata = load_yaml(sonata_path, SonataExperimentConfig)
    _, loader = build_train_loader(
        sonata.data.data_dir,
        points_per_cloud=t.points_per_cloud,
        batch_size=t.batch_size,
        coord_fields=sonata.data.coord_fields,
        feature_fields=sonata.data.feature_fields,
        input_grid=sonata.model.input_grid,
        num_workers=t.num_workers,
        prefetch_factor=sonata.data.prefetch_factor,
        pin_memory=device.type == "cuda",
    )
    model = PointJEPA(c).to(device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=t.lr, weight_decay=t.weight_decay
    )
    step = _restore_training(model, optimizer, t.resume, device)
    model.train()
    while step < t.max_steps:
        for batch in loader:
            batch = to_device(batch, device)
            view = batch["global_views"][0]
            optimizer.zero_grad(set_to_none=True)
            losses = [model(view["coord"][view["batch"] == i]) for i in view["batch"].unique()]
            loss = torch.stack(losses).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip, error_if_nonfinite=True)
            lr, momentum = _schedule(step, t)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            model.ema_update(momentum)
            step += 1
            if step % t.log_every == 0:
                print(f"step {step} | loss {loss.item():.5f} | lr {lr:.3g}", flush=True)
            if step % t.save_every == 0 or step == t.max_steps:
                path = Path(t.out_dir) / f"step_{step:07d}.pt"
                save_checkpoint(path, model, optimizer, t, step)
            if step == t.max_steps:
                break


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("default_point_jepa.yml"))
    parser.add_argument("--device", help="Torch device; defaults to the project device")
    args = parser.parse_args()
    config = load_config(args.config, PointJEPAExperimentConfig)
    train(config, torch.device(args.device) if args.device else get_device())


if __name__ == "__main__":
    main()
