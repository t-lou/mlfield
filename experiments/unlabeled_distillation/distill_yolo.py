"""Label-free distillation of a frozen DINO / DINOv2 teacher into a YOLO-like CNN backbone (P3 / P4 / P5).

CNN counterpart of the Proteus recipe in ``distill.py`` (arXiv:2407.10366): a *feature*-level objective on every pyramid
level against the teacher's patch tokens and a *token*-level objective that regresses the teacher's CLS token from the
pooled P5 map. The patch-level (masked-view) objective is ViT-specific and not used here.
"""

import argparse
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from components.detection.yolo import ConvBlock
from components.distillation.teacher_models import create_teacher_model
from components.utils.logger import logger
from components.utils.run import setup_run

from .common import (
    build_loader,
    build_optimizer,
    enable_fast_math,
    fit,
    make_autocast,
    run_rank0_first,
    save_atomic,
    setup_distributed,
)
from .config import TrainConfig
from .config import load_config as _load_config
from .data import build_datasets

LEVELS = ("p3", "p4", "p5")


@dataclass
class YOLODistillationConfig(TrainConfig):
    student_variant: str = "S"
    target_norm: str = "layernorm"  # the CNN adapters regress standardised targets (as in the first version)
    output_dir: str = "experiments/unlabeled_distillation/runs_yolo"
    # loss weights per pyramid level and for the token (CLS) objective ("global" is the old name of "token")
    weights: dict[str, float] | None = None

    def validate(self) -> None:
        super().validate()
        if self.student_variant not in {"N", "S", "M"}:
            raise ValueError("student_variant must be N, S, or M")
        weights = dict(self.weights or {})
        if "global" in weights:
            weights.setdefault("token", weights.pop("global"))
        defaults = {"p3": 0.5, "p4": 1.0, "p5": 0.5, "token": 0.5}
        unknown = set(weights) - set(defaults)
        if unknown:
            raise ValueError(f"Unknown loss weights {sorted(unknown)}; use {sorted(defaults)}")
        self.weights = {**defaults, **weights}


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, blocks: int):
        super().__init__()
        self.blocks = nn.Sequential(
            *[
                nn.Sequential(
                    ConvBlock(channels, channels),
                    ConvBlock(channels, channels),
                )
                for _ in range(blocks)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = x + block(x)
        return x


class YOLOLikeBackbone(nn.Module):
    """Separate YOLO-like P3/P4/P5 implementation for SSL distillation experiments.

    ``adapters`` (1x1 conv MLPs to the teacher width, one per level) and ``token_head`` (LayerNorm + Linear on the pooled
    P5 map -> teacher CLS) only exist for the distillation; the backbone itself is ``stem`` ... ``stage5``.
    """

    VARIANTS = {
        "N": ((32, 64, 128, 256), (1, 1, 1)),
        "S": ((64, 128, 256, 512), (1, 2, 2)),
        "M": ((96, 192, 384, 768), (2, 3, 3)),
    }
    HEAD_PREFIXES = ("adapters.", "token_head.")

    def __init__(self, variant: str = "S", teacher_dim: int = 1024):
        super().__init__()
        channels, depths = self.VARIANTS[variant]
        c1, c2, c3, c4 = channels
        self.stem = ConvBlock(3, c1, stride=2)
        self.stage2 = nn.Sequential(ConvBlock(c1, c2, stride=2), ResidualBlock(c2, depths[0]))
        self.stage3 = nn.Sequential(ConvBlock(c2, c3, stride=2), ResidualBlock(c3, depths[1]))
        self.stage4 = nn.Sequential(ConvBlock(c3, c4, stride=2), ResidualBlock(c4, depths[2]))
        self.stage5 = ConvBlock(c4, c4, stride=2)
        self.out_channels = (c3, c4, c4)
        self.adapters = nn.ModuleDict(
            {
                "p3": nn.Sequential(nn.Conv2d(c3, c3, 1), nn.SiLU(), nn.Conv2d(c3, teacher_dim, 1)),
                "p4": nn.Sequential(nn.Conv2d(c4, c4, 1), nn.SiLU(), nn.Conv2d(c4, teacher_dim, 1)),
                "p5": nn.Sequential(nn.Conv2d(c4, c4, 1), nn.SiLU(), nn.Conv2d(c4, teacher_dim, 1)),
            }
        )
        self.token_head = nn.Sequential(nn.LayerNorm(c4), nn.Linear(c4, teacher_dim))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p1 = self.stem(x)
        p2 = self.stage2(p1)
        p3 = self.stage3(p2)
        p4 = self.stage4(p3)
        p5 = self.stage5(p4)
        return p3, p4, p5

    def backbone_state_dict(self) -> dict[str, torch.Tensor]:
        """Weights without the distillation heads, for the detector."""
        return {k: v for k, v in self.state_dict().items() if not k.startswith(self.HEAD_PREFIXES)}


def _load_student_state_dict(student: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    """Load checkpoints saved before the shared ConvBlock used the ``bn`` attribute name and before ``token_head``."""
    migrated = {}
    for key, value in state_dict.items():
        migrated_key = key.replace(".norm.", ".bn.")
        if migrated_key in migrated:
            raise ValueError(f"Checkpoint contains duplicate student weights for {migrated_key}")
        migrated[migrated_key] = value
    result = student.load_state_dict(migrated, strict=False)
    missing = [k for k in result.missing_keys if not k.startswith("token_head.")]
    if missing or result.unexpected_keys:
        raise RuntimeError(
            f"Checkpoint does not match the student: missing {missing}, unexpected {result.unexpected_keys}"
        )


def _resample(target: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
    """Teacher map -> the student's native grid. Anti-aliased, since P5 (7x7) is much coarser than the teacher map."""
    if target.shape[-2:] == grid:
        return target
    return F.interpolate(target, size=grid, mode="bilinear", align_corners=False, antialias=True)


class YOLORepresentationLoss(nn.Module):
    def __init__(self, weights: dict[str, float]):
        super().__init__()
        weights = dict(weights)
        if "global" in weights:  # old name
            weights.setdefault("token", weights.pop("global"))
        self.weights = weights

    @staticmethod
    def _distance(student: torch.Tensor, target: torch.Tensor, dim: int) -> torch.Tensor:
        mse = (student - target).pow(2).mean()
        cosine = (1.0 - F.cosine_similarity(student, target, dim=dim, eps=1e-6)).mean()
        return mse + cosine

    def forward(
        self,
        student_maps: dict[str, torch.Tensor],
        teacher_map: torch.Tensor,
        student_token: torch.Tensor | None = None,
        teacher_cls: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """``teacher_map`` is (B, C, h, w) at the teacher's native grid and already normalised."""
        losses = {}
        total = 0.0
        for name in LEVELS:
            student = student_maps[name].float()
            target = _resample(teacher_map.float(), student.shape[-2:])
            losses[name] = self._distance(student, target, dim=1) * self.weights[name]
            total = total + losses[name]
        if student_token is not None and teacher_cls is not None:
            losses["token"] = self._distance(student_token.float(), teacher_cls.float(), dim=-1) * self.weights["token"]
            total = total + losses["token"]
        losses["loss"] = total
        return losses


class YOLODistillationModel(nn.Module):
    """Backbone + heads + loss in one module, so DDP wraps (and synchronises) everything."""

    def __init__(self, backbone: YOLOLikeBackbone, weights: dict[str, float]):
        super().__init__()
        self.backbone = backbone
        self.criterion = YOLORepresentationLoss(weights)

    def forward(self, images, teacher_cls, teacher_map):
        p3, p4, p5 = self.backbone(images.contiguous(memory_format=torch.channels_last))
        maps = {name: self.backbone.adapters[name](p) for name, p in zip(LEVELS, (p3, p4, p5))}
        token = self.backbone.token_head(p5.mean(dim=(2, 3)))
        return self.criterion(maps, teacher_map, token, teacher_cls)


def teacher_native_targets(teacher, images: torch.Tensor, target_norm: str):
    cls, fmap = teacher.extract_tokens(images)
    if target_norm == "layernorm":
        fmap = F.layer_norm(fmap.permute(0, 2, 3, 1), fmap.shape[1:2]).permute(0, 3, 1, 2)
        if cls is not None:
            cls = F.layer_norm(cls, cls.shape[-1:])
    return cls, fmap


def load_config(path: str | None = None, data_dirs: list[str] | None = None) -> YOLODistillationConfig:
    return _load_config(path, data_dirs, YOLODistillationConfig)


def train(cfg: YOLODistillationConfig):
    ctx = setup_distributed()
    seed = cfg.seed + ctx.rank
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    enable_fast_math()

    output_dir = Path(cfg.output_dir)
    if ctx.is_main:
        setup_run("distill_yolo", output_dir, cfg)  # log file and config.yaml in the output directory

    teacher_kwargs = {"registers": True} if cfg.teacher_registers else {}
    teacher = run_rank0_first(
        ctx,
        lambda: create_teacher_model(
            cfg.teacher,
            checkpoint_path=cfg.teacher_checkpoint,
            variant=cfg.teacher_variant,
            input_size=cfg.teacher_input_size,
            input_norm="none",  # the loader already delivers ImageNet-normalised images (what DINO / DINOv2 expect)
            use_amp=(cfg.amp != "off"),
            **teacher_kwargs,
        ),
    )
    teacher.to(ctx.device)
    teacher.eval()

    backbone = YOLOLikeBackbone(cfg.student_variant, teacher.feature_dim)
    model = YOLODistillationModel(backbone, cfg.weights).to(ctx.device).to(memory_format=torch.channels_last)

    train_set, val_set = build_datasets(cfg)
    loader, sampler = build_loader(train_set, cfg.batch_size, cfg.num_workers, ctx, train=True, seed=cfg.seed)
    val_loader = None
    if val_set is not None and cfg.val_every > 0:
        val_loader, _ = build_loader(val_set, cfg.batch_size, min(cfg.num_workers, 4), ctx, train=False, seed=cfg.seed)
    steps_per_epoch = len(loader) // cfg.grad_accum_steps
    if steps_per_epoch < 1:
        raise ValueError("dataset too small for batch_size * grad_accum_steps * world_size")
    peak_lr = cfg.peak_lr(ctx.world_size)

    optimizer = build_optimizer(model, peak_lr, cfg.weight_decay, ctx.device)
    autocast, scaler = make_autocast(ctx.device, cfg.amp)

    start_epoch = 0
    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location=ctx.device, weights_only=False)
        if "model" in ckpt:
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            if scaler is not None and ckpt.get("scaler"):
                scaler.load_state_dict(ckpt["scaler"])
        else:  # checkpoint of the first version: weights only, the optimizer / schedule start fresh
            logger.warning("Resuming from an old-format checkpoint: weights only, new optimizer and schedule")
            _load_student_state_dict(backbone, ckpt["student"])
        start_epoch = ckpt["epoch"] + 1

    if ctx.is_main:
        n_params = sum(p.numel() for p in backbone.parameters()) / 1e6
        logger.info(
            f"student YOLO-{cfg.student_variant} ({n_params:.1f}M params incl. heads), teacher {teacher.model_name}, "
            f"global batch {cfg.batch_size * cfg.grad_accum_steps * ctx.world_size}, peak lr {peak_lr:.2e}, "
            f"{steps_per_epoch} steps/epoch, {len(train_set)} train images"
        )

    def loss_fn(module, images, masks):
        t_cls, t_map = teacher_native_targets(teacher, images, cfg.target_norm)
        return module(images, t_cls, t_map)

    def export(path: Path, epoch: int) -> None:
        save_atomic(
            {
                "backbone": backbone.backbone_state_dict(),
                "variant": cfg.student_variant,
                "out_channels": backbone.out_channels,
                "config": asdict(cfg),
                "epoch": epoch,
            },
            path,
        )

    fit(
        cfg=cfg,
        ctx=ctx,
        model=model,
        loss_fn=loss_fn,
        loader=loader,
        sampler=sampler,
        val_loader=val_loader,
        optimizer=optimizer,
        scaler=scaler,
        autocast=autocast,
        peak_lr=peak_lr,
        steps_per_epoch=steps_per_epoch,
        start_epoch=start_epoch,
        output_dir=output_dir,
        export_fn=export,
    )


def main():
    parser = argparse.ArgumentParser(description="Distill DINO/DINOv2 into a separate YOLO-like CNN")
    parser.add_argument(
        "--config",
        default="experiments/unlabeled_distillation/default_distill_yolo.yaml",
        help="YAML (or JSON) configuration; a missing file is created with the defaults",
    )
    parser.add_argument("--data", nargs="+")
    parser.add_argument("--resume")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    cfg = load_config(args.config, args.data)
    if args.resume:
        cfg.resume = args.resume
    if args.output_dir:
        cfg.output_dir = args.output_dir
    train(cfg)


if __name__ == "__main__":
    main()
