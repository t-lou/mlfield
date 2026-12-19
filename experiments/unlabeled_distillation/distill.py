"""Proteus-style (arXiv:2407.10366v2, "Accessing Vision Foundation Models via ImageNet-1K") label-free distillation of a
frozen DINO / DINOv2 teacher into a plain ViT student.

Objectives (all with weight 1 in the paper, all on features before any classifier, no labels, no logits):

* token   L_token = || P_cls(student CLS)            - teacher CLS ||^2        (clean view)
* feature L_feat  = || P_feat(student patch tokens)  - teacher patch tokens ||^2 (clean view)
* patch   L_patch = || P_patch(student patch tokens of the MASKED view) - teacher patch tokens of the CLEAN view ||^2

``P_*`` are LayerNorm + Linear heads (the paper's best projector, Table 20), the student is trained from random
initialisation, patch size equals the teacher's. Masking is iBOT-style (learnable mask token replaces the patch
embeddings of block-wise masked patches).

Not specified in the paper and chosen here (all configurable, see ``config.py``): mask ratio U(0.1, 0.5), patch loss on the
masked positions, no target normalisation, optimiser / schedule of the DeiT recipe (AdamW, lr 5e-4 * batch / 512,
weight decay 0.05, 5 warm-up epochs, cosine) with gradient clipping 3.0.
"""

import argparse
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from components.utils.logger import logger
from components.utils.run import setup_run
from components.vit.deit import deit_base, deit_small, deit_tiny
from components.vit.teacher_models import create_teacher_model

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
from .config import DistillationConfig, load_config
from .data import BlockMaskGenerator, build_datasets


def _projector(in_dim: int, out_dim: int) -> nn.Sequential:
    """P^cls / P^feat / P^patch of the paper: LayerNorm + Linear."""
    return nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, out_dim))


def token_distance(pred: torch.Tensor, target: torch.Tensor, kind: str) -> torch.Tensor:
    """Distance per token (channel dim reduced): ``(..., C) -> (...)``."""
    pred, target = pred.float(), target.float()
    if kind == "mse":
        return (pred - target).pow(2).mean(-1)
    if kind == "smooth_l1":
        return F.smooth_l1_loss(pred, target, reduction="none").mean(-1)
    return 1.0 - F.cosine_similarity(pred, target, dim=-1)


def masked_mean(values: torch.Tensor, weights: torch.Tensor | None) -> torch.Tensor:
    """Mean over the selected tokens as a weighted sum: no boolean indexing, hence no GPU -> CPU sync."""
    if weights is None:
        return values.mean()
    weights = weights.to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp(min=1.0)


def distance(pred: torch.Tensor, target: torch.Tensor, kind: str, weights: torch.Tensor | None = None) -> torch.Tensor:
    return masked_mean(token_distance(pred, target, kind), weights)


@torch.no_grad()
def _cosine(pred: torch.Tensor, target: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
    return masked_mean(F.cosine_similarity(pred.float(), target.float(), dim=-1), weights)


class DistillationModel(nn.Module):
    """Student ViT + Proteus projection heads + the loss. One module, so DDP wraps (and synchronises) everything.

    ``forward`` takes the already computed teacher targets, so the teacher stays outside of DDP / autograd.
    """

    def __init__(
        self,
        student: nn.Module,
        teacher_dim: int,
        *,
        token_weight: float = 1.0,
        feature_weight: float = 1.0,
        patch_weight: float = 1.0,
        loss: str = "mse",
        patch_loss_on: str = "masked",
        teacher_has_cls: bool = True,
        fuse_views: bool = True,
    ):
        super().__init__()
        self.student = student
        self.fuse_views = fuse_views
        dim = student.embed_dim
        if token_weight > 0 and not teacher_has_cls:
            logger.warning("Teacher has no CLS token: token-level loss disabled")
            token_weight = 0.0
        self.token_weight, self.feature_weight, self.patch_weight = token_weight, feature_weight, patch_weight
        self.loss_kind, self.patch_loss_on = loss, patch_loss_on
        # only the heads that are used exist, so DDP does not see unused parameters
        self.proj_cls = _projector(dim, teacher_dim) if token_weight > 0 else None
        self.proj_feat = _projector(dim, teacher_dim) if feature_weight > 0 else None
        self.proj_patch = _projector(dim, teacher_dim) if patch_weight > 0 else None
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim)) if patch_weight > 0 else None
        if self.mask_token is not None:
            nn.init.trunc_normal_(self.mask_token, std=0.02)

    @property
    def needs_masks(self) -> bool:
        return self.patch_weight > 0

    def encode(self, images: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Normalised student tokens ``(B, 1 + N, C)``; ``mask`` (B, N) bool replaces patch embeddings by the mask token
        before the position embedding is added (iBOT). Without a mask this equals ``student.forward_features``."""
        s = self.student
        x = s.patch_embed(images)
        if mask is not None:
            x = torch.where(mask.unsqueeze(-1), self.mask_token.to(x.dtype), x)
        grid_h, grid_w = images.shape[2] // s._patch_size, images.shape[3] // s._patch_size
        x = torch.cat([s.cls_token.expand(x.shape[0], -1, -1), x], dim=1) + s.interpolate_pos_encoding(grid_h, grid_w)
        for i, blk in enumerate(s.blocks):
            x = s._run(s._block_fn, x, blk, checkpointed=i < s.checkpoint_blocks)
        return s.norm(x)

    def forward(
        self,
        images: torch.Tensor,
        masks: torch.Tensor | None,
        teacher_cls: torch.Tensor | None,
        teacher_patches: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """``teacher_patches``: (B, N, C_t) on the student's patch grid, ``masks``: (B, N) bool or None."""
        out: dict[str, torch.Tensor] = {}
        total = images.new_zeros((), dtype=torch.float32)
        need_clean = self.proj_cls is not None or self.proj_feat is not None
        if self.proj_patch is not None and masks is None:
            raise ValueError("patch_weight > 0 needs the patch masks")
        if need_clean and self.proj_patch is not None and self.fuse_views:
            # one pass over [clean; masked]: half the kernel launches, larger matmuls (same maths, rows are independent)
            both = self.encode(torch.cat([images, images]), torch.cat([torch.zeros_like(masks), masks]))
            tokens, masked_tokens = both.chunk(2)
        else:
            tokens = self.encode(images) if need_clean else None
            masked_tokens = self.encode(images, masks) if self.proj_patch is not None else None

        if self.proj_cls is not None:
            pred = self.proj_cls(tokens[:, 0])
            out["token"] = distance(pred, teacher_cls, self.loss_kind)
            out["cos_cls"] = _cosine(pred, teacher_cls)
            total = total + self.token_weight * out["token"]
        if self.proj_feat is not None:
            pred = self.proj_feat(tokens[:, 1:])
            out["feature"] = distance(pred, teacher_patches, self.loss_kind)
            out["cos_feat"] = _cosine(pred, teacher_patches)
            total = total + self.feature_weight * out["feature"]
        if self.proj_patch is not None:
            pred = self.proj_patch(masked_tokens[:, 1:])
            weights = masks if self.patch_loss_on == "masked" else None
            out["patch"] = distance(pred, teacher_patches, self.loss_kind, weights)
            out["cos_patch"] = _cosine(pred, teacher_patches, weights)
            total = total + self.patch_weight * out["patch"]
        out["loss"] = total
        return out


def build_student(cfg: DistillationConfig) -> nn.Module:
    factory = {"T": deit_tiny, "S": deit_small, "B": deit_base}[cfg.student_variant]
    return factory(
        num_classes=0,
        distilled=False,
        patch_size=cfg.student_patch_size,
        base_res=cfg.image_size,
        drop_path_rate=cfg.drop_path_rate,
    )


def teacher_targets(
    teacher, images: torch.Tensor, grid: tuple[int, int], target_norm: str
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Frozen teacher -> (CLS (B, C) or None, patch tokens (B, N, C) resampled to the student's patch grid)."""
    cls, fmap = teacher.extract_tokens(images)
    if fmap.shape[-2:] != grid:
        fmap = F.interpolate(fmap, size=grid, mode="bilinear", align_corners=False, antialias=True)
    patches = fmap.flatten(2).transpose(1, 2)
    if target_norm == "layernorm":
        patches = F.layer_norm(patches, patches.shape[-1:])
        if cls is not None:
            cls = F.layer_norm(cls, cls.shape[-1:])
    return cls, patches


def build_distillation_datasets(cfg: DistillationConfig):
    grid = (cfg.image_size // cfg.student_patch_size,) * 2
    masks = (
        BlockMaskGenerator(grid, cfg.mask_ratio_min, cfg.mask_ratio_max, cfg.mask_min_block)
        if cfg.patch_weight > 0
        else None
    )
    return build_datasets(cfg, masks)


def _export_student(model: DistillationModel, cfg: DistillationConfig, path: Path, epoch: int) -> None:
    """Plain DeiT weights (no heads, no mask token) for the downstream detector / probes."""
    save_atomic({"student": model.student.state_dict(), "config": asdict(cfg), "epoch": epoch}, path)


def train(cfg: DistillationConfig):  # noqa: C901
    ctx = setup_distributed()
    seed = cfg.seed + ctx.rank  # different augmentation streams per rank
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    enable_fast_math()

    output_dir = Path(cfg.output_dir)
    if ctx.is_main:
        setup_run("distill", output_dir, cfg)  # log file and config.yaml in the output directory

    teacher_kwargs = {"registers": True} if cfg.teacher_registers else {}
    teacher = run_rank0_first(
        ctx,
        lambda: create_teacher_model(
            cfg.teacher,
            checkpoint_path=cfg.teacher_checkpoint,
            variant=cfg.teacher_variant,
            input_size=cfg.teacher_input_size,
            # the loader already delivers ImageNet-normalised images, which is what the official DINO / DINOv2
            # backbones expect ("denormalize" would feed them [0, 1] images)
            input_norm="none",
            use_amp=(cfg.amp != "off"),
            **teacher_kwargs,
        ),
    )
    teacher.to(ctx.device)
    teacher.eval()
    if teacher.config.patch_size != cfg.student_patch_size:
        logger.warning(
            f"student patch size {cfg.student_patch_size} != teacher patch size {teacher.config.patch_size}: the "
            "teacher map is resampled to the student grid (Proteus requires equal patch sizes)"
        )

    student = build_student(cfg)
    model = DistillationModel(
        student,
        teacher.feature_dim,
        token_weight=cfg.token_weight,
        feature_weight=cfg.feature_weight,
        patch_weight=cfg.patch_weight,
        loss=cfg.loss,
        patch_loss_on=cfg.patch_loss_on,
    ).to(ctx.device)

    train_set, val_set = build_distillation_datasets(cfg)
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
        if "model" not in ckpt:
            raise ValueError(
                f"{cfg.resume} was written by the first version of this experiment (different heads / objective) "
                "and cannot be resumed"
            )
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if scaler is not None and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1

    if ctx.is_main:
        n_student = sum(p.numel() for p in student.parameters()) / 1e6
        logger.info(
            f"student ViT-{cfg.student_variant}/{cfg.student_patch_size} ({n_student:.1f}M params), teacher "
            f"{teacher.model_name}, global batch {cfg.batch_size * cfg.grad_accum_steps * ctx.world_size}, "
            f"peak lr {peak_lr:.2e}, {steps_per_epoch} steps/epoch, {len(train_set)} train images"
        )

    grid = (cfg.image_size // cfg.student_patch_size,) * 2

    def loss_fn(module, images, masks):
        t_cls, t_patches = teacher_targets(teacher, images, grid, cfg.target_norm)
        return module(images, masks, t_cls, t_patches)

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
        export_fn=lambda path, epoch: _export_student(model, cfg, path, epoch),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Proteus-style distillation of a frozen DINO/DINOv2 teacher into a ViT"
    )
    parser.add_argument(
        "--config",
        default="experiments/unlabeled_distillation/default_distill.yaml",
        help="YAML (or JSON) configuration; a missing file is created with the defaults",
    )
    parser.add_argument("--data", nargs="+", help="folder, ZIP, or TAR image sources")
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
