import argparse
import json
import math
import os
import random
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from components.dataset.image_only_dataset import ImageOnlyDataset
from components.vit.deit import deit_base, deit_small, deit_tiny
from components.vit.teacher_models import create_teacher_model
from torch.utils.data import DataLoader, DistributedSampler
from torchvision import transforms

from .config import load_config

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class RepresentationDistillation(nn.Module):
    def __init__(self, student_dim: int, teacher_dim: int, patch_weight: float, global_weight: float):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(student_dim, student_dim),
            nn.GELU(),
            nn.Linear(student_dim, teacher_dim),
        )
        self.patch_weight = patch_weight
        self.global_weight = global_weight

    @staticmethod
    def _cosine_loss(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        return (1.0 - F.cosine_similarity(student.float(), teacher.float(), dim=-1)).mean()

    def forward(
        self,
        student_tokens: torch.Tensor,
        teacher_map: torch.Tensor,
        student_grid: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        teacher_map = teacher_map.float()
        student_patch = student_tokens[:, 1:, :]
        projected = self.projector(student_patch)

        teacher_grid = teacher_map.shape[-2:]
        if projected.shape[1] != math.prod(teacher_grid):
            projected = (
                F.interpolate(
                    projected.reshape(projected.shape[0], *student_grid, projected.shape[-1]).permute(0, 3, 1, 2),
                    size=teacher_grid,
                    mode="bilinear",
                    align_corners=False,
                )
                .permute(0, 2, 3, 1)
                .reshape(projected.shape[0], -1, projected.shape[-1])
            )

        teacher_tokens = teacher_map.flatten(2).transpose(1, 2)
        patch_loss = self._cosine_loss(projected, teacher_tokens)
        student_global = F.normalize(projected.mean(dim=1), dim=-1)
        teacher_global = F.normalize(teacher_tokens.mean(dim=1), dim=-1)
        global_loss = (1.0 - (student_global * teacher_global).sum(dim=-1)).mean()
        total = self.patch_weight * patch_loss + self.global_weight * global_loss
        return {"loss": total, "patch": patch_loss, "global": global_loss}


def _init_distributed() -> tuple[bool, int, int, torch.device]:
    distributed = dist.is_available() and "RANK" in os.environ
    if distributed:
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        rank, world_size = 0, 1
    if torch.cuda.is_available():
        device = torch.device("cuda", rank if distributed else 0)
        torch.cuda.set_device(device)
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    return distributed, rank, world_size, device


def _build_student(variant: str, patch_size: int) -> nn.Module:
    if variant == "T":
        return deit_tiny(num_classes=0, distilled=False, patch_size=patch_size)
    if variant == "S":
        return deit_small(num_classes=0, distilled=False, patch_size=patch_size)
    return deit_base(num_classes=0, distilled=False, patch_size=patch_size)


def _build_loader(data_dirs: list[str], image_size: int, batch_size: int, num_workers: int, distributed: bool):
    transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                image_size, scale=(0.08, 1.0), interpolation=transforms.InterpolationMode.BICUBIC
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    dataset = ImageOnlyDataset(root_dirs=data_dirs, transform=transform)
    sampler = DistributedSampler(dataset, shuffle=True) if distributed else None
    kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": sampler is None,
        "num_workers": num_workers,
        "sampler": sampler,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": True,
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = 4
        kwargs["persistent_workers"] = True
    return DataLoader(**kwargs), sampler


def _save_checkpoint(path: Path, student, criterion, optimizer, scaler, epoch, cfg):
    payload = {
        "epoch": epoch,
        "student": student.module.state_dict() if hasattr(student, "module") else student.state_dict(),
        "projector": criterion.module.projector.state_dict()
        if hasattr(criterion, "module")
        else criterion.projector.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "config": asdict(cfg),
    }
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def train(cfg):  # noqa: C901
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)

    distributed, rank, world_size, device = _init_distributed()
    output_dir = Path(cfg.output_dir)
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)

    teacher = create_teacher_model(
        cfg.teacher,
        variant=cfg.teacher_variant,
        input_size=cfg.teacher_input_size,
        input_norm="denormalize",
        use_amp=(cfg.amp != "off"),
    )
    teacher.to(device)
    teacher.eval()

    student = _build_student(cfg.student_variant, cfg.student_patch_size)
    student.to(device)
    criterion = RepresentationDistillation(
        student.embed_dim,
        teacher.feature_dim,
        cfg.patch_weight,
        cfg.global_weight,
    ).to(device)

    optimizer = torch.optim.AdamW(
        list(student.parameters()) + list(criterion.parameters()),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    use_cuda_amp = device.type == "cuda" and cfg.amp != "off"
    if use_cuda_amp and cfg.amp == "fp16":
        autocast = torch.amp.autocast("cuda", dtype=torch.float16)
        scaler = torch.amp.GradScaler("cuda")
    elif use_cuda_amp:
        autocast = torch.amp.autocast("cuda", dtype=torch.bfloat16)
        scaler = None
    else:
        autocast = nullcontext()
        scaler = None

    start_epoch = 0
    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location=device, weights_only=False)
        student.load_state_dict(ckpt["student"])
        criterion.projector.load_state_dict(ckpt["projector"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if scaler is not None and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1

    if distributed:
        student = torch.nn.parallel.DistributedDataParallel(student, device_ids=[device.index])
        criterion = torch.nn.parallel.DistributedDataParallel(
            criterion,
            device_ids=[device.index] if device.type == "cuda" else None,
        )

    loader, sampler = _build_loader(cfg.data_dirs, cfg.image_size, cfg.batch_size, cfg.num_workers, distributed)
    for epoch in range(start_epoch, cfg.num_epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        student.train()
        criterion.train()
        loss_sum = torch.zeros((), device=device)
        patch_sum = torch.zeros((), device=device)
        global_sum = torch.zeros((), device=device)
        steps = 0

        for images in loader:
            images = images.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast:
                student_tokens = (student.module if hasattr(student, "module") else student).forward_features(images)
                with torch.no_grad():
                    teacher_map, _, _ = teacher.extract_features(images)
                grid = (
                    images.shape[-2] // cfg.student_patch_size,
                    images.shape[-1] // cfg.student_patch_size,
                )
                actual_criterion = criterion.module if hasattr(criterion, "module") else criterion
                losses = actual_criterion(student_tokens, teacher_map, grid)
                loss = losses["loss"]

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            loss_sum += loss.detach().float()
            patch_sum += losses["patch"].detach().float()
            global_sum += losses["global"].detach().float()
            steps += 1

        if distributed:
            totals = torch.stack([loss_sum, patch_sum, global_sum])
            dist.all_reduce(totals)
            loss_sum, patch_sum, global_sum = totals
            steps_tensor = torch.tensor(steps, device=device)
            dist.all_reduce(steps_tensor)
            steps = int(steps_tensor.item())

        if rank == 0:
            checkpoint = output_dir / f"epoch_{epoch:03d}.pt"
            _save_checkpoint(checkpoint, student, criterion, optimizer, scaler, epoch, cfg)
            print(
                f"epoch={epoch} loss={loss_sum.item() / max(steps, 1):.6f} "
                f"patch={patch_sum.item() / max(steps, 1):.6f} "
                f"global={global_sum.item() / max(steps, 1):.6f}"
            )

    if rank == 0:
        metadata = output_dir / "latest.json"
        metadata.write_text(json.dumps({"last_epoch": cfg.num_epochs - 1, "config": asdict(cfg)}, indent=2))
    if distributed:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description="Distill a frozen DINO/DINOv2 teacher into a DeiT-S/T student")
    parser.add_argument("--config", help="JSON configuration file")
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
