import argparse
import json
import os
import random
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from components.dataset.image_only_dataset import ImageOnlyDataset
from components.vit.teacher_models import create_teacher_model
from torch.utils.data import DataLoader, DistributedSampler
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class YOLODistillationConfig:
    teacher: str = "dino-v2"
    teacher_variant: str = "l"
    teacher_input_size: int = 224
    student_variant: str = "S"
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 8
    num_epochs: int = 100
    lr: float = 1e-4
    weight_decay: float = 0.04
    amp: str = "bf16"
    output_dir: str = "experiments/unlabeled_distillation/runs_yolo"
    seed: int = 42
    data_dirs: list[str] | None = None
    resume: str | None = None
    weights: dict[str, float] | None = None

    def validate(self) -> None:
        if not self.data_dirs:
            raise ValueError("data_dirs must contain at least one image folder, ZIP, or TAR source")
        if self.teacher not in {"dino-v1", "dino-v2"}:
            raise ValueError("teacher must be 'dino-v1' or 'dino-v2'")
        if self.student_variant not in {"N", "S", "M"}:
            raise ValueError("student_variant must be N, S, or M")
        if self.amp not in {"bf16", "fp16", "off"}:
            raise ValueError("amp must be 'bf16', 'fp16', or 'off'")
        if self.weights is None:
            self.weights = {"p3": 0.5, "p4": 1.0, "p5": 0.5, "global": 0.5}


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.norm = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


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
    """Separate YOLO-like P3/P4/P5 implementation for SSL distillation experiments."""

    VARIANTS = {
        "N": ((32, 64, 128, 256), (1, 1, 1)),
        "S": ((64, 128, 256, 512), (1, 2, 2)),
        "M": ((96, 192, 384, 768), (2, 3, 3)),
    }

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

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p1 = self.stem(x)
        p2 = self.stage2(p1)
        p3 = self.stage3(p2)
        p4 = self.stage4(p3)
        p5 = self.stage5(p4)
        return p3, p4, p5


class YOLORepresentationLoss(nn.Module):
    def __init__(self, weights: dict[str, float]):
        super().__init__()
        self.weights = weights

    @staticmethod
    def _target(target: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
        if target.shape[-2:] != grid:
            target = F.interpolate(target, size=grid, mode="bilinear", align_corners=False)
        target = target.permute(0, 2, 3, 1)
        target = F.layer_norm(target, (target.shape[-1],)).permute(0, 3, 1, 2)
        return target

    def forward(
        self,
        student_maps: dict[str, torch.Tensor],
        teacher_map: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        losses = {}
        weighted = 0.0
        for name in ("p3", "p4", "p5"):
            student = student_maps[name].float()
            target = self._target(teacher_map, student.shape[-2:])
            mse = (student - target).pow(2).mean()
            cosine = 1.0 - F.cosine_similarity(student, target, dim=1, eps=1e-6)
            losses[name] = (mse + cosine.mean()).mul(self.weights[name])
            weighted = weighted + losses[name]

        pooled_student = F.normalize(student_maps["p5"].flatten(2).mean(dim=2), dim=-1)
        pooled_teacher = F.normalize(teacher_map.flatten(2).mean(dim=2), dim=-1)
        losses["global"] = (1.0 - (pooled_student * pooled_teacher).sum(dim=-1)).mean() * self.weights["global"]
        losses["loss"] = weighted + losses["global"]
        return losses


def load_config(path: str | None = None, data_dirs: list[str] | None = None) -> YOLODistillationConfig:
    values = json.loads(Path(path).read_text()) if path else {}
    if data_dirs:
        values["data_dirs"] = data_dirs
    cfg = YOLODistillationConfig(**values)
    cfg.validate()
    return cfg


def _init_distributed():
    distributed = dist.is_available() and "RANK" in os.environ
    if distributed:
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
        rank, world_size = dist.get_rank(), dist.get_world_size()
    else:
        rank, world_size = 0, 1
    if torch.cuda.is_available():
        device = torch.device("cuda", rank if distributed else 0)
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    return distributed, rank, world_size, device


def _build_loader(cfg: YOLODistillationConfig, distributed: bool):
    transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                cfg.image_size,
                scale=(0.08, 1.0),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    dataset = ImageOnlyDataset(root_dirs=cfg.data_dirs, transform=transform)
    sampler = DistributedSampler(dataset, shuffle=True) if distributed else None
    kwargs = {
        "dataset": dataset,
        "batch_size": cfg.batch_size,
        "shuffle": sampler is None,
        "sampler": sampler,
        "num_workers": cfg.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": True,
    }
    if cfg.num_workers > 0:
        kwargs["prefetch_factor"] = 4
        kwargs["persistent_workers"] = True
    return DataLoader(**kwargs), sampler


def train(cfg: YOLODistillationConfig):  # noqa: C901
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

    student = YOLOLikeBackbone(cfg.student_variant, teacher.feature_dim).to(device)
    criterion = YOLORepresentationLoss(cfg.weights).to(device)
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
        optimizer.load_state_dict(ckpt["optimizer"])
        if scaler is not None and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1

    if distributed:
        student = torch.nn.parallel.DistributedDataParallel(student, device_ids=[device.index])

    loader, sampler = _build_loader(cfg, distributed)
    for epoch in range(start_epoch, cfg.num_epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        student.train()
        loss_sum = torch.zeros((), device=device)
        steps = 0

        for images in loader:
            images = images.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast:
                backbone = student.module if hasattr(student, "module") else student
                p3, p4, p5 = backbone(images)
                student_maps = {
                    "p3": backbone.adapters["p3"](p3),
                    "p4": backbone.adapters["p4"](p4),
                    "p5": backbone.adapters["p5"](p5),
                }
                with torch.no_grad():
                    teacher_map, _, _ = teacher.extract_features(images)
                losses = criterion(student_maps, teacher_map)
            loss = losses["loss"]

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            loss_sum += loss.detach().float()
            steps += 1

        if distributed:
            dist.all_reduce(loss_sum)
            steps_tensor = torch.tensor(steps, device=device)
            dist.all_reduce(steps_tensor)
            steps = int(steps_tensor.item())

        if rank == 0:
            checkpoint = output_dir / f"epoch_{epoch:03d}.pt"
            payload = {
                "epoch": epoch,
                "student": student.module.state_dict() if hasattr(student, "module") else student.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "config": asdict(cfg),
            }
            tmp = checkpoint.with_suffix(".tmp")
            torch.save(payload, tmp)
            tmp.replace(checkpoint)
            print(f"epoch={epoch} loss={loss_sum.item() / max(steps, 1):.6f}")

    if rank == 0:
        (output_dir / "latest.json").write_text(
            json.dumps({"last_epoch": cfg.num_epochs - 1, "config": asdict(cfg)}, indent=2)
        )
    if distributed:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description="Distill DINO/DINOv2 into a separate YOLO-like CNN")
    parser.add_argument("--config")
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
