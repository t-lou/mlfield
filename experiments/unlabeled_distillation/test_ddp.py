"""Two real DDP processes (gloo, CPU): after ``fit`` both ranks must hold identical weights."""

import os
import socket
import tempfile
from pathlib import Path

import torch
import torch.multiprocessing as mp
from components.vit.deit import deit_tiny
from experiments.unlabeled_distillation.common import DistContext, build_loader, build_optimizer, fit
from experiments.unlabeled_distillation.config import DistillationConfig
from experiments.unlabeled_distillation.distill import DistillationModel

GRID, PATCH, DIM = 4, 16, 32


class ToyData(torch.utils.data.Dataset):
    def __len__(self):
        return 32

    def __getitem__(self, idx):
        gen = torch.Generator().manual_seed(idx)
        image = torch.randint(0, 255, (3, GRID * PATCH, GRID * PATCH), dtype=torch.uint8, generator=gen)
        mask = torch.zeros(GRID * GRID, dtype=torch.bool)
        mask[idx % 8 : idx % 8 + 4] = True
        return image, mask


def _worker(rank: int, port: int, out_dir: str, use_fit: bool):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.distributed.init_process_group("gloo", rank=rank, world_size=2)
    ctx = DistContext(True, rank, 2, rank, torch.device("cpu"))
    torch.manual_seed(0)
    student = deit_tiny(num_classes=0, distilled=False, patch_size=PATCH, base_res=GRID * PATCH, drop_path_rate=0.0)
    model = DistillationModel(student, DIM)
    teacher = torch.nn.Conv2d(3, DIM, PATCH, PATCH)
    teacher.requires_grad_(False)
    cfg = DistillationConfig(
        data_dirs=["x"], num_epochs=2, warmup_epochs=1, batch_size=4, grad_accum_steps=2, log_every=1000, amp="off"
    )
    loader, sampler = build_loader(ToyData(), cfg.batch_size, 0, ctx, train=True, seed=0)
    optimizer = build_optimizer(model, 1e-3, 0.05, ctx.device)

    def loss_fn(module, images, masks):
        with torch.no_grad():
            fmap = teacher(images)
        return module(images, masks, fmap.mean((2, 3)), fmap.flatten(2).transpose(1, 2))

    common = dict(
        cfg=cfg,
        ctx=ctx,
        model=model,
        loss_fn=loss_fn,
        loader=loader,
        sampler=sampler,
        val_loader=None,
        optimizer=optimizer,
        scaler=None,
        autocast=torch.autocast("cpu", enabled=False),
        peak_lr=1e-3,
        steps_per_epoch=len(loader) // 2,
        start_epoch=0,
        output_dir=Path(out_dir),
        export_fn=lambda *_: None,
    )
    if use_fit:
        fit(**common)
    else:  # the first version's pattern: DDP wrapper created, but ``.module`` called directly
        ddp = torch.nn.parallel.DistributedDataParallel(model)
        for images, masks in loader:
            from experiments.unlabeled_distillation.data import normalize_on_device

            images = normalize_on_device(images, ctx.device)
            loss = loss_fn(ddp.module, images, masks)["loss"]
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
    torch.save(model.state_dict(), Path(out_dir) / f"rank{rank}.pt")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _run(use_fit: bool) -> float:
    with tempfile.TemporaryDirectory() as out:
        mp.spawn(_worker, args=(_free_port(), out, use_fit), nprocs=2, join=True)
        a, b = (torch.load(Path(out) / f"rank{r}.pt") for r in range(2))
    return max((a[k] - b[k]).abs().max().item() for k in a)


def test_fit_keeps_ranks_in_sync_with_gradient_accumulation():
    assert _run(use_fit=True) < 1e-6


if __name__ == "__main__":
    print("max weight difference between ranks, fit():              ", _run(use_fit=True))
    print("max weight difference between ranks, ddp.module pattern: ", _run(use_fit=False))
