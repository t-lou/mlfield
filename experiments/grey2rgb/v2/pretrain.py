"""Stage A (optional): masked luminance pretraining. python -m experiments.grey2rgb.v2.pretrain --data /images

Only L is used (truly grayscale or archival images are fine). Blocks of the input are blanked and the network
reconstructs them, which trains the encoder and the global context module to infer content from context
before any color is involved. The result is a weights file for ``train.init_from`` (the one-channel head is
skipped automatically).
"""

import argparse
import copy
import time
from dataclasses import asdict
from pathlib import Path

import torch
import yaml
import torch.nn.functional as F
from components.dataset.crop_dataset import ResumableBatchSampler
from components.utils.checkpoint_io import save_checkpoint
from components.utils.logger import configure_logger, logger
from components.utils.train_utils import (
    autocast,
    get_device,
    resolve_amp,
    seed_everything,
    to_float,
    update_ema,
    warmup_cosine,
    weight_decay_groups,
)
from torch.utils.data import DataLoader

from experiments.grey2rgb.v1.color import normalize_l, split_batch
from experiments.grey2rgb.v1.data import build_datasets

from .config import MODEL_PRESETS, load_config, save_config
from .model import build_model


def block_mask(shape, block: int, ratio: float, generator: torch.Generator, device) -> torch.Tensor:
    b, _, h, w = shape
    if h % block or w % block:
        raise ValueError(f"image size {h}x{w} must be a multiple of pretrain.mask_block={block}")
    coarse = (torch.rand(b, 1, h // block, w // block, device=device, generator=generator) < ratio).float()
    return F.interpolate(coarse, scale_factor=block, mode="nearest")


def pretrain(cfg):
    p, t, d = cfg.pretrain, cfg.train, cfg.data
    seed_everything(t.seed, t.deterministic)
    device = get_device()
    amp = resolve_amp(device, t.amp)
    out = Path(t.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "config.yaml")

    train_set, _ = build_datasets(d, t.seed)
    model = build_model(cfg.model, out_channels=1).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(weight_decay_groups(model, t.weight_decay), lr=p.lr, betas=(0.9, 0.99))
    scaler = torch.amp.GradScaler(device.type, enabled=amp == "fp16")
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: warmup_cosine(s, p.warmup_steps, p.max_steps, t.min_lr_ratio)
    )
    sampler = ResumableBatchSampler(len(train_set), t.batch_size, t.seed, 0, p.max_steps)
    loader = DataLoader(
        train_set, batch_sampler=sampler, num_workers=t.num_workers, pin_memory=True,
        generator=torch.Generator().manual_seed(t.seed),
    )  # fmt: skip

    model.train()
    start, running = time.time(), 0.0
    for step, batch in enumerate(loader, start=1):
        l_norm = normalize_l(split_batch(to_float(batch, device), d.gray_mode)[0])
        g = torch.Generator(device=device).manual_seed(t.seed * 1_000_003 + step)
        mask = block_mask(l_norm.shape, p.mask_block, p.mask_ratio, g, device)
        with autocast(device, amp):
            pred = model(l_norm * (1 - mask))  # blanked blocks are mid-gray
        loss = ((pred.float() - l_norm).abs() * mask).sum() / mask.sum().clamp_min(1)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        update_ema(ema, model, step, t.ema_decay)
        running += loss.item()
        if step % t.log_every == 0:
            logger.info(f"pretrain {step}/{p.max_steps} masked_l1={running / t.log_every:.4f}")
            running = 0.0
        if step % t.save_every == 0 or step == p.max_steps:
            save_checkpoint(out / "last.pt", asdict(cfg), model=model.state_dict(), ema=ema.state_dict(), step=step)
    logger.info(f"Pretraining finished in {(time.time() - start) / 60:.1f} min -> {out / 'last.pt'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="experiments/grey2rgb/v2/configs/full.yaml")
    parser.add_argument("--preset", choices=MODEL_PRESETS)
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--output-dir", default="runs/grey2rgb_v2_pretrain")
    parser.add_argument("--set", nargs="*", default=[], metavar="section.key=value", dest="overrides")
    args = parser.parse_args()

    cfg = load_config(args.config, args.preset, args.overrides)
    cfg.data.train_paths = args.data
    cfg.train.output_dir = args.output_dir
    configure_logger("colorization v2 pretrain", log_dir=cfg.train.output_dir)
    logger.info("Pretraining setup:\n%s", yaml.safe_dump(asdict(cfg), sort_keys=False))
    pretrain(cfg)


if __name__ == "__main__":
    main()
