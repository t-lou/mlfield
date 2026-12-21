"""Supervised image classification on a folder dataset (``classifier_model.py`` has the networks).

A baseline next to ``yolo``, ``detr`` and ``fast_rcnn`` in this experiment, and the supervised starting point for
teacher-student classification: ``classifier_model.load_classifier`` turns a checkpoint into a teacher.

Data layout (``torchvision.datasets.ImageFolder``): ``<data-root>/train/<class>/*.jpg`` and either
``<data-root>/val/<class>/*.jpg`` or ``<data-root>/test/<class>/*.jpg``. Nested roots such as the Kaggle CIFAR
datasets under ``versions/<n>/...`` are discovered automatically; both splits must have the same classes.

Loading: when all images of a split have the same size and fit in ``--cache-max-mb`` (CIFAR, small crops), they are
decoded once into one uint8 tensor, kept on the GPU if there is room, and cropped / flipped / resized in batches on
the device (``components.dataset.cached_image_batches``): no per-epoch decoding, no worker processes. Larger or mixed
size datasets use ``DataLoader`` workers with PIL transforms (``--cache off`` forces that).

Recipe: AdamW (or SGD) with linear warm-up and cosine decay per step, no weight decay on biases / norms / tokens,
label smoothing, optional Mixup / CutMix (``components.vit.deit_recipe``), optional weight EMA that is evaluated
instead of the raw weights.

    python -m experiments.supervised_baselines.classifier.classifier --data-root data/imagenet --arch resnet50
"""

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from components.dataset.cached_image_batches import CachedImageBatches, cache_uint8_images
from components.dataset.classifier_dataset import make_classifier_datasets
from components.utils.checkpoint_io import load_checkpoint, save_checkpoint
from components.utils.config import parse_args_with_yaml
from components.utils.device import get_device, resolve_num_workers
from components.utils.logger import logger
from components.utils.run import setup_run
from components.utils.train_utils import build_amp, seed_everything, warmup_cosine
from components.vit.deit import deit_param_groups, soft_target_cross_entropy
from components.vit.deit_recipe import MixupCutmix, ModelEMA
from experiments.supervised_baselines.classifier.capacity import capacity_ratio, match_capacity, measure_capacity
from experiments.supervised_baselines.classifier.classifier_model import (
    ClassifierConfig,
    build_classifier,
    preprocess,
)
from experiments.supervised_baselines.training_utils import (
    epoch_checkpoint_path,
    latest_epoch_checkpoint,
    refuse_to_overwrite,
)
from torch.utils.data import DataLoader
from torchvision.transforms import v2

_CPU_CACHE_MAX_IMAGE_SIZE = 64
_FINITE_CHECK_INTERVAL = 50  # steps between the (synchronizing) checks for a diverged loss


def _cached_loaders(train_dataset, val_dataset, batch_size, seed, image_size, device, max_mb):
    """(train, val) ``CachedImageBatches``, or ``(None, reason)`` if the datasets do not qualify."""
    budget = max_mb * 2**20
    train, reason = cache_uint8_images(train_dataset.samples, budget)
    if train is None:
        return None, f"train split: {reason}"
    val, reason = cache_uint8_images(val_dataset.samples, budget - train[0].numel())
    if val is None:
        return None, f"validation split: {reason}"
    keep_on_device = False
    if device.type == "cuda":  # the whole dataset on the GPU if it takes at most a quarter of the free memory
        keep_on_device = train[0].numel() + val[0].numel() <= torch.cuda.mem_get_info(device)[0] // 4
    common = {"batch_size": batch_size, "image_size": image_size, "device": device, "keep_on_device": keep_on_device}
    logger.info(
        "Cached %d + %d images (%.0f MB) as uint8 tensors on the %s",
        len(train[1]),
        len(val[1]),
        (train[0].numel() + val[0].numel()) / 2**20,
        "GPU" if keep_on_device else "host",
    )
    return (
        CachedImageBatches(*train, train=True, seed=seed, **common),
        CachedImageBatches(*val, train=False, **common),
    ), ""


def _create_loaders(data_root, batch_size, num_workers, seed, image_size, device=None, cache="auto", cache_max_mb=4096):
    """Train / val loaders over uint8 images (normalized on the device by ``preprocess``) and the class names.

    ``cache``: ``auto`` decodes small equal-size datasets once and augments on ``device`` (see the module docstring; on a CPU
    only for images up to 64 px),
    ``off`` always uses ``DataLoader`` workers, ``on`` raises if the dataset does not qualify.
    """
    train_transform = v2.Compose(
        [
            v2.RandomResizedCrop(image_size, scale=(0.25, 1.0), antialias=True),
            v2.RandomHorizontalFlip(),
            v2.PILToTensor(),
        ]
    )
    val_transform = v2.Compose(
        [v2.Resize(int(image_size / 0.875), antialias=True), v2.CenterCrop(image_size), v2.PILToTensor()]
    )
    train_dataset, val_dataset = make_classifier_datasets(data_root, train_transform, val_transform)
    device = device or torch.device("cpu")
    # on a CPU the batched augmentation of large outputs is slower than worker processes (but the model is slower
    # still): ``auto`` only caches there when the images are small
    if cache == "on" or (cache == "auto" and (device.type != "cpu" or image_size <= _CPU_CACHE_MAX_IMAGE_SIZE)):
        loaders, reason = _cached_loaders(
            train_dataset, val_dataset, batch_size, seed, image_size, device, cache_max_mb
        )
        if loaders is not None:
            return *loaders, train_dataset.classes
        if cache == "on":
            raise ValueError(f"--cache on, but the dataset cannot be cached: {reason}")
        logger.info("Not caching (%s): using DataLoader workers", reason)

    workers = resolve_num_workers(num_workers)
    common = {"batch_size": batch_size, "pin_memory": torch.cuda.is_available()}
    if workers > 0:
        common.update({"num_workers": workers, "prefetch_factor": 4})
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(seed),
        persistent_workers=workers > 0,
        **common,
    )
    # evaluation runs once per epoch: workers started for it need not stay (and hold memory) in between
    return train_loader, DataLoader(val_dataset, shuffle=False, **common), train_dataset.classes


@torch.inference_mode()
def evaluate(model, loader, device, max_batches: int = -1) -> dict[str, float]:
    """Top-1 / top-5 accuracy (fractions) over ``loader`` (top-5 is top-k with k = min(5, number of classes))."""
    model.eval()
    correct1 = correct5 = total = 0
    for step, (images, labels) in enumerate(loader):
        if 0 <= max_batches <= step:
            break
        logits = model(preprocess(images.to(device, non_blocking=True)))
        labels = labels.to(device)
        top = logits.topk(min(5, logits.shape[1]), dim=1).indices
        hits = top == labels[:, None]
        correct1 += int(hits[:, 0].sum())
        correct5 += int(hits.any(dim=1).sum())
        total += len(labels)
    return {"top1": correct1 / max(1, total), "top5": correct5 / max(1, total)}


def _build_optimizer(model, name: str, learning_rate: float, weight_decay: float):
    groups = deit_param_groups(model, weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(groups, lr=learning_rate)
    return torch.optim.SGD(groups, lr=learning_rate, momentum=0.9, nesterov=True)


def train(  # noqa: C901
    data_root: str,
    save_dir: str,
    arch: str = "resnet50",
    pretrained: bool = False,
    image_size: int = 224,
    epochs: int = 100,
    batch_size: int = 128,
    optimizer_name: str = "adamw",
    learning_rate: float | None = None,
    weight_decay: float | None = None,
    warmup_epochs: int = 5,
    label_smoothing: float = 0.1,
    mixup_cutmix: bool = False,
    ema_decay: float = 0.0,
    grad_clip: float = 0.0,
    use_amp: bool = True,
    amp_dtype: str = "bfloat16",
    max_steps: int = -1,
    num_workers: int | None = None,
    seed: int = 42,
    resume: bool = False,
    cache: str = "auto",
    cache_max_mb: int = 4096,
    patch_size: int = 0,
    width_mult: float = 1.0,
    match_capacity_of: str = "",
    match_metric: str = "params",
    reference_patch_size: int = 0,
) -> None:
    """Train and save ``epoch_<n>.pth`` after every epoch; ``num_classes`` comes from the train folders.

    ``learning_rate`` / ``weight_decay`` default per optimizer, with the learning rate scaled linearly with the batch
    size: AdamW 1e-3 per 1024 images and 0.05 (the DeiT recipe), SGD 0.1 per 256 images and 5e-5.

    Transformer versus CNN: ``arch`` ``deit_*`` or ``convnet_*``, both with the stem / patch size ``patch_size``.
    ``match_capacity_of="deit_small"`` (with a ``convnet_*`` arch) sizes the CNN to the parameters (or, with
    ``match_metric="flops"``, the forward FLOPs) of that model, built with ``reference_patch_size``; ``width_mult``
    sets the width by hand instead.
    """
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    if not resume:
        refuse_to_overwrite(save_path)
    seed_everything(seed)
    device = get_device()
    if optimizer_name == "adamw":
        learning_rate = 1e-3 * batch_size / 1024 if learning_rate is None else learning_rate
        weight_decay = 0.05 if weight_decay is None else weight_decay
    else:
        learning_rate = 0.1 * batch_size / 256 if learning_rate is None else learning_rate
        weight_decay = 5e-5 if weight_decay is None else weight_decay
    latest = latest_epoch_checkpoint(save_path) if resume else None
    # a resumed run must not replay the shuffling (and augmentation randomness) of the epochs it already did
    train_loader, val_loader, classes = _create_loaders(
        data_root, batch_size, num_workers, seed + (latest[0] if latest else 0), image_size, device, cache, cache_max_mb
    )
    if len(train_loader) == 0:
        raise ValueError(f"fewer training images than one batch of {batch_size}")
    cfg = ClassifierConfig(
        arch=arch,
        num_classes=len(classes),
        pretrained=pretrained,
        image_size=image_size,
        patch_size=patch_size,
        width_mult=width_mult,
    )
    if match_capacity_of:
        reference = ClassifierConfig(
            arch=match_capacity_of, num_classes=len(classes), image_size=image_size, patch_size=reference_patch_size
        )
        cfg = match_capacity(cfg, reference, match_metric)
        ratio = capacity_ratio(cfg, reference)
        logger.info(
            "%s sized to %s: width_mult %.4f, %.3fx parameters, %.3fx FLOPs",
            arch, match_capacity_of, cfg.width_mult, ratio["params"], ratio["flops"],
        )  # fmt: skip
    model = build_classifier(cfg).to(device)
    if device.type == "cuda":  # faster convolutions under AMP; a no-op for the 4D handling of ViTs
        model = model.to(memory_format=torch.channels_last)
    optimizer = _build_optimizer(model, optimizer_name, learning_rate, weight_decay)
    ema = None  # created after a resume loaded the weights: the average starts from them, not from the random init
    mixer = MixupCutmix(cfg.num_classes, label_smoothing=label_smoothing) if mixup_cutmix else None
    amp_context, scaler = build_amp(device, use_amp, amp_dtype)
    capacity = measure_capacity(cfg)
    logger.info("%s: %.2fM parameters, %.3f GFLOPs per image", cfg.arch, capacity.params / 1e6, capacity.flops / 1e9)

    steps_per_epoch = len(train_loader) if max_steps < 0 else min(max_steps, len(train_loader))
    total_steps = epochs * steps_per_epoch
    start_epoch = 0
    if latest is not None:
        start_epoch, path = latest
        state = load_checkpoint(path)
        if asdict(ClassifierConfig(**state["config"])) != asdict(cfg):  # older checkpoints lack the newer fields
            raise ValueError(f"{path} was trained with a different model config: {state['config']}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        logger.info("Resumed from %s (epoch %d)", path, start_epoch)
    if ema_decay > 0:
        ema = ModelEMA(model, decay=ema_decay)
        if latest is not None and "ema" in state:
            ema.load_state_dict(state["ema"])

    for epoch in range(start_epoch, epochs):
        model.train()
        started, running, steps_done = time.time(), torch.zeros((), device=device), 0
        for step, (images, labels) in enumerate(train_loader):
            if step >= steps_per_epoch:
                break
            global_step = epoch * steps_per_epoch + step
            scale = warmup_cosine(global_step, warmup_epochs * steps_per_epoch, total_steps, min_ratio=0.01)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate * scale

            images = preprocess(images.to(device, non_blocking=True)).contiguous(memory_format=torch.channels_last)
            labels = labels.to(device, non_blocking=True)
            if mixer is not None:
                images, targets = mixer(images, labels)
            with amp_context:
                logits = model(images)
            if mixer is not None:
                loss = soft_target_cross_entropy(logits, targets)
            else:
                loss = F.cross_entropy(logits.float(), labels, label_smoothing=label_smoothing)

            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            if ema is not None:
                ema.update(model)
            running += loss.detach()  # no per-step host sync: the GPU keeps running ahead of the Python loop
            steps_done += 1
            if steps_done % _FINITE_CHECK_INTERVAL == 0 and not torch.isfinite(running):
                raise FloatingPointError(f"non-finite loss before step {global_step + 1}")

        if not torch.isfinite(running):
            raise FloatingPointError(f"non-finite loss in epoch {epoch + 1}")
        mean_loss = running.item() / max(1, steps_done)
        metrics = evaluate(ema.module if ema is not None else model, val_loader, device, max_batches=max_steps)
        logger.info(
            "epoch %d/%d loss %.4f val top1 %.4f top5 %.4f (%.0fs)",
            epoch + 1,
            epochs,
            mean_loss,
            metrics["top1"],
            metrics["top5"],
            time.time() - started,
        )
        extra = {"ema": ema.state_dict()} if ema is not None else {}
        save_checkpoint(
            epoch_checkpoint_path(save_path, epoch + 1),
            asdict(cfg),
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            epoch=epoch + 1,
            train_loss=mean_loss,
            val_top1=metrics["top1"],
            val_top5=metrics["top5"],
            classes=classes,
            **extra,
        )


def main():
    parser = argparse.ArgumentParser(description="Supervised image classification on a class-folder dataset")
    parser.add_argument(
        "--data-root",
        type=str,
        required=True,
        help="Dataset root containing train/ and val/ or test/ class folders (may be nested)",
    )
    parser.add_argument("--save-dir", type=str, default="classifier_checkpoints")
    parser.add_argument(
        "--arch",
        type=str,
        default="resnet50",
        help="torchvision model name, transformer deit_tiny/small/base or CNN convnet_tiny/small/base",
    )
    parser.add_argument(
        "--patch-size", type=int, default=0, help="stem / patch size of deit_* and convnet_* (0 = default)"
    )
    parser.add_argument("--width-mult", type=float, default=1.0, help="channel multiplier of convnet_*")
    parser.add_argument(
        "--match-capacity-of",
        type=str,
        default="",
        help="size a convnet_* arch like this model (e.g. deit_small), see capacity.py",
    )
    parser.add_argument("--match-metric", type=str, default="params", choices=["params", "flops"])
    parser.add_argument(
        "--reference-patch-size", type=int, default=0, help="patch size of the --match-capacity-of model (0 = default)"
    )
    parser.add_argument("--pretrained", action="store_true", help="torchvision ImageNet weights (not for DeiT)")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "sgd"])
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Peak LR (default: AdamW 1e-3 / SGD 0.1 per 1024 / 256 images)",
    )
    parser.add_argument("--weight-decay", type=float, default=None, help="Default: AdamW 0.05, SGD 5e-5")
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--mixup-cutmix", action="store_true", help="DeiT-style Mixup / CutMix with soft targets")
    parser.add_argument("--ema-decay", type=float, default=0.0, help="Weight EMA used for validation (0 = off)")
    parser.add_argument("--grad-clip", type=float, default=0.0, help="Max gradient norm (0 = no clipping)")
    parser.add_argument("--disable-amp", action="store_true", help="Disable mixed precision on CUDA")
    parser.add_argument("--amp-dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"])
    parser.add_argument("--max-steps", type=int, default=-1, help="Steps (and val batches) per epoch, -1 = all")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--cache",
        type=str,
        default="auto",
        choices=["auto", "on", "off"],
        help="Decode small equal-size datasets (CIFAR) once and augment on the device; off = DataLoader workers",
    )
    parser.add_argument("--cache-max-mb", type=int, default=4096, help="Pixel budget of --cache (train + val)")
    parser.add_argument("--resume", action="store_true", help="Continue from the newest epoch checkpoint in --save-dir")

    args = parse_args_with_yaml(parser)
    setup_run("classifier", args.save_dir, args=args)
    train(
        data_root=args.data_root,
        save_dir=args.save_dir,
        arch=args.arch,
        pretrained=args.pretrained,
        image_size=args.image_size,
        patch_size=args.patch_size,
        width_mult=args.width_mult,
        match_capacity_of=args.match_capacity_of,
        match_metric=args.match_metric,
        reference_patch_size=args.reference_patch_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        optimizer_name=args.optimizer,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        label_smoothing=args.label_smoothing,
        mixup_cutmix=args.mixup_cutmix,
        ema_decay=args.ema_decay,
        grad_clip=args.grad_clip,
        use_amp=not args.disable_amp,
        amp_dtype=args.amp_dtype,
        max_steps=args.max_steps,
        num_workers=args.num_workers,
        seed=args.seed,
        resume=args.resume,
        cache=args.cache,
        cache_max_mb=args.cache_max_mb,
    )


if __name__ == "__main__":
    main()
