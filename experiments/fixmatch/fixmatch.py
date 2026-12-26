"""FixMatch (Sohn et al., 2020, arXiv:2001.07685): semi-supervised image classification.

One step uses ``B`` labeled images and ``mu * B`` unlabeled ones:

    l_s = CE(model(weak(x)), y)
    q   = softmax(model(weak(u)))                                  (no gradient)
    l_u = 1/(mu B) * sum [max q >= tau] CE(model(strong(u)), argmax q)
    loss = l_s + lambda_u * l_u

SGD with Nesterov momentum, learning rate ``eta * cos(7 pi k / 16 K)``, weight decay on the weights, and an
exponential moving average of the model that is the one evaluated. All training images are used as unlabeled data
(including the labeled ones, as in the paper); ``--num-labels`` of them, the same number per class, keep their label.

Data, models and checkpoints are those of ``experiments/supervised_baselines/classifier``:
``components.dataset.classifier_dataset`` reads ``<data-root>/train/<class>/*`` and ``val/`` or ``test/``, and
``classifier_model.load_classifier`` loads ``epoch_<n>.pth`` (EMA weights by default).

    python experiments/fixmatch/fixmatch.py --data-root data/cifar10 --num-labels 250
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root -> `components`

import argparse
import json
import math
import statistics
import time
from dataclasses import asdict
from functools import partial

import torch
import torch.nn.functional as F
from components.augmentation.fixmatch import CTAugment, RandAugment, weak_augment
from components.cnn.baseline_train_config import FixMatchTrainConfig
from components.dataset.classifier_dataset import (
    ImageArrays,
    InfiniteSampler,
    LabeledViews,
    UnlabeledViews,
    find_images,
    labeled_split,
    make_classifier_datasets,
)
from components.utils.checkpoint_io import load_checkpoint, save_checkpoint
from components.utils.config import parse_config_args
from components.utils.device import get_device, resolve_num_workers
from components.utils.logger import logger
from components.utils.run import setup_run
from components.utils.train_utils import build_amp, seed_everything
from components.vit.deit import deit_param_groups
from components.vit.deit_recipe import ModelEMA
from torch.utils.data import DataLoader, Dataset

from experiments.supervised_baselines.classifier.classifier import evaluate
from experiments.supervised_baselines.classifier.classifier_model import ClassifierConfig, build_classifier, preprocess
from experiments.supervised_baselines.training_utils import (
    epoch_checkpoint_path,
    latest_epoch_checkpoint,
    refuse_to_overwrite,
)

_LOG_INTERVAL_PARTS = 8  # progress lines per evaluation interval


class AveragedModel(ModelEMA):
    """The FixMatch average: parameters *and* BatchNorm statistics, with a fixed decay from the first step."""

    def __init__(self, model, decay: float):
        super().__init__(model, decay=decay, warmup=False)
        self._source, self._pairs = None, None

    @torch.no_grad()
    def update(self, model) -> None:
        self.updates += 1
        if model is not self._source:  # pair the tensors once: state_dict() per step costs time for nothing
            averaged, other = [], []
            for target, source in zip(self.module.state_dict().values(), model.state_dict().values(), strict=True):
                (averaged if target.is_floating_point() else other).append((target, source))
            self._source, self._pairs = model, ([t for t, _ in averaged], [s for _, s in averaged], other)
        targets, sources, counters = self._pairs
        torch._foreach_lerp_(targets, sources, 1.0 - self.decay)
        for target, source in counters:
            target.copy_(source)


def fixmatch_loss(logits_labeled, labels, logits_weak, logits_strong, threshold: float):
    """``(l_s, l_u, pseudo labels, mask)``; ``l_u`` averages over *all* unlabeled images, confident or not."""
    supervised = F.cross_entropy(logits_labeled, labels)
    confidence, pseudo = logits_weak.detach().softmax(dim=1).max(dim=1)
    mask = confidence >= threshold
    if len(pseudo) == 0:
        return supervised, supervised.new_zeros(()), pseudo, mask
    unsupervised = (F.cross_entropy(logits_strong, pseudo, reduction="none") * mask).mean()
    return supervised, unsupervised, pseudo, mask


def learning_rate_at(step: int, total_steps: int, base: float) -> float:
    return base * math.cos(7 * math.pi * step / (16 * total_steps))


class _Evaluation(Dataset):
    def __init__(self, images: ImageArrays):
        self.images = images

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        return torch.from_numpy(self.images[index].copy()).permute(2, 0, 1), self.images.targets[index]


def _loader(dataset, batch_size, workers, seed, start):
    common = {"num_workers": workers, "pin_memory": torch.cuda.is_available()}
    if workers > 0:
        # 2 batches per worker are enough; a batch of 448 pairs is large (25 MB at 96 px), and CTAugment's
        # learned ranges reach the workers only with the batches made after the update
        common.update({"prefetch_factor": 2, "persistent_workers": True})
    sampler = InfiniteSampler(len(dataset), seed, start=start * batch_size)
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, **common)


def _data(cfg: FixMatchTrainConfig, cta: CTAugment | None, start_step: int):
    """Labeled / unlabeled / validation loaders (uint8 images), class names and the labeled indices."""
    train_set, val_set = make_classifier_datasets(cfg.data_root)
    unlabeled = None
    if cfg.unlabeled_root:
        extra = [(path, -1) for path in find_images(cfg.unlabeled_root)]
        unlabeled = ImageArrays(train_set.samples + extra, cfg.image_size, cfg.cache_max_mb)
    if unlabeled is not None and unlabeled.pixels is not None:
        train = unlabeled.first(len(train_set.samples))  # decoded once
    else:
        train = ImageArrays(train_set.samples, cfg.image_size, cfg.cache_max_mb)
    unlabeled = train if unlabeled is None else unlabeled
    val = ImageArrays(val_set.samples, cfg.image_size, cfg.cache_max_mb)
    labeled = labeled_split(train.targets, cfg.num_labels, cfg.label_seed)
    workers = resolve_num_workers(cfg.num_workers)
    labeled_workers = 0 if workers < 2 else max(1, workers // (cfg.mu + 1))
    weak = partial(weak_augment, flip=cfg.flip, shift=cfg.translate)
    loaders = [
        _loader(
            LabeledViews(train, labeled, weak, cta, cfg.seed),
            cfg.batch_size,
            labeled_workers if cfg.mu else workers,
            cfg.seed,
            start_step,
        ),
        None,
    ]
    if cfg.mu:
        strong = cta if cta is not None else RandAugment()
        loaders[1] = _loader(
            UnlabeledViews(unlabeled, weak, strong, cfg.seed),
            cfg.mu * cfg.batch_size,
            workers - labeled_workers,
            cfg.seed + 1,
            start_step,
        )
    size = max(256, cfg.batch_size)
    if val.pixels is None:
        val_loader = DataLoader(_Evaluation(val), batch_size=size, num_workers=workers)
    else:  # views into the decoded images, no per-image work at each evaluation
        targets = torch.tensor(val.targets)
        val_loader = list(zip(val.pixels.permute(0, 3, 1, 2).split(size), targets.split(size), strict=True))
    logger.info(
        "%d labeled (%d classes), %d unlabeled, %d validation images",
        len(labeled), len(train_set.classes), len(unlabeled) if cfg.mu else 0, len(val),
    )  # fmt: skip
    return *loaders, val_loader, train_set.classes, labeled


def train(cfg: FixMatchTrainConfig) -> dict:  # noqa: C901
    """Run FixMatch and return the last evaluation: ``step``, ``top1``, ``top5`` and ``median_top1`` (last 20)."""
    save_dir = Path(cfg.output_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    if not cfg.resume:
        refuse_to_overwrite(save_dir)
    seed_everything(cfg.seed)
    device = get_device()
    latest = latest_epoch_checkpoint(save_dir) if cfg.resume else None
    state = load_checkpoint(latest[1]) if latest else None
    start_step = state["step"] if state else 0

    cta = CTAugment() if cfg.strong_augment == "cta" and cfg.mu else None
    if state and cta is not None:
        if state.get("cta_rates") is None:
            raise ValueError(f"{latest[1]} has no CTAugment state: it was not trained with --strong-augment cta")
        cta.rates.copy_(state["cta_rates"])
    labeled_loader, unlabeled_loader, val_loader, classes, labeled = _data(cfg, cta, start_step)

    model_cfg = ClassifierConfig(arch=cfg.arch, num_classes=len(classes), image_size=cfg.image_size)
    model = build_classifier(model_cfg).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.SGD(
        deit_param_groups(model, cfg.weight_decay),  # no decay on biases and normalization
        lr=cfg.learning_rate,
        momentum=cfg.momentum,
        nesterov=cfg.nesterov and cfg.momentum > 0,
        fused=device.type == "cuda",
    )
    ema = AveragedModel(model, cfg.ema_decay)
    amp_context, scaler = build_amp(device, cfg.amp, cfg.amp_dtype)
    history = []
    if state:
        if state["config"] != asdict(model_cfg) or state["labeled"] != labeled:
            raise ValueError(f"{latest[1]} was trained with another model or another labeled split")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        ema.load_state_dict(state["ema"])
        if scaler is not None and state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        history = list(state["history"])
        if state["total_steps"] != cfg.steps:
            logger.warning("--steps changed from %d to %d: so does the learning rate", state["total_steps"], cfg.steps)
        logger.info("Resumed from %s (step %d)", latest[1], start_step)
        state = None  # the loaded copies of the weights are not needed any more
    parameters = sum(p.numel() for p in model.parameters())
    logger.info("%s: %.2fM parameters on %s", cfg.arch, parameters / 1e6, device)
    if start_step >= cfg.steps:
        logger.info("Nothing to do: %d of %d steps are done", start_step, cfg.steps)
        return history[-1] if history else {}

    labeled_batches = iter(labeled_loader)
    unlabeled_batches = iter(unlabeled_loader) if unlabeled_loader is not None else None
    log_every = max(1, cfg.eval_interval // _LOG_INTERVAL_PARTS)
    # summed on the device and read only when logged: no synchronization per step
    totals, steps_done, started = torch.zeros(5, device=device), 0, time.time()
    model.train()
    pending = None  # CTAugment: probe results of the previous step, not yet applied

    for step in range(start_step, cfg.steps):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate_at(step, cfg.steps, cfg.learning_rate)
        batch = next(labeled_batches)
        images, labels = batch[0], batch[1].to(device, non_blocking=True)
        probes, policies = (batch[2], batch[3]) if cta is not None else (None, None)
        views = [images]
        truth = None
        if unlabeled_batches is not None:
            weak, strong, truth = next(unlabeled_batches)
            views += [weak, strong]
        # one forward pass for all views: BatchNorm sees labeled and unlabeled, weak and strong images together.
        # Each part is moved while it is still in pinned memory, and joined on the device.
        inputs = torch.cat([view.to(device, non_blocking=True) for view in views])
        inputs = preprocess(inputs).contiguous(memory_format=torch.channels_last)
        with amp_context:
            logits = model(inputs)
        logits = logits.float()
        count = len(labels)
        logits_weak, logits_strong = logits[count:].chunk(2) if truth is not None else (logits[:0], logits[:0])
        supervised, unsupervised, pseudo, mask = fixmatch_loss(
            logits[:count], labels, logits_weak, logits_strong, cfg.threshold
        )
        loss = supervised + cfg.lambda_u * unsupervised

        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        ema.update(model)

        if cta is not None:  # measure the probe policies with the averaged model
            with torch.inference_mode(), amp_context:
                probe_logits = ema.module(preprocess(probes.to(device, non_blocking=True)))
            probabilities = probe_logits.float().softmax(dim=1)
            closeness = 1 - 0.5 * (probabilities - F.one_hot(labels, len(classes))).abs().sum(dim=1)
            # applied one step later: reading this step's result now would wait for the device to finish it
            if pending is not None:
                cta.update(*pending)
            pending = (policies, closeness)

        with torch.no_grad():
            if truth is not None:
                truth = truth.to(device, non_blocking=True)
                correct = (mask & (pseudo == truth)).sum()
                known = (mask & (truth >= 0)).sum()
                totals += torch.stack([supervised, unsupervised, mask.float().mean(), correct, known])
            else:
                totals[0] += supervised
        steps_done += 1

        done = step + 1
        evaluate_now = done % cfg.eval_interval == 0 or done == cfg.steps
        if done % log_every == 0 or evaluate_now:
            l_s, l_u, masked, correct, known = totals.tolist()
            if not math.isfinite(l_s + l_u):
                raise FloatingPointError(f"non-finite loss before step {done}")
            logger.info(
                "step %d/%d l_s %.4f l_u %.4f above threshold %.3f pseudo-label accuracy %s lr %.5f (%.1f steps/s)",
                done,
                cfg.steps,
                l_s / steps_done,
                l_u / steps_done,
                masked / steps_done,
                f"{correct / known:.3f}" if known else "-",
                optimizer.param_groups[0]["lr"],
                steps_done / max(1e-9, time.time() - started),
            )
            record = {"l_s": l_s / steps_done, "l_u": l_u / steps_done, "mask_rate": masked / steps_done}
            record["pseudo_accuracy"] = correct / known if known else None
            totals.zero_()
            steps_done, started = 0, time.time()

        if evaluate_now:
            if pending is not None:  # the checkpoint holds every measurement, so a resumed run continues the same way
                cta.update(*pending)
                pending = None
            with amp_context:
                metrics = evaluate(ema.module, val_loader, device)
            median = statistics.median([*(h["top1"] for h in history[-19:]), metrics["top1"]])
            history.append({"step": done, **metrics, "median_top1": median, **record})
            logger.info(
                "step %d: EMA top1 %.4f top5 %.4f, median top1 of the last %d evaluations %.4f",
                done, metrics["top1"], metrics["top5"], min(20, len(history)), median,
            )  # fmt: skip
            with (save_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(history[-1]) + "\n")
            number = len(history)  # grows across resumes, also if --eval-interval changed
            save_checkpoint(
                epoch_checkpoint_path(save_dir, number),
                asdict(model_cfg),
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                ema=ema.state_dict(),
                scaler=scaler.state_dict() if scaler is not None else None,
                cta_rates=cta.rates.clone() if cta is not None else None,
                step=done,
                total_steps=cfg.steps,
                history=history,
                labeled=labeled,
                classes=classes,
            )
            _prune(save_dir, number, cfg.keep_checkpoints)
            started = time.time()  # evaluation is not part of the training speed
    return history[-1]


def _prune(save_dir: Path, newest: int, keep: int) -> None:
    for path in save_dir.glob("epoch_*.pth"):
        number = path.stem.removeprefix("epoch_")
        if number.isdigit() and int(number) <= newest - keep:
            path.unlink()


def main():
    cfg = parse_args()
    setup_run("fixmatch", cfg.output_dir, cfg)
    train(cfg)


def parse_args() -> FixMatchTrainConfig:
    parser = argparse.ArgumentParser(description="FixMatch semi-supervised image classification")
    help_text = {
        "data_root": "Dataset root containing train/ and val/ or test/ class folders (may be nested)",
        "unlabeled_root": "Extra unlabeled images (any folder), added to the training images",
        "arch": "wrn_28_2 / wrn_28_8 / wrn_37_2 (paper), or any classifier.py arch",
        "num_labels": "Labeled images in total, the same number per class",
        "label_seed": "Selects the labeled images",
        "batch_size": "Labeled images per step (B)",
        "mu": "Unlabeled per labeled image; 0 = supervised baseline",
        "steps": "Training steps (K)",
        "eval_interval": "Steps between evaluations and checkpoints",
        "threshold": "Confidence needed for a pseudo label (tau)",
        "strong_augment": "ra (RandAugment) or cta (CTAugment), followed by Cutout",
        "flip": "Horizontal flips (--no-flip for SVHN)",
        "resume": "Continue from the newest checkpoint in --output-dir",
    }
    cfg = parse_config_args(
        parser, FixMatchTrainConfig, "experiments/fixmatch/default_fixmatch.yaml", help_text=help_text
    )
    cfg.__post_init__()  # flags are set after construction: validate again
    return cfg


if __name__ == "__main__":
    main()
