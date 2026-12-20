"""Runtime and memory of v3 on synthetic data: one training step, or sampling.

python -m experiments.grey2rgb.v3.benchmark --scenario train --preset small --batch-size 16 --image-size 128
python -m experiments.grey2rgb.v3.benchmark --scenario sample --preset small --num-samples 4 --steps 10 \\
    --set flow.cond_dropout=0.1 flow.guidance_scale=1.5
python -m experiments.grey2rgb.v3.benchmark --matrix --preset tiny        # a fixed set of scenarios as a table

One scenario per process, so the peak memory is its own (CPU: peak resident set size of the process, which includes
the Python / torch baseline of about 0.3 GB, printed as ``setup_mb``; CUDA: ``torch.cuda.max_memory_allocated``).
Run on the GPU you will train on: a CPU run tells you the share of each part, not the real ratios.

A scenario that needs the semantic teacher uses a randomly initialized ViT-S/16 at 224 px as stand-in (same cost as
the real DINO-S at the same resolution; pass ``--teacher-size`` for another one). It is only for timing.
"""

import argparse
import json
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from components.colorization.color import normalize_l
from components.utils.train_utils import autocast, get_device
from components.vit.vit_config import ViTConfig, ViTVariant
from components.vit.vit_encoder import VitEncoder
from PIL import Image
from torch.utils.data import DataLoader

from . import trainer as trainer_module
from .config import MODEL_PRESETS, load_config
from .model import FlowColorizer

# (name, scenario, --set overrides): the configurations people actually run
MATRIX = [
    ("train plain", "train", []),
    ("train bins", "train", ['loss.kind="color_bins"']),
    (
        "train strong",
        "train",
        [
            'loss.kind="color_bins"',
            'semantic.teacher="dino"',
            "model.semantic_input=true",
            "loss.repa_weight=0.5",
            "loss.perceptual_weight=0.1",
            "loss.colorfulness_weight=0.3",
            "flow.cond_dropout=0.1",
        ],
    ),
    ("sample plain", "sample", []),
    ("sample bins", "sample", ['loss.kind="color_bins"']),
    ("sample cfg 1.5", "sample", ["flow.cond_dropout=0.1", "flow.guidance_scale=1.5"]),
    (
        "sample strong",
        "sample",
        [
            'loss.kind="color_bins"',
            'semantic.teacher="dino"',
            "model.semantic_input=true",
            "flow.cond_dropout=0.1",
            "flow.guidance_scale=1.5",
        ],
    ),
]


class SyntheticTeacher:
    """Frozen random ViT with the interface of ``SemanticTeacher`` (``dim``, ``features``)."""

    def __init__(self, device: torch.device, size: str = "S", input_size: int = 224, patch: int = 16):
        self.input_size = input_size
        config = ViTConfig.from_variant(ViTVariant[size], patch_size=patch, base_res=input_size)
        self.encoder = VitEncoder(config=config).to(device).eval().requires_grad_(False)
        self.dim = config.embed_dim

    def features(self, rgb: torch.Tensor, grad: bool = False) -> torch.Tensor:
        x = F.interpolate(rgb, size=(self.input_size,) * 2, mode="bilinear", align_corners=False, antialias=True)
        with torch.set_grad_enabled(grad and torch.is_grad_enabled()):
            tokens = self.encoder.forward_full(x)
        tokens = tokens[:, 1:] if self.encoder.add_cls_token else tokens
        side = int(tokens.shape[1] ** 0.5)
        return tokens.transpose(1, 2).reshape(len(tokens), -1, side, side).float()


def rss_mb() -> float:
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * resource.getpagesize() / 2**20


def peak_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 2**20
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # KiB on Linux


def synthetic_images(folder: Path, count: int, size: int):
    rng = np.random.default_rng(0)
    for i in range(count):
        base = rng.integers(0, 255, (size // 8, size // 8, 3), dtype=np.uint8)  # smooth-ish: not pure noise
        Image.fromarray(base).resize((size, size), Image.BILINEAR).save(folder / f"img_{i:03d}.png")


def sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def run_scenario(args) -> dict:
    if args.threads:
        torch.set_num_threads(args.threads)
    device = get_device()
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "data"
        data.mkdir()
        synthetic_images(data, max(16, args.batch_size), args.image_size + 16)
        overrides = [
            f'data.train_paths=["{data}"]', f"data.image_size={args.image_size}", f"data.resize_size={args.image_size + 16}",
            f"train.batch_size={args.batch_size}", "train.num_workers=0", "data.prefetch_threads=1",
            "data.val_fraction=0.1", "data.max_val_images=2", f'train.output_dir="{Path(tmp) / "run"}"',
            "train.max_steps=1000000", f"flow.sample_steps={args.steps}", f"flow.num_samples={args.num_samples}",
            *args.set,
        ]  # fmt: skip
        if args.amp:
            overrides.append(f'train.amp="{args.amp}"')
        cfg = load_config(preset=args.preset, overrides=overrides)
        if cfg.semantic.teacher != "none":
            trainer_module.SemanticTeacher = lambda semantic, dev: SyntheticTeacher(dev, args.teacher_size)
        trainer = trainer_module.Trainer(cfg)
        setup_mb = peak_mb(device)
        params = sum(p.numel() for p in trainer.model.parameters())
        result = {
            "scenario": args.scenario, "device": device.type, "preset": args.preset, "params_m": round(params / 1e6, 2),
            "batch": args.batch_size, "image": args.image_size, "amp": trainer.amp, "setup_mb": round(setup_mb),
        }  # fmt: skip
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        times = []
        if args.scenario == "train":
            batch = next(iter(DataLoader(trainer.train_set, batch_size=args.batch_size)))
            trainer.model.train()
            for i in range(args.warmup + args.repeat):
                sync(device)
                start = time.perf_counter()
                loss, _, _ = trainer.train_step(batch)
                loss.item()
                sync(device)
                if i >= args.warmup:
                    times.append(time.perf_counter() - start)
            result["unit"] = "s/step"
            result["images_per_s"] = round(args.batch_size / statistics.median(times), 2)
        else:
            model = FlowColorizer.from_config(trainer.ema, cfg, teacher=trainer.teacher).eval()
            l_norm = normalize_l(torch.rand(args.batch_size, 1, args.image_size, args.image_size, device=device) * 100)
            for i in range(args.warmup + args.repeat):
                sync(device)
                start = time.perf_counter()
                with torch.inference_mode(), autocast(device, trainer.amp):
                    out = model.sample(l_norm, args.num_samples, seed=i, parallel=args.parallel)
                float(out.sum())
                sync(device)
                if i >= args.warmup:
                    times.append(time.perf_counter() - start)
            result["unit"] = "s/batch"
            result["samples"] = args.num_samples
            result["steps"] = args.steps
            result["parallel"] = args.parallel
            result["checksum"] = round(float(out.double().abs().sum()), 4)  # same value = same samples
        result["median_s"] = round(statistics.median(times), 4)
        result["peak_mb"] = round(peak_mb(device))
        result["extra_mb"] = round(peak_mb(device) - (0 if device.type == "cuda" else setup_mb))
    return result


def run_matrix(args):
    rows = []
    for name, scenario, overrides in MATRIX:
        command = [
            sys.executable, "-m", "experiments.grey2rgb.v3.benchmark", "--scenario", scenario, "--preset", args.preset,
            "--batch-size", str(args.batch_size), "--image-size", str(args.image_size), "--steps", str(args.steps),
            "--num-samples", str(args.num_samples), "--parallel", str(args.parallel), "--repeat", str(args.repeat),
            "--warmup", str(args.warmup), "--teacher-size", args.teacher_size, "--set", *overrides,
        ]  # fmt: skip
        if args.threads:
            command += ["--threads", str(args.threads)]
        done = subprocess.run(command, capture_output=True, text=True, check=False)
        if done.returncode:
            rows.append(f"| {name} | failed: {done.stderr.strip().splitlines()[-1:]} |||")
            continue
        r = json.loads(done.stdout.strip().splitlines()[-1])
        rate = f"{r['images_per_s']} img/s" if "images_per_s" in r else f"{r['median_s']} s"
        rows.append(f"| {name} | {r['median_s']} | {rate} | {r['peak_mb']} | {r['extra_mb']} |")
    print("| scenario | median s | rate | peak MB | above setup MB |\n|---|---|---|---|---|")
    print("\n".join(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", choices=["train", "sample"], default="train")
    parser.add_argument("--matrix", action="store_true", help="run the fixed list of scenarios, print a table")
    parser.add_argument("--preset", choices=sorted(MODEL_PRESETS), default="tiny")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=6, help="sampler steps (sample scenario)")
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--amp", choices=["off", "bf16", "fp16"])
    parser.add_argument("--teacher-size", default="S", choices=[v.name for v in ViTVariant])
    parser.add_argument("--set", nargs="*", default=[], metavar="section.key=value")
    args = parser.parse_args()
    if args.matrix:
        run_matrix(args)
    else:
        print(json.dumps(run_scenario(args)))


if __name__ == "__main__":
    main()
