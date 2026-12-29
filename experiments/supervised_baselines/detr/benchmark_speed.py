"""Time one DETR training step (forward + loss + backward) for different attention settings.

Run it on the GPU you train on, e.g.:
    python experiments/supervised_baselines/detr/benchmark_speed.py --variant s --batch-size 32 --image-size 640

It uses random images and boxes, so it needs no dataset. Compare ``standard`` with the deformable settings and
pick the cheapest one that you are happy with; `--deformable-levels 3` is the expensive one (stride-8 level).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # project root -> `components`

import argparse
import time

import torch
from components.detection.detr import (
    DeTr,
    DetrArchConfig,
    DetrVariant,
    HungarianMatcher,
    SetCriterion,
    _outputs_to_float,
    optimizer_parameters,
)


def _settings(levels: list[int], low_memory: bool, impls: list[str]):
    yield "standard", {"attention": "standard"}
    for impl in impls:
        for level in levels:
            yield (
                f"deformable levels={level} [{impl}]",
                {
                    "attention": "deformable",
                    "deformable_levels": level,
                    "deformable_impl": impl,
                },
            )
        if low_memory and impl == "torch":  # recompute only exists in the torch implementation
            yield (
                "deformable levels=3 low-memory [torch]",
                {
                    "attention": "deformable",
                    "deformable_levels": 3,
                    "low_memory": True,
                    "deformable_impl": "torch",
                },
            )


def bench(label, options, args, device):
    torch.manual_seed(0)
    arch = DetrArchConfig(variant=DetrVariant[args.variant.upper()], **options)
    model = DeTr(num_classes=args.num_classes, arch=arch).to(device).train()
    criterion = SetCriterion(args.num_classes, HungarianMatcher(), background_weight=0.1, bbox_coordinate_sum=True)
    optimizer = torch.optim.AdamW(optimizer_parameters(model, 2e-4), lr=2e-4, weight_decay=1e-4)
    images = torch.randn(args.batch_size, 3, args.image_size, args.image_size, device=device)
    targets = [
        {
            "boxes": (torch.rand(args.objects, 4, device=device) * 0.4 + 0.1),
            "labels": torch.randint(0, args.num_classes, (args.objects,), device=device),
        }
        for _ in range(args.batch_size)
    ]
    amp = device.type == "cuda" and not args.no_amp
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    for step in range(args.warmup + args.steps):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            out, _ = model(images)
        loss = criterion(_outputs_to_float(out), targets)["loss"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        if step >= args.warmup:
            times.append(time.perf_counter() - start)
    step_time = sum(times) / len(times)
    memory = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else float("nan")
    print(
        f"{label:42s} {step_time * 1000:8.0f} ms/step  {memory:6.1f} GiB peak  -> {118287 / args.batch_size * step_time / 60:6.1f} min/epoch (COCO train, GPU part only)"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", default="s")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--num-classes", type=int, default=80)
    parser.add_argument("--objects", type=int, default=7, help="Ground-truth boxes per image")
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument(
        "--impl",
        choices=("kernels", "torch", "both"),
        default="kernels",
        help="Deformable sampling to time: the hub CUDA kernel (default; fails without CUDA / the `kernels` "
        "package, no fallback), pure PyTorch, or both for a comparison",
    )
    parser.add_argument("--low-memory", action="store_true", help="Also time levels=3 with recompute (torch impl)")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} variant={args.variant} batch={args.batch_size} image={args.image_size}")
    impls = ["kernels", "torch"] if args.impl == "both" else [args.impl]
    for label, options in _settings(args.levels, args.low_memory, impls):
        bench(label, options, args, device)


if __name__ == "__main__":
    main()
