"""Runtime and memory benchmark for v1 and v2 models.

python -m experiments.grey2rgb.v2.benchmark --preset small --version v2 --batch-size 8 --size 128 --infer-sizes 256 512

Reports per model: parameters, training step time (forward + backward + optimizer), bytes of activations saved
for the backward pass (device independent), peak memory (CUDA allocator on GPU, process RSS delta on CPU: run one
model per process for a clean number), inference time and memory without gradients, and optionally a per-module
time breakdown (``--breakdown``). Random weights and random inputs: timing only, no quality information.
"""

import argparse
import json
import resource
import sys
import time

import torch
from components.utils.train_utils import autocast, get_device
from torch import nn


def build(version: str, preset: str, overrides: list[str]) -> nn.Module:
    if version == "v1":
        from experiments.grey2rgb.v1.config import load_config
        from experiments.grey2rgb.v1.model import build_model
    else:
        from .config import load_config
        from .model import build_model
    return build_model(load_config(preset=preset, overrides=overrides).model)


def saved_activation_bytes(model: nn.Module, x: torch.Tensor) -> int:
    """Bytes of tensors autograd keeps for backward (storages counted once)."""
    seen: dict[int, int] = {}

    def pack(t: torch.Tensor):
        if t.is_leaf and t.requires_grad:  # parameters are not activations
            return t
        seen[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        model(x)
    return sum(seen.values())


def rss_mb() -> float:
    # Linux reports KiB; macOS reports bytes.
    divisor = 1024**2 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor


def sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def timed(fn, device: torch.device, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    sync(device)
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    sync(device)
    return (time.perf_counter() - start) / iters * 1000


def breakdown(model: nn.Module, x: torch.Tensor, device: torch.device) -> list[tuple[str, float]]:
    """Forward time of the direct children of the top-level model (ms), via hooks."""
    totals: dict[str, float] = {}
    starts: dict[str, float] = {}
    handles = []

    def before(name):
        def hook(module, inputs):
            sync(device)
            starts[name] = time.perf_counter()

        return hook

    def after(name):
        def hook(module, inputs, output):
            sync(device)
            totals[name] = totals.get(name, 0.0) + time.perf_counter() - starts[name]

        return hook

    for name, child in model.named_children():
        handles.append(child.register_forward_pre_hook(before(name)))
        handles.append(child.register_forward_hook(after(name)))
    with torch.no_grad():
        model(x)  # warmup
        totals.clear()
        model(x)
    for h in handles:
        h.remove()
    return sorted(((n, t * 1000) for n, t in totals.items()), key=lambda kv: -kv[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=["v1", "v2"], default="v2")
    parser.add_argument("--preset", default="small")
    parser.add_argument("--set", nargs="*", default=[], dest="overrides", metavar="section.key=value")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--size", type=int, default=128, help="training crop")
    parser.add_argument("--infer-sizes", type=int, nargs="*", default=[256])
    parser.add_argument("--amp", default="off")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--breakdown", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    device = get_device()
    torch.manual_seed(0)
    baseline_rss = rss_mb()
    model = build(args.version, args.preset, args.overrides).to(device).train()
    result = {"version": args.version, "preset": args.preset, "overrides": args.overrides,
              "params_M": sum(p.numel() for p in model.parameters()) / 1e6, "device": device.type}  # fmt: skip
    x = torch.randn(args.batch_size, 1, args.size, args.size, device=device)
    if args.channels_last:
        model, x = model.to(memory_format=torch.channels_last), x.contiguous(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    with autocast(device, args.amp):
        result["saved_activations_MB"] = saved_activation_bytes(model, x) / 2**20

    def train_step():
        optimizer.zero_grad(set_to_none=True)
        with autocast(device, args.amp):
            loss = model(x).float().abs().mean()
        loss.backward()
        optimizer.step()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    result["train_step_ms"] = timed(train_step, device, 2, args.iters)
    result["train_peak_MB"] = (
        torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else rss_mb() - baseline_rss
    )

    model.eval()
    for size in args.infer_sizes:
        xi = torch.randn(1, 1, size, size, device=device)

        def infer(xi=xi):
            with torch.inference_mode(), autocast(device, args.amp):
                model(xi)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        result[f"infer_{size}_ms"] = timed(infer, device, 1, args.iters)
        if device.type == "cuda":
            result[f"infer_{size}_peak_MB"] = torch.cuda.max_memory_allocated() / 2**20
    if args.breakdown:
        xb = torch.randn(1, 1, args.infer_sizes[-1], args.infer_sizes[-1], device=device)
        result["breakdown_ms"] = {n: round(t, 1) for n, t in breakdown(model, xb, device)}
    print(json.dumps(result, indent=None if args.json else 2))


if __name__ == "__main__":
    main()
