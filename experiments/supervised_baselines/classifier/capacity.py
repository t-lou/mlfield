"""Parameters and FLOPs of the classifiers, and equal-capacity pairs of a transformer and a CNN.

A comparison of architectures is only informative when the models have similar capacity. ``measure_capacity`` counts the
parameters and the forward FLOPs (2 per multiply-add, one image, ``torch.utils.flop_counter``); ``match_capacity``
solves the ``width_mult`` of a ``convnet_*`` so that it matches a reference model (typically a ``deit_*``) in
parameters or in FLOPs. Both numbers differ between the families (attention is cheap in parameters and expensive in
FLOPs at long token sequences), so the metric is a choice; ``--metric flops`` matches the compute instead.

    python -m experiments.supervised_baselines.classifier.capacity --reference deit_small --image-size 32 \
        --reference-patch-size 4 --patch-size 2 --archs convnet_tiny convnet_small
"""

import argparse
import math
from dataclasses import dataclass, replace

import torch
from experiments.supervised_baselines.classifier.classifier_model import _CONVNET, ClassifierConfig, build_classifier
from torch.utils.flop_counter import FlopCounterMode

_METRICS = ("params", "flops")


@dataclass(frozen=True)
class Capacity:
    params: int
    flops: int  # forward pass of one image

    def __getitem__(self, metric: str) -> int:
        return getattr(self, metric)


def measure_capacity(cfg: ClassifierConfig, with_flops: bool = True) -> Capacity:
    """Parameters and forward FLOPs of the model of ``cfg`` (built on the CPU; FLOPs are 0 with ``with_flops=False``)."""
    device = "meta" if cfg.arch in _CONVNET else "cpu"  # no weights are needed (the DeiT init does not build on meta)
    with torch.device(device):
        model = build_classifier(cfg, load_pretrained=False).eval()
    params = sum(p.numel() for p in model.parameters())
    if not with_flops:
        return Capacity(params, 0)
    with FlopCounterMode(display=False) as counter, torch.no_grad():
        model(torch.zeros(1, 3, cfg.image_size, cfg.image_size, device=device))
    return Capacity(params, counter.get_total_flops())


def match_capacity(
    cfg: ClassifierConfig, reference: ClassifierConfig, metric: str = "params", steps: int = 24
) -> ClassifierConfig:
    """``cfg`` (a ``convnet_*``) with the ``width_mult`` whose ``metric`` is closest to the one of ``reference``.

    The metric grows monotonically with the width, so a bisection on the log of the multiplier finds it; widths are
    rounded to multiples of 8, so the result is the closest reachable value (see ``capacity_ratio`` for the error).
    """
    if cfg.arch not in _CONVNET:
        raise ValueError(f"only {list(_CONVNET)} have a width to match, not {cfg.arch}")
    if metric not in _METRICS:
        raise ValueError(f"metric must be one of {_METRICS}")
    target = measure_capacity(reference, with_flops=metric == "flops")[metric]
    low, high = math.log(0.05), math.log(16.0)
    best, best_error = cfg, math.inf
    for _ in range(steps):
        middle = (low + high) / 2
        candidate = replace(cfg, width_mult=round(math.exp(middle), 4))
        value = measure_capacity(candidate, with_flops=metric == "flops")[metric]
        error = abs(math.log(value / target))
        if error < best_error:
            best, best_error = candidate, error
        low, high = (middle, high) if value < target else (low, middle)
    return best


def capacity_ratio(cfg: ClassifierConfig, reference: ClassifierConfig) -> dict[str, float]:
    """``cfg`` over ``reference`` for parameters and FLOPs (1.0 = equal)."""
    a, b = measure_capacity(cfg), measure_capacity(reference)
    return {"params": a.params / b.params, "flops": a.flops / b.flops}


def main():
    parser = argparse.ArgumentParser(description="Capacity table of convnet_* models matched to a reference")
    parser.add_argument("--reference", default="deit_small", help="e.g. deit_tiny / deit_small / deit_base")
    parser.add_argument("--archs", nargs="+", default=list(_CONVNET), help="convnet_* variants to size")
    parser.add_argument("--metric", choices=_METRICS, default="params")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--reference-patch-size", type=int, default=0, help="patch size of the reference (0 = default)")
    parser.add_argument("--patch-size", type=int, default=0, help="stem size of the convnets (0 = default)")
    args = parser.parse_args()

    reference = ClassifierConfig(
        arch=args.reference,
        num_classes=args.num_classes,
        image_size=args.image_size,
        patch_size=args.reference_patch_size,
    )
    ref = measure_capacity(reference)
    print(f"{'model':<24}{'width':>7}{'params M':>10}{'GFLOPs':>9}{'params x':>10}{'flops x':>9}")
    print(f"{args.reference:<24}{'':>7}{ref.params / 1e6:>10.2f}{ref.flops / 1e9:>9.3f}{1:>10.3f}{1:>9.3f}")
    for arch in args.archs:
        base = ClassifierConfig(
            arch=arch, num_classes=args.num_classes, image_size=args.image_size, patch_size=args.patch_size
        )
        cfg = match_capacity(base, reference, args.metric)
        got = measure_capacity(cfg)
        print(
            f"{arch:<24}{cfg.width_mult:>7.3f}{got.params / 1e6:>10.2f}{got.flops / 1e9:>9.3f}"
            f"{got.params / ref.params:>10.3f}{got.flops / ref.flops:>9.3f}"
        )


if __name__ == "__main__":
    main()
