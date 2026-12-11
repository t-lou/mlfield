"""Entry point. Only the two dataset builders are still open.

python experiments/semi-detr/train.py --total-iters 120000 --burn-in-iters 30000 --detr-variant S
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root -> `components`

import argparse
from dataclasses import fields

from components.semi_detr.detr_adapter import DeTrAdapter
from components.semi_detr.semi_detr import SemiDETR
from components.semi_detr.semi_detr_data import LabeledDataset, UnlabeledDataset
from components.semi_detr.semi_detr_defs import SemiDETRConfig
from components.semi_detr.semi_detr_transform import SemiTransform
from semi_detr_trainer import SemiDETRTrainer
from torch.utils.data import Dataset


def build_detr(cfg: SemiDETRConfig) -> DeTrAdapter:
    return DeTrAdapter.from_variant(cfg.detr_variant, cfg.num_classes, cfg.gradient_checkpointing)


def build_labeled_base(cfg: SemiDETRConfig) -> Dataset:
    raise NotImplementedError(
        "TODO: base[i] -> (image CHW float [0,1] resized to a fixed square size, "
        "{'boxes': cxcywh normalized [N,4], 'labels': long [N]})"
    )


def build_unlabeled_base(cfg: SemiDETRConfig) -> Dataset:
    raise NotImplementedError("TODO: base[i] -> image CHW float [0,1], same fixed size (or (image, _))")


def parse_args() -> SemiDETRConfig:
    p = argparse.ArgumentParser()
    for f in fields(SemiDETRConfig):
        flag = "--" + f.name.replace("_", "-")
        if f.type == "bool":
            p.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=f.default)
        else:
            t = {"int": int, "float": float, "str": str}.get(str(f.type).split(" | ")[0], str)
            p.add_argument(flag, type=t, default=f.default)
    return SemiDETRConfig(**vars(p.parse_args()))


def main() -> None:
    cfg = parse_args()
    tf = SemiTransform()
    model = SemiDETR(build_detr(cfg), cfg)
    trainer = SemiDETRTrainer(
        model,
        cfg,
        LabeledDataset(build_labeled_base(cfg), tf),
        UnlabeledDataset(build_unlabeled_base(cfg), tf, two_strong_views=cfg.cqc_enabled),
    )
    trainer.train()


if __name__ == "__main__":
    main()
