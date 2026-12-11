"""Train using COCO-format labeled data and an unlabeled folder of images.

python experiments/semi_detr/train.py --data-root ./data/coco --unlabeled-root ./data/unlabeled
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root -> `components`

import argparse
from dataclasses import fields

import torch
from components.dataset.coco_like_detection_dataset import COCOLikeDetectionDataset, Mode
from components.dataset.image_only_dataset import ImageOnlyFolderDataset
from components.semi_detr.detr_adapter import DeTrAdapter
from components.semi_detr.semi_detr import SemiDETR
from components.semi_detr.semi_detr_data import LabeledDataset, UnlabeledDataset
from components.semi_detr.semi_detr_defs import SemiDETRConfig
from components.semi_detr.semi_detr_transform import SemiTransform
from experiments.semi_detr.semi_detr_trainer import SemiDETRTrainer
from torch.utils.data import Dataset
from torchvision.transforms import Compose, Resize, ToTensor


def build_detr(cfg: SemiDETRConfig) -> DeTrAdapter:
    return DeTrAdapter.from_variant(cfg.detr_variant, cfg.num_classes, cfg.gradient_checkpointing)


class _COCOLabeledBase(Dataset):
    def __init__(self, cfg: SemiDETRConfig):
        self.image_size = cfg.image_size
        self.dataset = COCOLikeDetectionDataset(
            cfg.data_root,
            split=cfg.labeled_split,
            image_size=cfg.image_size,
            mode=Mode.DETR,
            return_uint8=True,
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, target, _ = self.dataset[index]
        image = image.to(dtype=torch.float32).div_(255)
        boxes = target["boxes"]
        x, y, width, height = boxes.unbind(-1)
        boxes = torch.stack(
            (
                (x + width / 2) / self.image_size,
                (y + height / 2) / self.image_size,
                width / self.image_size,
                height / self.image_size,
            ),
            dim=-1,
        )
        return image, {"boxes": boxes, "labels": target["labels"]}


def build_labeled_base(cfg: SemiDETRConfig) -> Dataset:
    return _COCOLabeledBase(cfg)


def build_unlabeled_base(cfg: SemiDETRConfig) -> Dataset:
    image_transform = Compose([Resize((cfg.image_size, cfg.image_size)), ToTensor()])
    dataset = ImageOnlyFolderDataset([cfg.unlabeled_root], transform=image_transform)
    if len(dataset) == 0:
        raise ValueError(f"No images found under unlabeled_root={cfg.unlabeled_root!r}")
    return dataset


def parse_args() -> SemiDETRConfig:
    p = argparse.ArgumentParser(description="Train Semi-DETR using COCO labeled data and an unlabeled image folder.")
    for f in fields(SemiDETRConfig):
        flag = "--" + f.name.replace("_", "-")
        if f.type == "bool":
            p.add_argument(flag, type=_parse_bool, default=f.default)
        else:
            t = {"int": int, "float": float, "str": str}.get(str(f.type).split(" | ")[0], str)
            p.add_argument(flag, type=t, default=f.default)
    return SemiDETRConfig(**vars(p.parse_args()))


def _parse_bool(value: str) -> bool:
    if value.lower() in ("1", "true", "yes"):
        return True
    if value.lower() in ("0", "false", "no"):
        return False
    raise argparse.ArgumentTypeError(f"expected true/false, got {value!r}")


def main() -> None:
    cfg = parse_args()
    if cfg.image_size < 1:
        raise ValueError("image_size must be positive")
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
