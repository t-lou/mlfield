"""Detector, dataset and evaluator construction for DETR teacher-student training."""

from __future__ import annotations

import torch
from torch.utils.data import Dataset, Subset
from torchvision.transforms import Compose, PILToTensor, Resize

from components.dataset.coco_like_detection_dataset import COCOLikeDetectionDataset, Mode
from components.dataset.image_only_dataset import ImageOnlyFolderDataset
from components.semi_detr.detr_adapter import DeTrAdapter
from components.semi_detr.evaluation import COCOEvaluator
from components.semi_detr.semi_detr_defs import SemiDETRConfig
from components.semi_detr.split import split_indices


def configure_detr_loss(detector: DeTrAdapter, recipe: str) -> DeTrAdapter:
    if recipe not in ("legacy", "improved"):
        raise ValueError("detr_loss_recipe must be 'legacy' or 'improved'")
    if recipe == "improved":
        detector.criterion_impl.background_weight = 0.1
        detector.criterion_impl.bbox_coordinate_sum = True
    return detector


def build_detr(cfg: SemiDETRConfig) -> DeTrAdapter:
    return configure_detr_loss(DeTrAdapter.from_config(cfg), cfg.detr_loss_recipe)


class COCOLabeledBase(Dataset):
    def __init__(self, cfg: SemiDETRConfig):
        self.image_size = cfg.image_size
        self.exclude_crowd = cfg.exclude_crowd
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
        boxes = target["boxes"]
        labels = target["labels"]
        if self.exclude_crowd:
            keep = target["iscrowd"] == 0
            boxes, labels = boxes[keep], labels[keep]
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
        return image, {"boxes": boxes, "labels": labels}


def build_labeled_base(cfg: SemiDETRConfig) -> Dataset:
    return COCOLabeledBase(cfg)


def build_unlabeled_base(cfg: SemiDETRConfig) -> Dataset:
    if not cfg.unlabeled_root:
        raise ValueError("unlabeled_root must be set for an external unlabeled dataset")
    image_transform = Compose([Resize((cfg.image_size, cfg.image_size)), PILToTensor()])
    dataset = ImageOnlyFolderDataset([cfg.unlabeled_root], transform=image_transform)
    if len(dataset) == 0:
        raise ValueError(f"No images found under unlabeled_root={cfg.unlabeled_root!r}")
    return dataset


class _COCOImageOnlyBase(Dataset):
    def __init__(self, dataset: COCOLikeDetectionDataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, _, _ = self.dataset.load_image(index)
        return image


def build_datasets(cfg: SemiDETRConfig) -> tuple[Dataset, Dataset | None]:
    labeled = COCOLabeledBase(cfg)
    if cfg.unlabeled_root:
        return labeled, build_unlabeled_base(cfg)
    if not 0 < cfg.labeled_ratio <= 1:
        raise ValueError("labeled_ratio must be greater than 0 and at most 1")
    if cfg.labeled_ratio == 1:
        return labeled, None
    labeled_indices, unlabeled_indices = split_indices(len(labeled), cfg.labeled_ratio, cfg.split_seed)
    return (
        Subset(labeled, labeled_indices),
        Subset(_COCOImageOnlyBase(labeled.dataset), unlabeled_indices),
    )


def build_evaluator(cfg: SemiDETRConfig, labeled_base: Dataset) -> COCOEvaluator:
    base = labeled_base.dataset if isinstance(labeled_base, Subset) else labeled_base
    if not isinstance(base, COCOLabeledBase):
        raise TypeError("Expected a COCO labeled dataset to construct the evaluator")
    return COCOEvaluator(cfg, base.dataset.category_ids)
