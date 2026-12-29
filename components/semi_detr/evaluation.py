"""COCO bounding-box evaluation for the Semi-DETR detector adapter."""

from __future__ import annotations

import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader

from components.dataset.coco_like_detection_dataset import COCOLikeDetectionDataset, Mode
from components.semi_detr.semi_detr_defs import DETRAdapter, SemiDETRConfig


def _collate(batch):
    images, _, image_ids = zip(*batch)
    return torch.stack(images), image_ids


class COCOEvaluator:
    def __init__(self, cfg: SemiDETRConfig, train_category_ids: list[int]):
        if cfg.labeled_split == "val":
            raise ValueError("The validation split must be separate from the labeled training split")
        if cfg.num_classes != len(train_category_ids):
            raise ValueError("num_classes must equal the number of COCO training categories for evaluation")
        self.dataset = COCOLikeDetectionDataset(cfg.data_root, split="val", image_size=cfg.image_size, mode=Mode.DETR)
        if not len(self.dataset):
            raise ValueError("COCO validation split is empty")
        if self.dataset.category_ids != train_category_ids:
            raise ValueError("Training and validation COCO category IDs must match")
        self.coco = self.dataset.coco
        self.loader = DataLoader(
            self.dataset,
            batch_size=cfg.eval_batch_size,
            shuffle=False,
            drop_last=False,
            collate_fn=_collate,
            num_workers=cfg.num_workers,
            pin_memory=cfg.pin_memory,
            persistent_workers=cfg.persistent_workers and cfg.num_workers > 0,
            prefetch_factor=cfg.prefetch_factor if cfg.num_workers > 0 else None,
        )
        self.category_ids = train_category_ids
        self.amp = cfg.amp

    @torch.inference_mode()
    def __call__(self, net: DETRAdapter) -> dict[str, float]:
        device = next(net.parameters()).device
        predictions = []
        for images, image_ids in self.loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=self.amp):
                output = net(images)
            scores, labels = net.class_probs(output).max(-1)
            boxes = output.pred_boxes.float()
            x, y, w, h = boxes.unbind(-1)
            boxes = torch.stack((x - w / 2, y - h / 2, w, h), dim=-1).cpu()
            scores, labels = scores.cpu(), labels.cpu()
            for idx, image_id in enumerate(image_ids):
                image = self.coco.imgs[image_id]
                scale = boxes.new_tensor([image["width"], image["height"], image["width"], image["height"]])
                for box, score, label in zip((boxes[idx] * scale).tolist(), scores[idx].tolist(), labels[idx].tolist()):
                    predictions.append(
                        {
                            "image_id": image_id,
                            "category_id": self.category_ids[label],
                            "bbox": box,
                            "score": score,
                        }
                    )

        if predictions:
            results = self.coco.loadRes(predictions)
        else:
            results = COCO()
            results.dataset = {
                "images": self.coco.dataset["images"],
                "categories": self.coco.dataset["categories"],
                "annotations": [],
            }
            results.createIndex()
        evaluation = COCOeval(self.coco, results, "bbox")
        evaluation.params.imgIds = self.dataset.image_ids.tolist()
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()
        return {
            "map": float(evaluation.stats[0]),
            "map50": float(evaluation.stats[1]),
            "map75": float(evaluation.stats[2]),
        }
