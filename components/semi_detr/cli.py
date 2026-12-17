"""Command lines shared by the Semi-DETR and MixPL experiments: ONNX export and pseudo-label evaluation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

from components.dataset.coco_like_detection_dataset import COCOLikeDetectionDataset, Mode
from components.semi_detr.checkpoint import load_detector, read_run_config
from components.semi_detr.export import DeploymentDetector, check_onnx_parity, export_detector_onnx
from components.semi_detr.pseudo_label_eval import IGNORED, TP, PseudoLabelMetrics
from components.semi_detr.pseudo_labels import PseudoLabelGenerator
from components.semi_detr.semi_detr_defs import DETROutput
from components.semi_detr.split import split_indices
from components.utils.device import get_device
from components.utils.logger import configure_logger, logger
from components.utils.onnx_export import OnnxModel, read_onnx_metadata

DEFAULT_SWEEP = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def _pick(*values):
    return next((v for v in values if v is not None), None)


def _category_ids(data_root: str | None, split: str) -> list[int] | None:
    if data_root and (Path(data_root) / "annotations" / f"instances_{split}2017.json").exists():
        return COCOLikeDetectionDataset(data_root, split=split, mode=Mode.DETR).category_ids
    return None


# --------------------------------------------------------------------------- #
# export
# --------------------------------------------------------------------------- #
def export_main(description: str, argv: list[str] | None = None) -> Path:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("checkpoint", type=Path, help="iter_*.pt or final.pt of a training run")
    p.add_argument("--output", type=Path, help="ONNX file (default: <checkpoint dir>/exports/<name>_<role>.onnx)")
    p.add_argument("--model", choices=("auto", "teacher", "student"), default="auto")
    p.add_argument("--config", type=Path, help="Run config (default: config.yaml next to the checkpoint)")
    p.add_argument("--image-size", type=int, help="Default: the run's image_size")
    p.add_argument("--data-root", help="COCO root, only to store category ids in the metadata")
    p.add_argument("--skip-check", action="store_true", help="Skip the ONNX Runtime comparison with PyTorch")
    args = p.parse_args(argv)
    configure_logger("export")

    detector = load_detector(
        args.checkpoint, args.model, args.config, deformable_impl="torch"
    )  # ONNX = pure torch graph
    cfg = detector.config
    image_size = _pick(args.image_size, cfg.get("image_size"), 640)
    output = args.output or args.checkpoint.parent / "exports" / f"{args.checkpoint.stem}_{detector.role}.onnx"
    export_detector_onnx(
        detector,
        output,
        image_size,
        category_ids=_category_ids(_pick(args.data_root, cfg.get("data_root")), "val"),
        score_thr=cfg.get("score_thr"),
    )
    logger.info(
        "Exported %s (DeTr-%s, iteration %d, %dx%d) to %s",
        detector.role,
        detector.variant,
        detector.iteration,
        image_size,
        image_size,
        output,
    )
    if not args.skip_check:
        images = torch.randint(0, 256, (1, 3, image_size, image_size), dtype=torch.uint8)
        diff = check_onnx_parity(detector, output, images)
        logger.info("ONNX Runtime vs PyTorch, largest absolute difference: %s", diff)
        if max(diff.values()) > 1e-2:
            raise RuntimeError(f"ONNX outputs differ from PyTorch: {diff}")
    return output


# --------------------------------------------------------------------------- #
# pseudo labels vs ground truth
# --------------------------------------------------------------------------- #
class _EvalImages(Dataset):
    def __init__(self, dataset: COCOLikeDetectionDataset, indices: list[int]):
        self.dataset, self.indices = dataset, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        index = self.indices[i]
        image, width, height = self.dataset.load_image(index)
        return image, index, width, height


def _collate(batch):
    images, indices, widths, heights = zip(*batch)
    return torch.stack(images), indices, widths, heights


def _to_xyxy_pixels(cxcywh: torch.Tensor, width: int, height: int):
    cx, cy, w, h = cxcywh.float().unbind(-1)
    boxes = torch.stack((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), -1).clamp(0, 1)
    return (boxes * boxes.new_tensor([width, height, width, height])).numpy()


def _draw(path: Path, image_path: str, boxes, labels, scores, match, gt_boxes, gt_labels, gt_crowd, names):
    """Green: correct pseudo label. Red: wrong one. Yellow: missed object. Gray: ignored (crowd)."""
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    found = set(match.gt_index[match.gt_index >= 0].tolist())
    for g, (box, label) in enumerate(zip(gt_boxes, gt_labels)):
        if g not in found and not gt_crowd[g]:
            draw.rectangle(box.tolist(), outline=(255, 210, 0), width=2)
            draw.text((box[0] + 2, box[3] - 12), names[label], fill=(255, 210, 0))
    for box, label, score, kind in zip(boxes, labels, scores, match.kind):
        color = (0, 200, 0) if kind == TP else (150, 150, 150) if kind == IGNORED else (230, 30, 30)
        draw.rectangle([*box[:2], max(box[2], box[0]), max(box[3], box[1])], outline=color, width=2)
        draw.text((box[0] + 2, box[1] + 2), f"{names[label]} {score:.2f}", fill=color)
    image.save(path)


def _fmt(value) -> str:
    return "  n/a" if value is None else f"{value:.3f}"


def eval_pseudo_main(description: str, argv: list[str] | None = None) -> dict:  # noqa: C901
    p = argparse.ArgumentParser(description=description)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="Training checkpoint")
    source.add_argument("--onnx", type=Path, help="Exported ONNX model")
    p.add_argument("--model", choices=("auto", "teacher", "student"), default="auto", help="With --checkpoint")
    p.add_argument("--config", type=Path, help="Run config (default: config.yaml next to the model)")
    p.add_argument("--data-root", help="COCO root (default: from the run config)")
    p.add_argument(
        "--subset",
        choices=("val", "unlabeled"),
        default="val",
        help="val: val2017. unlabeled: the train images the run used without labels (they have ground truth).",
    )
    p.add_argument("--labeled-ratio", type=float, help="With --subset unlabeled (default: from the run config)")
    p.add_argument("--split-seed", type=int, help="With --subset unlabeled (default: from the run config)")
    p.add_argument("--score-thr", type=float, help="Pseudo-label threshold to report (default: the run's)")
    p.add_argument("--sweep", type=float, nargs="*", default=list(DEFAULT_SWEEP), help="Further thresholds")
    p.add_argument("--iou-thr", type=float, default=0.5)
    p.add_argument("--limit", type=int, help="Evaluate a fixed random sample of this many images")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--visualize", type=int, default=20, help="Number of images to draw (0 disables)")
    p.add_argument("--output-dir", type=Path, help="Default: <model dir>/pseudo_eval/<model name>_<subset>")
    p.add_argument("--device")
    p.add_argument(
        "--deformable-impl",
        choices=("kernels", "torch"),
        default="kernels",
        help="With --checkpoint of a deformable detector: hub CUDA kernel (default, needs CUDA, no fallback) or torch",
    )
    args = p.parse_args(argv)
    configure_logger("pseudo_eval")
    device = torch.device(args.device) if args.device else get_device()

    if args.onnx:
        metadata = read_onnx_metadata(args.onnx)
        model_path = args.onnx
        run_config = args.onnx.parent.parent / "config.yaml"  # <run>/exports/x.onnx -> <run>/config.yaml
        cfg = read_run_config(args.onnx, args.config or (run_config if run_config.exists() else None))
        session = OnnxModel(args.onnx, device)
        image_size = int(metadata["image_size"])
        num_classes = int(metadata["num_classes"])
        run_thr = float(metadata["score_thr"]) if "score_thr" in metadata else cfg.get("score_thr")
        role = metadata.get("role")

        def predict(images):
            out = session(images)
            return out["scores"], out["labels"], out["pred_boxes"]

    else:
        detector = load_detector(args.checkpoint, args.model, args.config, deformable_impl=args.deformable_impl)
        model_path = args.checkpoint
        cfg, role = detector.config, detector.role
        image_size = cfg.get("image_size", 640)
        num_classes = detector.net.num_classes
        run_thr = cfg.get("score_thr")
        model = DeploymentDetector(detector.net).to(device).eval()
        amp = cfg.get("amp", True) and device.type == "cuda"  # as the teacher runs in training

        def predict(images):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                _, boxes, scores, labels = model(images.to(device, non_blocking=True))
            return scores.float().cpu(), labels.cpu(), boxes.float().cpu()

    score_thr = _pick(args.score_thr, run_thr, 0.4)
    thresholds = sorted({score_thr, *args.sweep})
    data_root = _pick(args.data_root, cfg.get("data_root"))
    if not data_root:
        raise ValueError("Set --data-root (no run config found)")
    split = "val" if args.subset == "val" else cfg.get("labeled_split", "train")
    dataset = COCOLikeDetectionDataset(data_root, split=split, image_size=image_size, mode=Mode.DETR, return_uint8=True)
    if len(dataset.category_ids) != num_classes:
        raise ValueError(f"Model has {num_classes} classes, the annotations have {len(dataset.category_ids)}")
    if args.subset == "val":
        indices = list(range(len(dataset)))
    else:
        if cfg.get("unlabeled_root"):
            raise ValueError("This run used an external unlabeled folder, which has no ground truth; use --subset val")
        ratio = _pick(args.labeled_ratio, cfg.get("labeled_ratio"), 0.1)
        _, indices = split_indices(len(dataset), ratio, _pick(args.split_seed, cfg.get("split_seed"), 42))
    if args.limit and args.limit < len(indices):
        order = torch.randperm(len(indices), generator=torch.Generator().manual_seed(0))[: args.limit]
        indices = [indices[i] for i in order.tolist()]

    categories = {c["id"]: c.get("name", str(c["id"])) for c in _categories(dataset)}
    names = [categories[i] for i in dataset.category_ids]
    output_dir = args.output_dir or model_path.parent / "pseudo_eval" / f"{model_path.stem}_{args.subset}"
    (output_dir / "images").mkdir(parents=True, exist_ok=True)

    generator = PseudoLabelGenerator(min(thresholds), lambda out: out.pred_logits)  # logits slot holds scores
    metrics = PseudoLabelMetrics(num_classes, args.iou_thr)
    predictions, drawn = [], 0
    loader = DataLoader(
        _EvalImages(dataset, indices),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        collate_fn=_collate,
        pin_memory=device.type == "cuda",
    )
    with torch.inference_mode():
        for images, batch_indices, widths, heights in loader:
            scores, labels, boxes = predict(images)
            # the training-time generator: best class per query, kept if score > threshold
            one_hot = torch.zeros(*scores.shape, num_classes).scatter_(-1, labels[..., None], scores[..., None])
            pseudo = generator(DETROutput(one_hot, boxes))
            for b, index in enumerate(batch_indices):
                width, height = widths[b], heights[b]
                pb = _to_xyxy_pixels(pseudo.boxes[b], width, height)
                pl, ps = pseudo.labels[b].numpy(), pseudo.scores[b].numpy()
                gt = dataset.get_annotations(index)
                known = gt["labels"] >= 0
                gt_boxes = gt["boxes"][known].copy()
                gt_boxes[:, 2:] += gt_boxes[:, :2]
                gt_labels, gt_crowd = gt["labels"][known].astype("int64"), gt["iscrowd"][known]
                metrics.update(pb, pl, ps, gt_boxes, gt_labels, gt_crowd, gt["area"][known])
                selected = ps > score_thr
                image_id = int(dataset.image_ids[index])
                for box, label, score in zip(pb[selected].tolist(), pl[selected], ps[selected]):
                    predictions.append(
                        {
                            "image_id": image_id,
                            "category_id": dataset.category_ids[label],
                            "bbox": [box[0], box[1], box[2] - box[0], box[3] - box[1]],  # COCO XYWH
                            "score": float(score),
                        }
                    )
                if drawn < args.visualize:
                    # re-match the selected predictions only, so that colors reflect this threshold
                    single = PseudoLabelMetrics(num_classes, args.iou_thr)
                    shown = single.update(
                        pb[selected], pl[selected], ps[selected], gt_boxes, gt_labels, gt_crowd, gt["area"][known]
                    )
                    _draw(
                        output_dir / "images" / f"{image_id}.jpg",
                        dataset.image_path(index),
                        pb[selected],
                        pl[selected],
                        ps[selected],
                        shown,
                        gt_boxes,
                        gt_labels,
                        gt_crowd,
                        names,
                    )
                    drawn += 1

    main = metrics.at(score_thr)
    report = {
        "model": str(model_path),
        "role": role,
        "subset": args.subset,
        "split": split,
        "images": metrics.images,
        "iou_thr": args.iou_thr,
        "score_thr": score_thr,
        "at_score_thr": main,
        "sweep": [metrics.at(t) for t in thresholds],
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2))
    (output_dir / "pseudo_labels.json").write_text(json.dumps(predictions))
    with (output_dir / "per_class.csv").open("w", newline="") as f:
        rows = [{"class": names[r["class_index"]], **r} for r in metrics.per_class(score_thr)]
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    logger.info("%s on %d %s images, IoU >= %.2f", role, metrics.images, args.subset, args.iou_thr)
    logger.info("  thr  pseudo/img  gt/img  precision  recall     f1  tp_iou")
    for row in report["sweep"]:
        logger.info(
            "%s%.2f  %10.2f  %6.2f  %9s  %6s  %5s  %6s",
            "*" if row["score_thr"] == score_thr else " ",
            row["score_thr"],
            row["pseudo_per_img"],
            row["gt_per_img"],
            _fmt(row["precision"]),
            _fmt(row["recall"]),
            _fmt(row["f1"]),
            _fmt(row["mean_tp_iou"]),
        )
    logger.info("Recall by object size at %.2f: %s", score_thr, main["recall_by_size"])
    logger.info("Wrong pseudo labels at %.2f: %s", score_thr, main["errors"])
    logger.info("Report written to %s", output_dir)
    return report


def _categories(dataset: COCOLikeDetectionDataset) -> list[dict]:
    with open(dataset.ann_file, encoding="utf-8") as f:
        return json.load(f).get("categories", [])
