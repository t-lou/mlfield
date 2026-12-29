"""Run DETR image inference, without a distillation teacher or NMS.

python experiments/supervised_baselines/detr/detr_inference.py --checkpoint detr_checkpoints/epoch_100.pth -i input.jpg -o output.png

Use --data-root to show category names from COCO annotations. Without it, labels
are category IDs from checkpoint metadata, or contiguous class indices for old
checkpoints. --json-output writes original-image XYXY boxes and confidence.
Frozen-DINO checkpoints still need their saved backbone (override its path with
--backbone-checkpoint). Inference confidence filtering does not affect training AP.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # project root -> `components`

import argparse
import json

import torch
from components.dataset.coco_like_detection_dataset import IMAGENET_MEAN, IMAGENET_STD
from components.detection.detr import box_cxcywh_to_xyxy
from components.utils.device import get_device
from components.utils.logger import configure_logger, logger
from experiments.supervised_baselines.detr.evaluation import load_model
from PIL import Image, ImageDraw
from torchvision.transforms.v2 import functional as TF


class DETRInference:
    def __init__(
        self,
        checkpoint_path,
        device=None,
        conf_threshold=0.5,
        image_size=None,
        data_root=None,
        backbone_checkpoint=None,
        deformable_impl="kernels",
    ):
        if not 0 <= conf_threshold <= 1:
            raise ValueError("conf_threshold must be between 0 and 1")
        self.device = torch.device(device) if device else get_device()
        self.model, self.image_size, metadata = load_model(
            checkpoint_path, self.device, image_size, backbone_checkpoint, deformable_impl
        )
        self.conf_threshold = conf_threshold
        self.category_ids = metadata.get("category_ids")
        if self.category_ids is not None and len(self.category_ids) != self.model.num_classes:
            raise ValueError("Checkpoint category mapping does not match the detector class count")
        self.class_names = {}
        if data_root:
            with (Path(data_root) / "annotations" / "instances_val2017.json").open() as stream:
                categories = json.load(stream)["categories"]
            ids = sorted(category["id"] for category in categories)
            if len(ids) != self.model.num_classes or (self.category_ids is not None and ids != self.category_ids):
                raise ValueError("Annotation categories differ from the checkpoint")
            self.category_ids = ids
            self.class_names = {category["id"]: category.get("name", str(category["id"])) for category in categories}
        if self.category_ids is None:
            logger.warning("No category mapping supplied; displaying contiguous class indices.")
            self.category_ids = list(range(self.model.num_classes))

    def preprocess(self, image_path):
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            original_size = image.size
            image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
            tensor = TF.to_dtype(TF.pil_to_tensor(image), torch.float32, scale=True)
        mean = tensor.new_tensor(IMAGENET_MEAN)[:, None, None]
        std = tensor.new_tensor(IMAGENET_STD)[:, None, None]
        return ((tensor - mean) / std)[None].to(self.device), original_size

    def postprocess(self, output, original_size):
        scores, labels = self.model.class_probs(output).max(-1)
        boxes = box_cxcywh_to_xyxy(output.pred_boxes.float()).clamp(0, 1)
        boxes = (boxes[0] * boxes.new_tensor([*original_size, *original_size])).cpu()
        scores, labels = scores[0].cpu(), labels[0].cpu()
        keep = (scores > self.conf_threshold) & (boxes[:, 2:] > boxes[:, :2]).all(-1)
        return [
            {
                "class_id": int(label),
                "category_id": self.category_ids[int(label)],
                "class_name": self.class_names.get(self.category_ids[int(label)], str(self.category_ids[int(label)])),
                "confidence": float(score),
                "bbox": box.tolist(),
            }
            for box, score, label in zip(boxes[keep], scores[keep], labels[keep])
        ]

    @torch.inference_mode()
    def infer(self, image_path):
        tensor, original_size = self.preprocess(image_path)
        return self.postprocess(self.model(tensor), original_size)

    @staticmethod
    def draw_detections(image_path, detections, output_path):
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        draw = ImageDraw.Draw(image)
        for detection in detections:
            draw.rectangle(detection["bbox"], outline="red", width=2)
            draw.text(
                detection["bbox"][:2],
                f"{detection['class_name']} {detection['confidence']:.2f}",
                fill="red",
            )
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)
        logger.info("Output saved to %s (%d detections)", path, len(detections))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("-i", "--input", required=True)
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("--conf-threshold", type=float, default=0.5)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--data-root")
    parser.add_argument("--device")
    parser.add_argument("--backbone-checkpoint")
    parser.add_argument("--deformable-impl", choices=("kernels", "torch"), default="kernels")
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    configure_logger("detr_inference", log_dir=Path(args.output).parent)
    engine = DETRInference(
        args.checkpoint,
        args.device,
        args.conf_threshold,
        args.image_size,
        args.data_root,
        args.backbone_checkpoint,
        args.deformable_impl,
    )
    detections = engine.infer(args.input)
    engine.draw_detections(args.input, detections, args.output)
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(detections, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
