"""
YOLOv8-s Inference Script

Usage:
    python -m experiments.supervised_baselines.yolo.yolo_inference -i input.jpg -o output.png --checkpoint epoch_100.pth
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from components.detection.yolo import (
    YOLOArchConfig,
    YOLOv8,
    YOLOVariant,
    _reshape_yolo_prediction,
    decode_predictions,
    fuse_for_inference,
)
from components.utils.logger import configure_logger, logger
from PIL import Image


class YOLOInference:
    """YOLO inference wrapper with NMS post-processing"""

    def __init__(
        self,
        checkpoint_path: str = None,
        device: str = None,
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        num_classes: int | None = None,
        loss_type: str = "auto",
    ):
        """
        Initialize YOLO inference engine.

        Args:
            checkpoint_path: Path to model checkpoint
            device: Device to use ('cuda' or 'cpu'). Auto-detects if None.
            conf_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS
            num_classes: Number of classes
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.num_classes = num_classes if num_classes is not None else 80
        if loss_type not in ("auto", "v2", "legacy"):
            raise ValueError("loss_type must be 'auto', 'v2' or 'legacy'")
        self.loss_type = loss_type

        # Load checkpoint if provided
        if checkpoint_path:
            self._load_checkpoint(checkpoint_path, num_classes)
        else:
            self.model = YOLOv8(num_classes=self.num_classes).to(self.device)
            self.loss_type = "v2" if loss_type == "auto" else loss_type
            logger.warning("⚠️  No checkpoint provided. Using untrained model (weights initialized randomly).")

        self.model.eval()
        # BatchNorm folded into the convolutions and NHWC memory: same detections, faster
        fuse_for_inference(self.model).to(memory_format=torch.channels_last)

        # COCO class names (80 classes)
        self.class_names = [
            "person",
            "bicycle",
            "car",
            "motorcycle",
            "airplane",
            "bus",
            "train",
            "truck",
            "boat",
            "traffic light",
            "fire hydrant",
            "stop sign",
            "parking meter",
            "bench",
            "cat",
            "dog",
            "horse",
            "sheep",
            "cow",
            "elephant",
            "bear",
            "zebra",
            "giraffe",
            "backpack",
            "umbrella",
            "handbag",
            "tie",
            "suitcase",
            "frisbee",
            "skis",
            "snowboard",
            "sports ball",
            "kite",
            "baseball bat",
            "baseball glove",
            "skateboard",
            "surfboard",
            "tennis racket",
            "bottle",
            "wine glass",
            "cup",
            "fork",
            "knife",
            "spoon",
            "bowl",
            "banana",
            "apple",
            "sandwich",
            "orange",
            "broccoli",
            "carrot",
            "hot dog",
            "pizza",
            "donut",
            "cake",
            "chair",
            "couch",
            "potted plant",
            "bed",
            "dining table",
            "toilet",
            "tv",
            "laptop",
            "mouse",
            "remote",
            "keyboard",
            "microwave",
            "oven",
            "toaster",
            "sink",
            "refrigerator",
            "book",
            "clock",
            "vase",
            "scissors",
            "teddy bear",
            "hair drier",
            "toothbrush",
        ]

    def _load_checkpoint(self, checkpoint_path: str, num_classes: int | None = None):
        """Restore detector architecture and EMA weights; omit only the training-only adapter."""
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        logger.info(f"Loading checkpoint: {checkpoint_path}")
        checkpoint = torch.load(str(ckpt_path), map_location=self.device, weights_only=True)

        # Support both raw state_dict and checkpoint dicts with metadata.
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint.get("ema_state_dict", checkpoint["model_state_dict"])
        else:
            state_dict = checkpoint

        if self.loss_type == "auto":
            self.loss_type = checkpoint.get("loss_type", "legacy")
            if "loss_type" not in checkpoint:
                logger.warning("Checkpoint has no loss_type; assuming legacy. Pass --loss-type v2 for raw v2 weights.")
        if self.loss_type not in ("v2", "legacy"):
            raise ValueError(f"Unknown checkpoint loss_type: {self.loss_type}")
        stem_channels = state_dict["backbone.stem.conv.weight"].shape[0]
        variants = {32: YOLOVariant.S, 48: YOLOVariant.M, 64: YOLOVariant.L, 80: YOLOVariant.XL}
        if stem_channels not in variants:
            raise ValueError(f"Unsupported checkpoint stem width: {stem_channels}")
        outputs = state_dict["head.head3.1.weight"].shape[0]
        self.num_classes = (
            num_classes
            if num_classes is not None
            else checkpoint.get("num_classes", 80 if outputs in (85, 255) else outputs - 5)
        )
        if outputs not in (self.num_classes + 5, 3 * (self.num_classes + 5)):
            raise ValueError("Checkpoint detection head does not match num_classes")
        self.model = YOLOv8(num_classes=self.num_classes, arch=YOLOArchConfig(variant=variants[stem_channels])).to(
            self.device
        )
        # Older checkpoints have three predictions per cell; only prediction 0 was box/class trained.
        if outputs == 3 * (self.num_classes + 5):
            for name in ("head3", "head4", "head5"):
                head = getattr(self.model.head, name)
                previous = head[1]
                head[1] = torch.nn.Conv2d(previous.in_channels, outputs, kernel_size=1).to(self.device)
        detector_state = {
            key: value for key, value in state_dict.items() if not key.startswith("backbone.teacher_adapter.")
        }
        self.model.load_state_dict(detector_state, strict=True)

    def preprocess(self, image_path: str, image_size: int = 640) -> tuple[torch.Tensor, tuple[int, int]]:
        """
        Load and preprocess image for inference.

        Returns:
            image_tensor: Preprocessed image tensor (1, 3, H, W)
            original_size: (width, height) of original image
        """
        # Load image
        img = Image.open(image_path).convert("RGB")
        original_size = img.size  # (width, height)

        # Resize to model input size
        img = img.resize((image_size, image_size), Image.BILINEAR)

        # Convert to tensor and normalize (ImageNet normalization)
        img_tensor = torch.tensor(np.array(img), dtype=torch.float32).permute(2, 0, 1) / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img_tensor = (img_tensor - mean) / std

        # Add batch dimension
        img_tensor = img_tensor.unsqueeze(0).to(self.device, memory_format=torch.channels_last)

        return img_tensor, original_size

    def postprocess(self, predictions: tuple, original_size: tuple[int, int], image_size: int = 640) -> list[dict]:
        """
        Post-process model predictions: decode, NMS, scale to original size.

        Returns:
            List of detections, each with:
            {
                'class_id': int,
                'class_name': str,
                'confidence': float,
                'bbox': (x_min, y_min, x_max, y_max) in original image coordinates
            }
        """
        if self.loss_type == "v2":
            boxes, scores, labels = decode_predictions(
                predictions,
                num_classes=self.num_classes,
                conf_threshold=self.conf_threshold,
                iou_threshold=self.iou_threshold,
            )[0]
            scale = torch.tensor([*original_size, *original_size], dtype=boxes.dtype)
            boxes = (boxes.clamp(0, 1) * scale).int()
            return [
                {
                    "class_id": int(label),
                    "class_name": self.class_names[int(label)] if self.num_classes == 80 else str(int(label)),
                    "confidence": float(score),
                    "bbox": tuple(box.tolist()),
                }
                for box, score, label in zip(boxes, scores, labels)
            ]
        p3_pred, p4_pred, p5_pred = predictions
        detections = []

        scales = [8, 16, 32]  # Stride for each prediction level
        pred_list = [p3_pred, p4_pred, p5_pred]

        orig_w, orig_h = original_size
        scale_x = orig_w / image_size
        scale_y = orig_h / image_size

        for scale_idx, (pred, _stride) in enumerate(zip(pred_list, scales)):
            batch_size, channels, grid_h, grid_w = pred.shape
            pred = _reshape_yolo_prediction(pred, self.num_classes).permute(0, 2, 3, 1, 4)

            # pred[..., 0:4] = [x_center, y_center, w, h] (normalized)
            # pred[..., 4] = objectness (logit)
            # pred[..., 5:] = class logits

            for b in range(batch_size):
                for i in range(grid_h):
                    for j in range(grid_w):
                        for a in range(1):
                            objectness_logit = pred[b, i, j, a, 4]
                            objectness = torch.sigmoid(objectness_logit).item()

                            logger.debug(
                                f"Debug: scale_idx={scale_idx}, b={b}, i={i}, j={j}, a={a}, objectness={objectness:.4f}"
                            )

                            # Decode boxes in the same normalized format used during training.
                            x_center = torch.sigmoid(pred[b, i, j, a, 0]).item()
                            y_center = torch.sigmoid(pred[b, i, j, a, 1]).item()
                            box_w = torch.sigmoid(pred[b, i, j, a, 2]).item()
                            box_h = torch.sigmoid(pred[b, i, j, a, 3]).item()

                            # Convert to pixel coordinates (at model resolution)
                            x_center_px = x_center * image_size
                            y_center_px = y_center * image_size
                            w_px = box_w * image_size
                            h_px = box_h * image_size

                            # Convert to (x_min, y_min, x_max, y_max)
                            x_min = x_center_px - w_px / 2
                            y_min = y_center_px - h_px / 2
                            x_max = x_center_px + w_px / 2
                            y_max = y_center_px + h_px / 2

                            # Clamp to image bounds
                            x_min = max(0, x_min)
                            y_min = max(0, y_min)
                            x_max = min(image_size, x_max)
                            y_max = min(image_size, y_max)

                            # Scale to original image size
                            x_min = int(x_min * scale_x)
                            y_min = int(y_min * scale_y)
                            x_max = int(x_max * scale_x)
                            y_max = int(y_max * scale_y)

                            # Get class scores
                            class_logits = pred[b, i, j, a, 5:]
                            class_scores = torch.sigmoid(class_logits)
                            class_id = class_scores.argmax().item()
                            class_conf = class_scores[class_id].item()

                            # Combined confidence
                            final_conf = objectness * class_conf
                            if final_conf < self.conf_threshold:
                                continue

                            detections.append(
                                {
                                    "class_id": class_id,
                                    "class_name": self.class_names[class_id]
                                    if self.num_classes == 80
                                    else str(class_id),
                                    "confidence": final_conf,
                                    "objectness": objectness,
                                    "class_conf": class_conf,
                                    "bbox": (x_min, y_min, x_max, y_max),
                                }
                            )

        logger.info(f"✓ Post-processing complete. {len(detections)} detections before NMS.")

        # Apply NMS
        detections = self._apply_nms(detections)
        logger.info(f"✓ Post-processing complete. {len(detections)} detections after NMS.")

        return detections

    def _apply_nms(self, detections: list[dict], iou_threshold: float = None) -> list[dict]:
        """Apply Non-Maximum Suppression"""
        if iou_threshold is None:
            iou_threshold = self.iou_threshold

        if not detections:
            return []

        # Sort by confidence
        detections = sorted(detections, key=lambda x: x["confidence"], reverse=True)

        keep = []
        while detections:
            current = detections.pop(0)
            keep.append(current)

            # Remove detections with high IoU
            detections = [
                d
                for d in detections
                if d["class_id"] != current["class_id"] or self._compute_iou(current["bbox"], d["bbox"]) < iou_threshold
            ]

        return keep

    @staticmethod
    def _compute_iou(box1: tuple, box2: tuple) -> float:
        """Compute IoU between two boxes (x_min, y_min, x_max, y_max)"""
        x_min_inter = max(box1[0], box2[0])
        y_min_inter = max(box1[1], box2[1])
        x_max_inter = min(box1[2], box2[2])
        y_max_inter = min(box1[3], box2[3])

        inter_area = max(0, x_max_inter - x_min_inter) * max(0, y_max_inter - y_min_inter)

        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union_area = box1_area + box2_area - inter_area

        return inter_area / union_area if union_area > 0 else 0

    @torch.no_grad()
    def infer(self, image_path: str, image_size: int = 640) -> list[dict]:
        """
        Run inference on image.

        Returns:
            List of detections with bbox, class_id, class_name, and confidence
        """
        img_tensor, original_size = self.preprocess(image_path, image_size)
        predictions, _ = self.model(img_tensor, with_teacher=False)
        detections = self.postprocess(predictions, original_size, image_size)
        return detections

    @staticmethod
    def draw_detections(image_path: str, detections: list[dict], output_path: str):
        """
        Draw bounding boxes and labels on image and save.

        Args:
            image_path: Input image path
            detections: List of detections
            output_path: Output image path
        """
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")

        # Color palette for different classes
        np.random.seed(42)
        colors = np.random.randint(0, 255, size=(80, 3), dtype=np.uint8)

        for det in detections:
            x_min, y_min, x_max, y_max = det["bbox"]
            class_name = det["class_name"]
            confidence = det["confidence"]
            class_id = det["class_id"]

            # Draw bounding box
            color = tuple(map(int, colors[class_id % len(colors)]))
            cv2.rectangle(img, (x_min, y_min), (x_max, y_max), color, 2)

            # Draw label
            label = f"{class_name} {confidence:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            label_y_min = max(y_min - 5, label_size[1] + 5)
            cv2.rectangle(
                img,
                (x_min, label_y_min - label_size[1] - 5),
                (x_min + label_size[0] + 5, label_y_min + 5),
                color,
                -1,
            )
            cv2.putText(
                img,
                label,
                (x_min + 2, label_y_min - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

        # Save output image
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(output_path, img):
            raise OSError(f"Could not save output image: {output_path}")
        logger.info(f"✓ Output saved to: {output_path}")


def inference_and_draw(
    checkpoint_path: str,
    image_path: str,
    output_path: str,
    conf_threshold: float = 0.5,
    iou_threshold: float = 0.45,
    image_size: int = 640,
    device: str = None,
    loss_type: str = "auto",
):
    """
    Run inference on an image and draw detections.

    Args:
        checkpoint_path: Path to model checkpoint
        image_path: Input image path
        output_path: Output image path
        conf_threshold: Confidence threshold for detections
        iou_threshold: IoU threshold for NMS
        image_size: Model input size
        device: Device to use ('cuda' or 'cpu')
    """
    # Initialize inference engine
    logger.info("Initializing YOLO inference engine...")
    inferencer = YOLOInference(
        checkpoint_path=checkpoint_path,
        device=device,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        loss_type=loss_type,
    )

    # Run inference and draw detections
    logger.info(f"Running inference on: {image_path}")
    detections = inferencer.infer(image_path, image_size=image_size)
    YOLOInference.draw_detections(image_path, detections, output_path)


def draw_detections(inference: YOLOInference, image_path: str, output_path: str):
    """
    Draw detections on image and save.

    Args:
        inference: YOLOInference instance
        image_path: Input image path
        output_path: Output image path
    """
    detections = inference.infer(image_path)
    YOLOInference.draw_detections(image_path, detections, output_path)


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8-s Inference")
    parser.add_argument("-i", "--input", required=True, type=str, help="Input image path")
    parser.add_argument("-o", "--output", required=True, type=str, help="Output image path")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model checkpoint (auto-detect if not specified)",
    )
    parser.add_argument("--conf-threshold", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--iou-threshold", type=float, default=0.45, help="IoU threshold for NMS")
    parser.add_argument("--image-size", type=int, default=640, help="Model input size")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/cpu)")
    parser.add_argument(
        "--loss-type",
        choices=("auto", "v2", "legacy"),
        default="auto",
        help="Box decoder; auto reads checkpoint metadata, or assumes legacy for metadata-free checkpoints",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    configure_logger("yolo_inference", log_dir=Path(args.output).parent)

    assert args.checkpoint is not None

    inference_and_draw(
        checkpoint_path=args.checkpoint,
        image_path=args.input,
        output_path=args.output,
        conf_threshold=args.conf_threshold,
        iou_threshold=args.iou_threshold,
        image_size=args.image_size,
        device=args.device,
        loss_type=args.loss_type,
    )


if __name__ == "__main__":
    main()
