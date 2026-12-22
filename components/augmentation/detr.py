"""Joint DETR image/target augmentation using the shared detection recipe."""

import torch

from components.augmentation.yolo import YOLOTrainingAugmentation


class DETRTrainingAugmentation:
    """Crop, affine, flip and color jitter before ImageNet normalization.

    DETR targets use absolute XYWH. Carry annotation indices through the shared
    transform so sanitization also filters labels and crowd flags consistently.
    """

    def __init__(self, image_size: int, photometric: bool = True):
        """``photometric=False`` leaves color jitter and noise to the consumer (e.g. ``gpu_color_jitter``)."""
        self.transform = YOLOTrainingAugmentation(image_size, photometric=photometric)

    def __call__(
        self, image: torch.Tensor, target: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if "masks" in target or "keypoints" in target:
            raise ValueError("DETRTrainingAugmentation only supports boxes; use a multi-task-aware joint transform")
        height, width = image.shape[-2:]
        boxes = target["boxes"]
        scale = boxes.new_tensor([width, height, width, height])
        centers = boxes[:, :2] + boxes[:, 2:] / 2
        indices = torch.arange(len(boxes), device=boxes.device, dtype=boxes.dtype)
        yolo_targets = torch.cat((torch.cat((centers, boxes[:, 2:]), dim=1) / scale, indices[:, None]), dim=1)
        image, augmented = self.transform(image, yolo_targets)
        indices = augmented[:, 4].long()
        height, width = image.shape[-2:]
        boxes = augmented[:, :4] * boxes.new_tensor([width, height, width, height])
        boxes = torch.cat((boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, 2:]), dim=1)
        return image, {
            **target,
            "boxes": boxes,
            "labels": target["labels"][indices],
            "iscrowd": target["iscrowd"][indices],
            "area": boxes[:, 2:].prod(-1),
        }
