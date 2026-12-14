"""Image and bounding-box augmentation for YOLO training."""

import torch
from torchvision import tv_tensors
from torchvision.transforms import InterpolationMode, v2


class YOLOTrainingAugmentation:
    """Augment uint8 or float [0, 1] images and normalized CXCYWH targets."""

    def __init__(self, image_size: int, noise_prob: float = 0.15, photometric: bool = True):
        self.noise_prob = noise_prob if photometric else 0.0
        color = (
            [v2.RandomApply([v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)], p=0.5)]
            if photometric
            else []
        )
        self.transform = v2.Compose(
            [
                v2.RandomApply([v2.RandomResizedCrop(image_size, scale=(0.8, 1.0), ratio=(0.9, 1.1))], p=0.5),
                v2.RandomApply(
                    [
                        v2.RandomAffine(
                            degrees=5,
                            translate=(0.05, 0.05),
                            scale=(0.9, 1.1),
                            interpolation=InterpolationMode.BILINEAR,
                        )
                    ],
                    p=0.7,
                ),
                v2.RandomHorizontalFlip(p=0.5),
                *color,
                v2.SanitizeBoundingBoxes(),
            ]
        )

    def __call__(self, image: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        height, width = image.shape[-2:]
        scale = targets.new_tensor([width, height, width, height])
        boxes = tv_tensors.BoundingBoxes(targets[:, :4] * scale, format="CXCYWH", canvas_size=(height, width))
        image, target = self.transform(image, {"boxes": boxes, "labels": targets[:, 4]})
        if image.is_floating_point() and self.noise_prob > 0 and torch.rand(()) < self.noise_prob:
            image = (image + torch.randn_like(image) * 0.02).clamp(0, 1)
        height, width = image.shape[-2:]
        scale = targets.new_tensor([width, height, width, height])
        boxes = target["boxes"].as_subclass(torch.Tensor) / scale
        return image, torch.cat((boxes, target["labels"].unsqueeze(1)), dim=1)
