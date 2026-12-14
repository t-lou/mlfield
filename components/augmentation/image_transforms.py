"""Reusable image-only training and evaluation pipelines."""

from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def center_crop_transform(image_size: int, normalize: bool = True):
    """Resize the short edge, center crop, and optionally normalize with ImageNet statistics."""
    ops = [transforms.Resize(image_size), transforms.CenterCrop(image_size), transforms.ToTensor()]
    if normalize:
        ops.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return transforms.Compose(ops)


def random_crop_transform(
    image_size: int,
    scale: tuple[float, float] = (0.2, 1.0),
    interpolation: transforms.InterpolationMode = transforms.InterpolationMode.BILINEAR,
):
    """Random resized crop and flip with ImageNet normalization."""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=scale, interpolation=interpolation),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
