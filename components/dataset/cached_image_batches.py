"""Small image-classification datasets (CIFAR, ...) decoded once and augmented in batches on the device.

A folder dataset read through ``DataLoader`` workers decodes every PNG / JPEG and runs PIL augmentations on every epoch.
For small, equally sized images that is most of the step time. Here all images are decoded once into one uint8 tensor
(optionally kept on the GPU), and a batch is an index into it followed by a batched random-resized-crop + flip (train)
or resize + center crop (evaluation) on the device. The result has the contract of the PIL pipeline: uint8
``(B, 3, S, S)`` images and int64 labels.

Differences to ``v2.RandomResizedCrop`` (the same distribution, not the same random numbers): the crop size is clamped
to the image instead of retrying 10 times, and the resize is bilinear sampling when enlarging and ``roi_align`` with
2 x 2 samples per output pixel when shrinking (a mild anti-aliasing) instead of PIL's full anti-aliasing. Evaluation resizing is anti-aliased like PIL's.
"""

import math
import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.ops import roi_align


def cache_uint8_images(
    samples: list[tuple[str, int]], max_bytes: int, threads: int | None = None, channels_last: bool = False
):
    """Decode ``samples`` (path, label) into ``(N, 3, H, W)`` uint8 and ``(N,)`` int64 tensors.

    ``channels_last`` returns ``(N, H, W, 3)``, the decoded layout, without the second copy of the pixels.

    Returns ``(None, reason)`` instead when the images differ in size or would take more than ``max_bytes``; the
    image sizes are read from the file headers first, so nothing is decoded in that case.
    """
    if not samples:
        return None, "no images"
    threads = threads or min(8, os.cpu_count() or 1)
    paths = [path for path, _ in samples]

    def size_of(path: str) -> tuple[int, int]:
        with Image.open(path) as image:
            return image.size

    with ThreadPoolExecutor(threads) as pool:
        sizes = set(pool.map(size_of, paths, chunksize=256))
        if len(sizes) != 1:
            return None, f"images have {len(sizes)} different sizes"
        (width, height) = sizes.pop()
        needed = len(paths) * 3 * width * height
        if needed > max_bytes:
            return None, f"{needed / 2**20:.0f} MB of pixels exceed the {max_bytes / 2**20:.0f} MB cache budget"
        pixels = np.empty((len(paths), height, width, 3), dtype=np.uint8)

        def decode(index: int):
            with Image.open(paths[index]) as image:
                pixels[index] = np.asarray(image.convert("RGB"))

        list(pool.map(decode, range(len(paths)), chunksize=256))
    images = torch.from_numpy(pixels)
    if not channels_last:
        images = images.permute(0, 3, 1, 2).contiguous()
    return (images, torch.tensor([label for _, label in samples], dtype=torch.long)), ""


def random_resized_crop_flip(
    images: torch.Tensor,
    size: int,
    scale: tuple[float, float] = (0.25, 1.0),
    ratio: tuple[float, float] = (3 / 4, 4 / 3),
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Per-image random crop (area fraction in ``scale``, log-uniform aspect ``ratio``), resized to ``size`` x ``size``,
    each flipped horizontally with probability 1/2. uint8 ``(B, 3, H, W)`` in and out, on the same device."""
    b, _, height, width = images.shape
    device = images.device
    u = torch.rand(b, 4, generator=generator).to(device)  # area, aspect, x, y (relative to the free space)
    flip = torch.rand(b, generator=generator).to(device) < 0.5
    area = height * width * (scale[0] + u[:, 0] * (scale[1] - scale[0]))
    aspect = torch.exp(math.log(ratio[0]) + u[:, 1] * (math.log(ratio[1]) - math.log(ratio[0])))
    w = torch.sqrt(area * aspect).clamp(max=width)
    h = torch.sqrt(area / aspect).clamp(max=height)
    x1, y1 = u[:, 2] * (width - w), u[:, 3] * (height - h)
    source = images.float()
    if size >= max(height, width):
        # enlarging (CIFAR to 224): plain bilinear sampling is exact here and much cheaper than roi_align, whose cost
        # grows with the output size. Normalized box center / half size -> affine grid; a negative x scale flips.
        cx, cy = (x1 + w / 2) / width * 2 - 1, (y1 + h / 2) / height * 2 - 1
        sx = torch.where(flip, -w / width, w / width)
        theta = torch.zeros(b, 2, 3, device=device)
        theta[:, 0, 0], theta[:, 0, 2], theta[:, 1, 1], theta[:, 1, 2] = sx, cx, h / height, cy
        grid = F.affine_grid(theta, (b, 3, size, size), align_corners=False)
        out = F.grid_sample(source, grid, mode="bilinear", padding_mode="border", align_corners=False)
    else:  # shrinking: average 2 x 2 samples per output pixel (a mild anti-aliasing)
        boxes = torch.stack((torch.arange(b, device=device, dtype=torch.float32), x1, y1, x1 + w, y1 + h), dim=1)
        out = roi_align(source, boxes, (size, size), spatial_scale=1.0, sampling_ratio=2, aligned=True)
        out = torch.where(flip.view(-1, 1, 1, 1), out.flip(3), out)
    return out.round_().clamp_(0, 255).to(torch.uint8)


def resize_center_crop(images: torch.Tensor, size: int, crop_fraction: float = 0.875) -> torch.Tensor:
    """Resize the shorter side to ``size / crop_fraction`` (anti-aliased bilinear), then center-crop ``size``."""
    _, _, height, width = images.shape
    short = int(size / crop_fraction)
    scale = short / min(height, width)
    new_h, new_w = max(size, round(height * scale)), max(size, round(width * scale))
    out = F.interpolate(images.float(), size=(new_h, new_w), mode="bilinear", antialias=True, align_corners=False)
    top, left = (new_h - size) // 2, (new_w - size) // 2
    return out[:, :, top : top + size, left : left + size].round_().clamp_(0, 255).to(torch.uint8)


class CachedImageBatches:
    """Iterable of ``(images uint8 (B, 3, S, S), labels)`` batches from decoded tensors; ``len`` is the batch count.

    ``train=True`` shuffles with a generator seeded by ``seed`` (a new order per epoch, reproducible) and applies the
    random crop + flip; otherwise the order is fixed and the evaluation resize is used. The augmentation runs on
    ``device``. ``keep_on_device=True`` stores all pixels there too (an epoch then has no host-to-device copies, only
    sensible for a GPU and a dataset that fits); otherwise they stay in (pinned) host memory and each batch is copied.
    """

    def __init__(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        batch_size: int,
        image_size: int,
        train: bool,
        seed: int = 0,
        device: torch.device | str = "cpu",
        keep_on_device: bool = False,
        drop_last: bool | None = None,
        scale: tuple[float, float] = (0.25, 1.0),
    ):
        self.device = torch.device(device)
        if keep_on_device:
            images = images.to(self.device)
        elif self.device.type == "cuda":
            images = images.pin_memory()
        self.images = images
        self.labels = labels.to(self.device)
        self.batch_size, self.image_size, self.train, self.scale = batch_size, image_size, train, scale
        self.drop_last = train if drop_last is None else drop_last
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        n = len(self.labels)
        return n // self.batch_size if self.drop_last else math.ceil(n / self.batch_size)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        n = len(self.labels)
        order = torch.randperm(n, generator=self.generator) if self.train else torch.arange(n)
        for i in range(len(self)):
            index = order[i * self.batch_size : (i + 1) * self.batch_size]
            batch = self.images[index.to(self.images.device)].to(self.device, non_blocking=True)
            if self.train:
                batch = random_resized_crop_flip(batch, self.image_size, self.scale, generator=self.generator)
            else:
                batch = resize_center_crop(batch, self.image_size)
            yield batch, self.labels[index.to(self.device)]
