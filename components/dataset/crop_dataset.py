"""Reproducible fixed-size crops, stable splits and resumable sampling for ``ImageOnlyDataset``.

* The base dataset decodes and resizes in its thread pool (deterministic work only).
* Random crop/flip happen afterwards, seeded by (seed, pass, index), so augmentation
  does not depend on thread or worker scheduling.
* The train/val split hashes a stable sample key, so adding images never moves
  existing ones between the splits.
"""

import hashlib
from pathlib import Path

import torch
from components.dataset.image_only_dataset import ImageOnlyDataset
from components.utils.logger import logger
from PIL import Image, ImageOps
from torchvision.transforms import functional as TF


class ResizeShorterSide:
    """Apply EXIF rotation, resize the shorter side to ``size``, return a uint8 CHW tensor.

    Images more elongated than ``max_aspect`` are center-cropped first to bound memory.
    """

    def __init__(self, size: int, max_aspect: float = 4.0):
        self.size = size
        self.max_aspect = max_aspect

    def __call__(self, image: Image.Image) -> torch.Tensor:
        try:
            image = ImageOps.exif_transpose(image)
        except Exception:  # malformed EXIF: keep the stored orientation
            pass
        w, h = image.size
        limit = int(min(w, h) * self.max_aspect)
        if max(w, h) > limit:
            cw, ch = min(w, limit), min(h, limit)
            left, top = (w - cw) // 2, (h - ch) // 2
            image = image.crop((left, top, left + cw, top + ch))
            w, h = cw, ch
        scale = self.size / min(w, h)
        new_size = (max(self.size, round(w * scale)), max(self.size, round(h * scale)))
        return TF.pil_to_tensor(image.resize(new_size, Image.Resampling.BICUBIC))


def sample_keys(dataset: ImageOnlyDataset) -> list[str]:
    """One stable key per sample, in index order. Also sorts folder listings in place."""
    keys: list[str] = []
    for source in dataset.datasets:
        if hasattr(source, "image_paths"):  # folder: rglob order is filesystem dependent
            source.image_paths.sort()
            keys.extend(p.as_posix() for p in source.image_paths)
        elif hasattr(source, "_zip_paths"):
            keys.extend(f"{Path(source._zip_paths[i]).name}:{name}" for i, name in source.index)
        else:
            keys.extend(f"{Path(source._tar_paths[i]).name}:{off}:{size}" for i, off, size in source.index)
    return keys


def stable_hash(text: str) -> int:
    return int.from_bytes(hashlib.sha1(text.encode()).digest()[:8], "big")


class CropDataset(torch.utils.data.Dataset):
    """Fixed-size crops from a subset of the base dataset, tolerant to broken files.

    Indices are ints (center crop) or ``(pass, position)`` tuples (seeded random crop).
    """

    def __init__(
        self,
        base: ImageOnlyDataset,
        indices: list[int],
        size: int,
        seed: int = 0,
        hflip: bool = False,
        substitute: bool = True,
    ):
        self.base = base
        self.indices = indices
        self.size = size
        self.seed = seed
        self.hflip = hflip
        # True (training): replace a broken image by a neighbor. False (evaluation): yield None.
        self.substitute = substitute

    def __len__(self):
        return len(self.indices)

    def _load_safe(self, position: int) -> torch.Tensor | None:
        for offset in range(10 if self.substitute else 1):
            index = self.indices[(position + offset) % len(self.indices)]
            try:
                return self.base[index]
            except Exception as error:  # corrupt or unreadable image
                logger.warning(f"Skipping sample {index}: {error}")
        if not self.substitute:
            return None
        raise RuntimeError(f"10 consecutive samples failed, starting at position {position}")

    def _crop(self, image: torch.Tensor, key) -> torch.Tensor:
        _, h, w = image.shape
        if isinstance(key, tuple):
            generator = torch.Generator().manual_seed(stable_hash(f"{self.seed}:{key[0]}:{key[1]}") >> 1)
            top = int(torch.randint(h - self.size + 1, (1,), generator=generator))
            left = int(torch.randint(w - self.size + 1, (1,), generator=generator))
            flip = self.hflip and bool(torch.rand(1, generator=generator) < 0.5)
        else:
            top, left, flip = (h - self.size) // 2, (w - self.size) // 2, False
        crop = image[:, top : top + self.size, left : left + self.size]
        return crop.flip(-1) if flip else crop.clone()

    def __getitems__(self, keys: list):
        positions = [k[1] if isinstance(k, tuple) else k for k in keys]
        try:
            images = self.base.__getitems__([self.indices[p] for p in positions])
        except Exception:
            images = [self._load_safe(p) for p in positions]
        return [None if image is None else self._crop(image, key) for image, key in zip(images, keys)]

    def __getitem__(self, key):
        return self.__getitems__([key])[0]


def collate_skip_broken(items: list):
    """Batch the readable samples; None if there are none."""
    items = [item for item in items if item is not None]
    return torch.utils.data.default_collate(items) if items else None


class ResumableBatchSampler(torch.utils.data.Sampler):
    """Yields batches of ``(pass, position)`` for steps [start_step, max_steps).

    The order depends only on (seed, pass), so resuming continues exactly.
    Works for datasets smaller than one batch.
    """

    def __init__(self, length: int, batch_size: int, seed: int, start_step: int, max_steps: int):
        self.length, self.batch_size, self.seed = length, batch_size, seed
        self.start_step, self.max_steps = start_step, max_steps

    def __len__(self):
        return max(0, self.max_steps - self.start_step)

    def __iter__(self):
        current_pass, order = -1, None
        for step in range(self.start_step, self.max_steps):
            batch = []
            for i in range(step * self.batch_size, (step + 1) * self.batch_size):
                epoch, offset = divmod(i, self.length)
                if epoch != current_pass:
                    generator = torch.Generator().manual_seed(self.seed + epoch)
                    order = torch.randperm(self.length, generator=generator).tolist()
                    current_pass = epoch
                batch.append((epoch, order[offset]))
            yield batch


def hash_split(keys: list[str], val_fraction: float) -> tuple[list[int], list[int]]:
    """(train indices, val indices); at least one validation sample."""
    threshold = int(val_fraction * 2**64)
    train = [i for i, k in enumerate(keys) if stable_hash(k) >= threshold]
    val = [i for i, k in enumerate(keys) if stable_hash(k) < threshold]
    if not val and train:  # tiny datasets
        val = [train.pop()]
    return train, val
