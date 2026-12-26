"""Class-folder datasets for supervised image classification."""

import copy
import os
import random
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, Sampler
from torchvision.datasets import ImageFolder
from torchvision.datasets.folder import IMG_EXTENSIONS, has_file_allowed_extension

from components.dataset.cached_image_batches import cache_uint8_images

_SPLIT_NAMES = ("train", "val", "test")
_MAX_SEARCH_DEPTH = 6  # below the data root: ``versions/2/cifar10/train`` is 4 deep


def _is_junk(name: str) -> bool:
    """Hidden entries and archive leftovers: ``.ipynb_checkpoints``, ``.DS_Store``, ``._img.png``, ``__MACOSX``."""
    return name.startswith(".") or name == "__MACOSX"


class ClassFolder(ImageFolder):
    """``ImageFolder`` that ignores hidden folders and files.

    torchvision treats ``.ipynb_checkpoints`` or ``__MACOSX`` as a class (and then fails: no valid file), and takes the
    AppleDouble files ``._0001.png`` that macOS archives carry for images (the failure only shows up when a worker
    tries to decode one, in the middle of training).
    """

    def find_classes(self, directory):
        classes = sorted(e.name for e in os.scandir(directory) if e.is_dir() and not _is_junk(e.name))
        if not classes:
            raise FileNotFoundError(f"Couldn't find any class folder in {directory}.")
        return classes, {name: i for i, name in enumerate(classes)}

    @staticmethod
    def make_dataset(directory, class_to_idx, extensions=None, is_valid_file=None, allow_empty=False):
        def valid(path: str) -> bool:
            return not _is_junk(os.path.basename(path)) and (
                is_valid_file(path) if is_valid_file is not None else has_file_allowed_extension(path, extensions)
            )

        return ImageFolder.make_dataset(
            directory, class_to_idx, extensions=None, is_valid_file=valid, allow_empty=allow_empty
        )


def _find_split_directories(root: Path) -> tuple[Path, Path]:
    """Find a train directory and its sibling validation (or test) directory.

    Breadth-first and bounded: it looks at folders only (never at files) and does not descend into a split or a
    class folder, so a root with millions of images costs a few directory listings (a recursive glob walks them all).
    """
    candidates: list[tuple[Path, Path]] = []
    level = [root]
    for _ in range(_MAX_SEARCH_DEPTH + 1):
        next_level: list[Path] = []
        for directory in level:
            try:
                children = {e.name: Path(e.path) for e in os.scandir(directory) if e.is_dir() and not _is_junk(e.name)}
            except OSError:
                continue
            if "train" in children:
                eval_dir = children.get("val") or children.get("test")
                if eval_dir is not None:
                    candidates.append((children["train"], eval_dir))
                    continue  # the splits are leaves: their sub-folders are classes
            next_level.extend(path for name, path in children.items() if name not in _SPLIT_NAMES)
        if candidates:
            break  # the shallowest split wins; deeper ones would be ambiguity only if on the same level
        level = next_level

    if not candidates:
        raise FileNotFoundError(f"No train/val or train/test class-folder split found under {root}")
    if len(candidates) > 1:
        raise ValueError(f"Multiple train/evaluation splits found under {root}; pass a more specific data root")
    return candidates[0]


def make_classifier_datasets(
    root: str | Path, train_transform: Callable | None = None, eval_transform: Callable | None = None
) -> tuple[ClassFolder, ClassFolder]:
    """Load sibling ``train`` and ``val``/``test`` image folders, including nested dataset roots."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Classifier dataset root does not exist: {root}")

    train_dir, eval_dir = _find_split_directories(root)
    train_dataset = ClassFolder(train_dir, transform=train_transform)
    eval_dataset = ClassFolder(eval_dir, transform=eval_transform)
    if not train_dataset.classes:
        raise ValueError(f"No class folders found in {train_dir}")
    if train_dataset.classes != eval_dataset.classes:
        raise ValueError(f"Training classes in {train_dir} do not match evaluation classes in {eval_dir}")
    return train_dataset, eval_dataset


# ---------------------------------------------------------------------------------------------------------------
# Semi-supervised classification (FixMatch): a few labeled images per class, all images unlabeled
# ---------------------------------------------------------------------------------------------------------------


def labeled_split(targets: list[int], num_labels: int, seed: int) -> list[int]:
    """Indices of ``num_labels`` images with the same number per class, a function of ``seed`` only."""
    by_class: dict[int, list[int]] = {}
    for index, target in enumerate(targets):
        by_class.setdefault(target, []).append(index)
    per_class, rest = divmod(num_labels, len(by_class))
    if per_class < 1 or rest:
        raise ValueError(f"num_labels must be a positive multiple of the {len(by_class)} classes, got {num_labels}")
    generator = random.Random(seed)
    chosen = []
    for target in sorted(by_class):
        if len(by_class[target]) < per_class:
            raise ValueError(f"class {target} has {len(by_class[target])} images, {per_class} labels requested")
        chosen.extend(generator.sample(by_class[target], per_class))
    return sorted(chosen)


def find_images(root: str | Path) -> list[str]:
    """All images below ``root`` (e.g. the unlabeled folder of STL-10), ignoring hidden files and archive leftovers."""
    found = []
    for directory, folders, files in os.walk(root):
        folders[:] = sorted(f for f in folders if not _is_junk(f))
        found.extend(
            os.path.join(directory, f)
            for f in sorted(files)
            if not _is_junk(f) and has_file_allowed_extension(f, IMG_EXTENSIONS)
        )
    if not found:
        raise FileNotFoundError(f"No images found under {root}")
    return found


class ImageArrays:
    """``(path, label)`` samples as uint8 ``(H, W, 3)`` arrays of side ``image_size``.

    Images that already have that size are decoded once into memory when they fit ``cache_max_mb`` (CIFAR, SVHN,
    STL-10); others are decoded per access, resized on the shorter side and centre-cropped.
    """

    def __init__(self, samples: list[tuple[str, int]], image_size: int, cache_max_mb: int = 0):
        self.samples, self.image_size = samples, image_size
        self.targets = [label for _, label in samples]
        self.pixels = None
        if cache_max_mb > 0:
            with Image.open(samples[0][0]) as first:
                native = first.size == (image_size, image_size)
            if native:
                cached, _ = cache_uint8_images(samples, cache_max_mb * 2**20, channels_last=True)
                if cached is not None:
                    self.pixels = cached[0]

    def first(self, count: int) -> "ImageArrays":
        """The first ``count`` images, sharing the decoded pixels instead of decoding them again."""
        head = copy.copy(self)
        head.samples, head.targets = self.samples[:count], self.targets[:count]
        head.pixels = None if self.pixels is None else self.pixels[:count]
        return head

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> np.ndarray:
        if self.pixels is not None:
            return self.pixels[index].numpy()
        with Image.open(self.samples[index][0]) as source:
            image = source.convert("RGB")
        size = (self.image_size, self.image_size)
        if image.size != size:
            image = ImageOps.fit(image, size, Image.Resampling.BILINEAR)
        return np.asarray(image)


def _chw(image) -> torch.Tensor:
    return torch.from_numpy(np.array(image, dtype=np.uint8)).permute(2, 0, 1)


def _seed_views(seed: int, stream: int, position: int) -> None:
    random.seed((seed << 44) ^ (stream << 40) ^ position)


class LabeledViews(Dataset):
    """``(weak view, label)`` of the labeled subset; with ``cta`` also a probe view and its encoded policy."""

    def __init__(self, images: ImageArrays, indices: list[int], weak: Callable, cta=None, seed: int = 0):
        self.images, self.indices, self.weak, self.cta, self.seed = images, indices, weak, cta, seed

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, key: tuple[int, int]):
        position, i = key
        _seed_views(self.seed, 0, position)
        index = self.indices[i]
        image, label = self.images[index], self.images.targets[index]
        if self.cta is None:
            return _chw(self.weak(image)), label
        policy = self.cta.policy(probe=True)
        probe = self.cta.apply(Image.fromarray(self.weak(image)), policy)
        return _chw(self.weak(image)), label, _chw(probe), self.cta.encode(policy)


class UnlabeledViews(Dataset):
    """``(weak view, strong view, label)``; the label (-1 if unknown) only measures the pseudo-label accuracy."""

    def __init__(self, images: ImageArrays, weak: Callable, strong: Callable, seed: int = 0):
        self.images, self.weak, self.strong, self.seed = images, weak, strong, seed

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, key: tuple[int, int]):
        position, index = key
        _seed_views(self.seed, 1, position)
        image = self.images[index]
        strong = self.strong(Image.fromarray(self.weak(image)))
        return _chw(self.weak(image)), _chw(strong), self.images.targets[index]


class InfiniteSampler(Sampler):
    """Endless shuffled passes over ``num_samples`` indices; ``start`` skips what an earlier run already consumed.

    Yields ``(position, index)``: the views seed ``random`` with the position, so the augmentation of a step does not
    depend on the number of workers or on where the run was resumed.
    """

    def __init__(self, num_samples: int, seed: int, start: int = 0):
        self.num_samples, self.seed, self.start = num_samples, seed, start

    def __iter__(self):
        cycle, offset = divmod(self.start, self.num_samples)
        while True:
            generator = torch.Generator().manual_seed(self.seed + 100_003 * cycle)
            order = torch.randperm(self.num_samples, generator=generator).tolist()
            for position in range(offset, self.num_samples):
                yield cycle * self.num_samples + position, order[position]
            cycle, offset = cycle + 1, 0
