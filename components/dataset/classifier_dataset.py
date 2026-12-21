"""Class-folder datasets for supervised image classification."""

import os
from collections.abc import Callable
from pathlib import Path

from torchvision.datasets import ImageFolder
from torchvision.datasets.folder import has_file_allowed_extension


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
