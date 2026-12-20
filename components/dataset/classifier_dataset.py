"""Class-folder datasets for supervised image classification."""

from collections.abc import Callable
from pathlib import Path

from torchvision.datasets import ImageFolder


def _find_split_directories(root: Path) -> tuple[Path, Path]:
    """Find a train directory and its sibling validation (or test) directory."""
    candidates: list[tuple[Path, Path]] = []
    for train_dir in root.rglob("train"):
        if not train_dir.is_dir():
            continue
        val_dir = train_dir.parent / "val"
        test_dir = train_dir.parent / "test"
        eval_dir = val_dir if val_dir.is_dir() else test_dir
        if eval_dir.is_dir():
            candidates.append((train_dir, eval_dir))

    if not candidates:
        raise FileNotFoundError(f"No train/val or train/test class-folder split found under {root}")
    candidates.sort(key=lambda pair: len(pair[0].parts))
    if len(candidates) > 1 and len(candidates[0][0].parts) == len(candidates[1][0].parts):
        raise ValueError(f"Multiple train/evaluation splits found under {root}; pass a more specific data root")
    return candidates[0]


def make_classifier_datasets(
    root: str | Path, train_transform: Callable | None = None, eval_transform: Callable | None = None
) -> tuple[ImageFolder, ImageFolder]:
    """Load sibling ``train`` and ``val``/``test`` image folders, including nested dataset roots."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Classifier dataset root does not exist: {root}")

    train_dir, eval_dir = _find_split_directories(root)
    train_dataset = ImageFolder(train_dir, transform=train_transform)
    eval_dataset = ImageFolder(eval_dir, transform=eval_transform)
    if not train_dataset.classes:
        raise ValueError(f"No class folders found in {train_dir}")
    if train_dataset.classes != eval_dataset.classes:
        raise ValueError(
            f"Training classes in {train_dir} do not match evaluation classes in {eval_dir}"
        )
    return train_dataset, eval_dataset
