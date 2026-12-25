"""Checkpoint file conventions shared by the trainers of this experiment (``epoch_<n>.pth`` in a save directory)."""

import re
from pathlib import Path

_EPOCH_PATTERN = re.compile(r"epoch_(\d+)\.pth$")


def epoch_checkpoint_path(save_dir: str | Path, epoch: int) -> Path:
    """Path of the checkpoint written after ``epoch`` epochs have finished (1-based, as in ``epoch_100.pth``)."""
    return Path(save_dir) / f"epoch_{epoch}.pth"


def latest_epoch_checkpoint(save_dir: str | Path) -> tuple[int, Path] | None:
    """``(epoch, path)`` of the newest ``epoch_<n>.pth`` in ``save_dir``, or None if there is none."""
    found = []
    for path in Path(save_dir).glob("epoch_*.pth"):
        match = _EPOCH_PATTERN.search(path.name)
        if match:
            found.append((int(match.group(1)), path))
    return max(found) if found else None


def refuse_to_overwrite(save_dir: str | Path) -> None:
    """Fresh runs must not silently continue in (or overwrite) a directory that already holds epoch checkpoints."""
    if latest_epoch_checkpoint(save_dir) is not None:
        raise FileExistsError(
            f"{save_dir} already contains epoch checkpoints: pass --resume or use another --output-dir"
        )
