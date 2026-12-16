"""Unified interface for appearance-based gaze datasets (GazeCapture, MPIIGaze).

Every dataset is turned into the same flat ``GazeIndex`` (boxes, targets, file names as numpy arrays, so
forked DataLoader workers share it instead of copying millions of Python objects) and is read through the
same ``GazeDataset`` class, which crops and resizes the iTracker inputs. A dataset subclass therefore only
has to *index* its files; decoding, cropping, the face grid, batching and collation are shared.

Common sample (``GazeDataset.__getitem__``), the iTracker inputs plus the target:

    "face":      (3, S, S) uint8 (``return_uint8=True``) or ImageNet-normalized float32
    "left_eye":  (3, S, S) the subject's physical left eye (appears on the right side of the image)
    "right_eye": (3, S, S) the subject's physical right eye
    "face_grid": (G, G) float32 0/1 mask: where the face box lies in the frame
    "gaze":      (2,) float32, on-screen gaze target in cm relative to the camera (x right, y up)
    "meta":      dict of python scalars/strings: dataset, subject, file, plus dataset specific extras

``S`` is ``SampleFormat.image_size`` (224 in the paper), ``G`` is ``SampleFormat.grid_size`` (25).
``gaze_collate`` stacks tensors and turns ``meta`` into a dict of lists.

Boxes in the index are always ``(x, y, w, h)`` in pixels of the full frame and are the *final* crop boxes
(any enlargement is applied while indexing, see ``scale_boxes``).
"""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from components.dataset.coco_like_detection_dataset import IMAGENET_MEAN, IMAGENET_STD
from components.dataset.image_only_dataset import DEFAULT_PREFETCH_THREAD, _ThreadedBatchMixin, to_rgb
from PIL import Image
from torchvision.transforms import functional as TF

SPLITS = ("train", "val", "test", "all")


@dataclass
class SampleFormat:
    """Geometry and dtype of the produced samples."""

    image_size: int = 224  # face and eye crops are resized to image_size x image_size
    grid_size: int = 25  # face grid resolution
    return_uint8: bool = True  # False: /255 and ImageNet normalization on the CPU

    def __post_init__(self):
        if self.image_size <= 0 or self.grid_size <= 0:
            raise ValueError("image_size and grid_size must be positive")


# --------------------------------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------------------------------


def scale_boxes(boxes: np.ndarray, scale: float = 1.0, square: bool = False) -> np.ndarray:
    """Enlarge ``(N, 4)`` ``(x, y, w, h)`` boxes around their centers, optionally to the longer side."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"box scale must be finite and positive, got {scale}")
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    if scale == 1.0 and not square:
        return boxes.copy()
    cx = boxes[:, 0] + boxes[:, 2] / 2
    cy = boxes[:, 1] + boxes[:, 3] / 2
    w, h = boxes[:, 2] * scale, boxes[:, 3] * scale
    if square:
        w = h = np.maximum(w, h)
    return np.stack([cx - w / 2, cy - h / 2, w, h], axis=1).astype(np.float32)


def crop_resize(image: Image.Image, box, size: int) -> torch.Tensor:
    """Crop ``(x, y, w, h)`` (pixels, may reach outside the frame: black) and resize to ``size`` x ``size``."""
    x, y, w, h = (float(v) for v in box)
    left, top = round(x), round(y)
    crop = image.crop((left, top, left + max(1, round(w)), top + max(1, round(h))))
    return TF.pil_to_tensor(crop.resize((size, size), Image.Resampling.BILINEAR))


def face_grid_from_params(params, grid_size: int = 25) -> np.ndarray:
    """Binary ``(G, G)`` mask from 0-indexed grid cells ``(x, y, w, h)``; ``grid[row=y, col=x]``."""
    x, y, w, h = (int(round(float(v))) for v in params)
    grid = np.zeros((grid_size, grid_size), dtype=np.float32)
    grid[max(0, y) : max(0, y + h), max(0, x) : max(0, x + w)] = 1.0
    return grid


def face_grid_from_box(box, frame_w: int, frame_h: int, grid_size: int = 25) -> np.ndarray:
    """Face grid for a pixel box: every grid cell the box touches is set (at least one cell)."""
    x, y, w, h = (float(v) for v in box)
    x0, x1 = np.floor(x / frame_w * grid_size), np.ceil((x + w) / frame_w * grid_size)
    y0, y1 = np.floor(y / frame_h * grid_size), np.ceil((y + h) / frame_h * grid_size)
    x0, y0 = int(np.clip(x0, 0, grid_size - 1)), int(np.clip(y0, 0, grid_size - 1))
    x1, y1 = int(np.clip(x1, x0 + 1, grid_size)), int(np.clip(y1, y0 + 1, grid_size))
    return face_grid_from_params((x0, y0, x1 - x0, y1 - y0), grid_size)


# --------------------------------------------------------------------------------------------------
# flat per-sample index
# --------------------------------------------------------------------------------------------------

_ARRAY_FIELDS = (
    "source_idx",
    "subject_idx",
    "file_names",
    "face_box",
    "left_eye_box",
    "right_eye_box",
    "face_grid",
    "gaze",
)


@dataclass
class GazeIndex:
    """One row per sample. All per-sample data lives in numpy arrays of length ``N``."""

    sources: list[str]  # directories that contain frames
    subjects: list[str]
    source_idx: np.ndarray  # (N,) int32, into ``sources``
    subject_idx: np.ndarray  # (N,) int32, into ``subjects``
    file_names: np.ndarray  # (N,) bytes, relative to the source directory
    face_box: np.ndarray  # (N, 4) float32 (x, y, w, h), frame pixels
    left_eye_box: np.ndarray  # (N, 4) float32
    right_eye_box: np.ndarray  # (N, 4) float32
    face_grid: np.ndarray  # (N, 4) float32 0-indexed grid cells (x, y, w, h); w <= 0: derive from face_box
    gaze: np.ndarray  # (N, 2) float32, cm relative to the camera (x right, y up)
    extras: dict[str, np.ndarray] = field(default_factory=dict)  # (N,) per-sample metadata

    def __post_init__(self):
        n = len(self.file_names)
        for name in (*_ARRAY_FIELDS, *self.extras):
            array = self.extras[name] if name in self.extras else getattr(self, name)
            if len(array) != n:
                raise ValueError(f"GazeIndex field {name} has {len(array)} rows, expected {n}")

    def __len__(self):
        return len(self.file_names)

    @classmethod
    def empty(cls) -> "GazeIndex":
        return cls(
            [],
            [],
            np.zeros(0, np.int32),
            np.zeros(0, np.int32),
            np.zeros(0, np.bytes_),
            *(np.zeros((0, 4), np.float32) for _ in range(4)),
            np.zeros((0, 2), np.float32),
        )

    def select(self, selection) -> "GazeIndex":
        """Rows picked by a boolean mask or integer indices (sources and subjects are kept)."""
        arrays = {name: getattr(self, name)[selection] for name in _ARRAY_FIELDS}
        extras = {name: value[selection] for name, value in self.extras.items()}
        return GazeIndex(self.sources, self.subjects, extras=extras, **arrays)

    @classmethod
    def concat(cls, parts: list["GazeIndex"]) -> "GazeIndex":
        """Join indices, merging equal source directories and subject names."""
        parts = [part for part in parts if len(part)]
        if not parts:
            return cls.empty()
        keys = {tuple(sorted(part.extras)) for part in parts}
        if len(keys) != 1:
            raise ValueError(f"Cannot concatenate indices with different extras: {keys}")
        sources: dict[str, int] = {}
        subjects: dict[str, int] = {}
        source_idx, subject_idx = [], []
        for part in parts:
            source_map = [sources.setdefault(s, len(sources)) for s in part.sources]
            subject_map = [subjects.setdefault(s, len(subjects)) for s in part.subjects]
            source_idx.append(np.asarray(source_map, np.int32)[part.source_idx])
            subject_idx.append(np.asarray(subject_map, np.int32)[part.subject_idx])
        arrays = {
            name: np.concatenate([getattr(part, name) for part in parts])
            for name in _ARRAY_FIELDS
            if name not in ("source_idx", "subject_idx")
        }
        extras = {name: np.concatenate([part.extras[name] for part in parts]) for name in parts[0].extras}
        return cls(
            list(sources),
            list(subjects),
            source_idx=np.concatenate(source_idx),
            subject_idx=np.concatenate(subject_idx),
            extras=extras,
            **arrays,
        )


def file_name_array(names: list[str]) -> np.ndarray:
    return np.array([name.encode("utf-8") for name in names], dtype=np.bytes_)


# --------------------------------------------------------------------------------------------------
# dataset
# --------------------------------------------------------------------------------------------------


class GazeDataset(_ThreadedBatchMixin, torch.utils.data.Dataset):
    """Reads the common gaze sample for any ``GazeIndex``.

    Subclasses set ``dataset_name`` and build the index in ``__init__`` (calling ``super().__init__``).
    Batched access uses the threaded ``__getitems__`` of ``_ThreadedBatchMixin``, like ``ImageOnlyDataset``.
    """

    dataset_name = "gaze"

    def __init__(
        self,
        index: GazeIndex,
        sample_format: SampleFormat | None = None,
        transform: Callable[[dict], dict] | None = None,
        prefetch_threads: int = DEFAULT_PREFETCH_THREAD,
    ):
        self.index = index
        self.format = sample_format or SampleFormat()
        self._transform = transform  # on the finished sample dict
        self._prefetch_threads = prefetch_threads
        self._pool: ThreadPoolExecutor | None = None
        self._mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    def __len__(self):
        return len(self.index)

    def keys(self) -> list[str]:
        """One stable key per sample, e.g. for ``crop_dataset.hash_split``."""
        idx = self.index
        names = [n.decode("utf-8") for n in idx.file_names.tolist()]
        return [
            f"{self.dataset_name}:{idx.subjects[s]}:{Path(idx.sources[d]).name}/{name}"
            for s, d, name in zip(idx.subject_idx.tolist(), idx.source_idx.tolist(), names)
        ]

    def meta(self, i: int) -> dict:
        idx = self.index
        meta = {
            "dataset": self.dataset_name,
            "subject": idx.subjects[int(idx.subject_idx[i])],
            "file": idx.file_names[i].decode("utf-8"),
        }
        meta.update({name: value[i].item() for name, value in idx.extras.items()})
        return meta

    def _image(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.format.return_uint8:
            return tensor
        return (tensor.float() / 255.0 - self._mean) / self._std

    def _load_one(self, i: int) -> dict:
        idx, fmt = self.index, self.format
        path = Path(idx.sources[int(idx.source_idx[i])]) / idx.file_names[i].decode("utf-8")
        with Image.open(path) as image:
            frame = to_rgb(image)
        grid_params = idx.face_grid[i]
        if grid_params[2] > 0 and fmt.grid_size == 25:
            grid = face_grid_from_params(grid_params, fmt.grid_size)
        else:
            grid = face_grid_from_box(idx.face_box[i], frame.width, frame.height, fmt.grid_size)
        sample = {
            "face": self._image(crop_resize(frame, idx.face_box[i], fmt.image_size)),
            "left_eye": self._image(crop_resize(frame, idx.left_eye_box[i], fmt.image_size)),
            "right_eye": self._image(crop_resize(frame, idx.right_eye_box[i], fmt.image_size)),
            "face_grid": torch.from_numpy(grid),
            "gaze": torch.from_numpy(idx.gaze[i].copy()),
            "meta": self.meta(i),
        }
        return self._transform(sample) if self._transform else sample

    def __getitem__(self, i: int) -> dict:
        return self._load_one(i)


def gaze_collate(batch: list[dict]) -> dict:
    """Stack all tensor entries, keep ``meta`` as a dict of lists.

    Datasets have different extra meta fields; a field missing in a sample (mixed batches) becomes ``None``.
    """
    out: dict = {}
    for key, value in batch[0].items():
        if key == "meta":
            names = dict.fromkeys(name for sample in batch for name in sample[key])
            out[key] = {name: [sample[key].get(name) for sample in batch] for name in names}
        elif isinstance(value, torch.Tensor):
            out[key] = torch.stack([sample[key] for sample in batch])
        else:
            out[key] = [sample[key] for sample in batch]
    return out


def build_gaze_dataset(name: str, root: str, **kwargs) -> GazeDataset:
    """Create a dataset by name (``"gazecapture"`` or ``"mpiigaze"``); kwargs go to its constructor."""
    key = name.lower().replace("_", "").replace("-", "")
    if key == "gazecapture":
        from components.dataset.gazecapture_dataset import GazeCaptureDataset

        return GazeCaptureDataset(root, **kwargs)
    if key == "mpiigaze":
        from components.dataset.mpiigaze_dataset import MPIIGazeDataset

        return MPIIGazeDataset(root, **kwargs)
    raise ValueError(f"Unknown gaze dataset {name!r}; expected 'gazecapture' or 'mpiigaze'")
