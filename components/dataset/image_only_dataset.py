import bisect
import io
import os
import tarfile
import threading
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from components.utils.logger import logger
from PIL import Image

# Supported image file extensions for the dataset
EXTS = (".jpg", ".jpeg", ".png")

DEFAULT_PREFETCH_THREAD = 12


def to_rgb(image: Image.Image) -> Image.Image:
    """``convert("RGB")`` that also handles 16-bit grayscale, which PIL would clip to white."""
    if image.mode.startswith("I"):
        values = np.clip(np.asarray(image), 0, 65535).astype(np.uint16)
        gray = Image.fromarray((values >> 8).astype(np.uint8))
        gray.info = image.info.copy()
        image = gray
    return image.convert("RGB")


class _ThreadedBatchMixin:
    """Add threaded batch loading to a dataset implementing ``_load_one``.

    The pool and thread-local archive handles are excluded from serialized
    state and recreated lazily in the process that performs the reads.
    """

    _prefetch_threads: int = DEFAULT_PREFETCH_THREAD

    def _reset_after_fork(self):
        """A forked process must not reuse the parent's pool threads or file offsets."""
        if getattr(self, "_pid", None) != os.getpid():
            self._pool = None
            self._local = None
            self._pid = os.getpid()

    def _get_pool(self) -> ThreadPoolExecutor:
        self._reset_after_fork()
        if getattr(self, "_pool", None) is None:
            self._pool = ThreadPoolExecutor(max_workers=self._prefetch_threads)
        return self._pool

    def __getitems__(self, indices: list[int]):
        if len(indices) < 2:
            return [self._load_one(idx) for idx in indices]
        pool = self._get_pool()
        return list(pool.map(self._load_one, indices))

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_pool"] = None
        state["_local"] = None  # subclasses store per-thread handles here
        return state


class ImageOnlyFolderDataset(_ThreadedBatchMixin, torch.utils.data.Dataset):
    """Load RGB images recursively from one or more filesystem folders."""

    def __init__(
        self,
        root_dirs: list[str],
        transform: Callable | None = None,
        prefetch_threads: int = DEFAULT_PREFETCH_THREAD,
    ):
        self._transform = transform
        self._prefetch_threads = prefetch_threads
        self._pool: ThreadPoolExecutor | None = None

        self.image_paths = []
        for root_dir in root_dirs:
            paths_by_extension = {ext: [] for ext in EXTS}
            root_count = 0
            for path in Path(root_dir).rglob("*"):
                ext = path.suffix.lower()
                if ext in paths_by_extension and path.is_file():
                    paths_by_extension[ext].append(path)
                    root_count += 1
            for ext in EXTS:
                self.image_paths.extend(paths_by_extension[ext])
            logger.info(f"Collected {root_count} images from {root_dir}")

    def __len__(self):
        return len(self.image_paths)

    def _load_one(self, idx: int):
        img_path = self.image_paths[idx]
        with Image.open(img_path) as image:
            data = to_rgb(image)
        if self._transform:
            data = self._transform(data)
        return data

    def __getitem__(self, idx):
        return self._load_one(idx)


class ImageOnlyZipDataset(_ThreadedBatchMixin, torch.utils.data.Dataset):
    """Load RGB images from one or more ZIP archives.

    Only stored and deflated entries are supported. Each worker thread opens
    its own handle so concurrent reads do not share a mutable archive cursor.
    """

    def __init__(
        self,
        zip_paths: list[str],
        transform: Callable | None = None,
        prefetch_threads: int = DEFAULT_PREFETCH_THREAD,
    ):
        self._transform = transform
        self._zip_paths = zip_paths
        self._prefetch_threads = prefetch_threads
        self._pool: ThreadPoolExecutor | None = None
        self._local: threading.local | None = None

        self.index: list[tuple[int, str]] = []
        for zi, zp in enumerate(zip_paths):
            with zipfile.ZipFile(zp) as zf:
                names: list[str] = []
                unsupported: set[int] = set()
                for info in zf.infolist():
                    if info.filename.lower().endswith(EXTS):
                        names.append(info.filename)
                        if info.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}:
                            unsupported.add(info.compress_type)
                if unsupported:
                    raise ValueError(f"{zp} uses unsupported compression: {unsupported}")
                self.index.extend((zi, n) for n in names)
            logger.info(f"Indexed {len(names)} images from {zp}")

    def __len__(self):
        return len(self.index)

    def _get_local(self) -> threading.local:
        self._reset_after_fork()
        if self._local is None:
            self._local = threading.local()
        return self._local

    def _get_zip(self, zip_idx: int) -> zipfile.ZipFile:
        local = self._get_local()
        handles = getattr(local, "handles", None)
        if handles is None:
            handles = {}
            local.handles = handles
        if zip_idx not in handles:
            handles[zip_idx] = zipfile.ZipFile(self._zip_paths[zip_idx])
        return handles[zip_idx]

    def _load_one(self, idx: int):
        zip_idx, name = self.index[idx]
        zf = self._get_zip(zip_idx)
        raw = zf.read(name)  # handles Stored or Deflate (any level) transparently
        with Image.open(io.BytesIO(raw)) as image:
            data = to_rgb(image)
        if self._transform:
            data = self._transform(data)
        return data

    def __getitem__(self, idx):
        return self._load_one(idx)


class ImageOnlyTarDataset(_ThreadedBatchMixin, torch.utils.data.Dataset):
    """Load RGB images from one or more uncompressed TAR archives.

    Member offsets are indexed once, then each thread reads through its own
    file handle. Compressed TAR files are rejected because direct reads need
    the stored member offsets.
    """

    def __init__(
        self,
        tar_paths: list[str],
        transform: Callable | None = None,
        prefetch_threads: int = DEFAULT_PREFETCH_THREAD,
    ):
        self._transform = transform
        self._tar_paths = tar_paths
        self._prefetch_threads = prefetch_threads
        self._pool: ThreadPoolExecutor | None = None
        self._local: threading.local | None = None

        self.index: list[tuple[int, int, int]] = []
        for ti, tp in enumerate(tar_paths):
            with tarfile.open(tp, "r:") as tf:  # "r:" rejects compressed tars
                count = 0
                for member in tf:
                    if member.isfile() and member.name.lower().endswith(EXTS):
                        self.index.append((ti, member.offset_data, member.size))
                        count += 1
            logger.info(f"Indexed {count} images from {tp}")

    def __len__(self):
        return len(self.index)

    def _get_local(self) -> threading.local:
        self._reset_after_fork()
        if self._local is None:
            self._local = threading.local()
        return self._local

    def _get_file(self, tar_idx: int):
        local = self._get_local()
        handles = getattr(local, "handles", None)
        if handles is None:
            handles = {}
            local.handles = handles
        if tar_idx not in handles:
            # Reuse a thread-local handle so seek/read pairs cannot race.
            handles[tar_idx] = open(self._tar_paths[tar_idx], "rb")  # noqa: SIM115
        return handles[tar_idx]

    def _load_one(self, idx: int):
        tar_idx, offset, size = self.index[idx]
        f = self._get_file(tar_idx)  # per-thread handle: no seek/read race
        f.seek(offset)
        raw = f.read(size)
        with Image.open(io.BytesIO(raw)) as image:
            data = to_rgb(image)
        if self._transform:
            data = self._transform(data)
        return data

    def __getitem__(self, idx):
        return self._load_one(idx)


class ImageOnlyDataset(torch.utils.data.Dataset):
    """Combine folder, TAR, and ZIP image sources into one dataset.

    Batched access is grouped by source and forwarded to each source's
    threaded ``__getitems__`` implementation, preserving the input order.
    """

    def __init__(
        self,
        root_dirs: list[str],
        transform: Callable | None = None,
        prefetch_threads: int = DEFAULT_PREFETCH_THREAD,
    ):
        self._transform = transform
        self.datasets: list[torch.utils.data.Dataset] = []
        for path in root_dirs:
            p = Path(path)
            if p.is_dir():
                self.datasets.append(ImageOnlyFolderDataset([path], transform, prefetch_threads))
            elif p.suffix.lower() == ".zip":
                self.datasets.append(ImageOnlyZipDataset([path], transform, prefetch_threads))
            elif p.suffix.lower() == ".tar":
                self.datasets.append(ImageOnlyTarDataset([path], transform, prefetch_threads))
            else:
                raise ValueError(f"Unsupported dataset path: {path}")

        self.dataset = torch.utils.data.ConcatDataset(self.datasets)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]

    def __getitems__(self, indices: list[int]):
        cumulative = self.dataset.cumulative_sizes
        grouped: dict[int, list[tuple[int, int]]] = {}
        for pos, idx in enumerate(indices):
            dataset_idx = bisect.bisect_right(cumulative, idx)
            local_idx = idx if dataset_idx == 0 else idx - cumulative[dataset_idx - 1]
            grouped.setdefault(dataset_idx, []).append((local_idx, pos))

        results: list = [None] * len(indices)
        for dataset_idx, pairs in grouped.items():
            sub_dataset = self.datasets[dataset_idx]
            local_indices = [p[0] for p in pairs]
            items = sub_dataset.__getitems__(local_indices)  # every sub-type now has one
            for (_, pos), item in zip(pairs, items):
                results[pos] = item
        return results


if __name__ == "__main__":
    import sys

    from components.utils.logger import configure_logger, logger

    if len(sys.argv) > 1:
        configure_logger("explore image-only-dataset")
        # Try to load the datasets with paths
        concated_paths = sys.argv[1]
        root_dirs = concated_paths.split(",")
        _ = ImageOnlyDataset(root_dirs=root_dirs, transform=None)
