import bisect
import io
import os
import tarfile
import threading
import zipfile
import zlib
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


def _decode(source, transform: Callable | None):
    """Open, convert to RGB and transform one image.

    A transform with a ``min_decode_size`` attribute lets JPEGs be decoded at 1/2, 1/4
    or 1/8 scale, as long as both sides stay at least that large.
    """
    with Image.open(source) as image:
        size = getattr(transform, "min_decode_size", None)
        if size:
            image.draft(image.mode, (size, size))
        data = to_rgb(image)
    return transform(data) if transform else data


def _open_binary(path: str | Path) -> io.BufferedReader:
    """Open a file whose handle is cached by the caller (no context manager)."""
    return open(path, "rb")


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

    def _get_local(self) -> threading.local:
        self._reset_after_fork()
        if self._local is None:
            self._local = threading.local()
        return self._local

    def _get_file(self, archive_idx: int):
        """Per-thread handle to ``self._archives[archive_idx]``, so seek/read cannot race."""
        local = self._get_local()
        handles = getattr(local, "handles", None)
        if handles is None:
            handles = local.handles = {}
        if archive_idx not in handles:
            handles[archive_idx] = _open_binary(self._archives[archive_idx])
        return handles[archive_idx]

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
        return _decode(img_path, self._transform)

    def __getitem__(self, idx):
        return self._load_one(idx)


class ImageOnlyZipDataset(_ThreadedBatchMixin, torch.utils.data.Dataset):
    """Load RGB images from one or more ZIP archives.

    Only stored and deflated, unencrypted entries are supported. The central directory
    is read once; afterwards only a compact offset table is needed, so reader threads
    and workers do not each hold a copy of it.
    """

    def __init__(
        self,
        zip_paths: list[str],
        transform: Callable | None = None,
        prefetch_threads: int = DEFAULT_PREFETCH_THREAD,
    ):
        self._transform = transform
        self._zip_paths = self._archives = zip_paths
        self._prefetch_threads = prefetch_threads
        self._pool: ThreadPoolExecutor | None = None
        self._local: threading.local | None = None

        self.names: list[str] = []
        rows: list[tuple[int, int, int, int, int]] = []
        for zi, zp in enumerate(zip_paths):
            with zipfile.ZipFile(zp) as zf:
                count = 0
                unsupported: set[int] = set()
                for info in zf.infolist():
                    if not info.filename.lower().endswith(EXTS):
                        continue
                    if info.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}:
                        unsupported.add(info.compress_type)
                    if info.flag_bits & 0x1:
                        raise ValueError(f"{zp} contains encrypted entries")
                    self.names.append(info.filename)
                    rows.append((zi, info.header_offset, info.compress_size, info.compress_type, info.CRC))
                    count += 1
                if unsupported:
                    raise ValueError(f"{zp} uses unsupported compression: {unsupported}")
            logger.info(f"Indexed {count} images from {zp}")
        # columns: archive, local header offset, compressed size, compression, CRC32
        self.index = np.array(rows, dtype=np.int64).reshape(-1, 5)

    def __len__(self):
        return len(self.index)

    def keys(self) -> list[str]:
        archives = [Path(p).name for p in self._zip_paths]
        return [f"{archives[i]}:{name}" for i, name in zip(self.index[:, 0].tolist(), self.names)]

    def _read(self, idx: int) -> bytes:
        zip_idx, offset, size, compression, crc = self.index[idx].tolist()
        f = self._get_file(zip_idx)
        f.seek(offset)
        header = f.read(30)
        if header[:4] != b"PK\x03\x04":
            raise zipfile.BadZipFile(f"Bad local header for {self.names[idx]}")
        # skip the file name and extra field, whose lengths end the fixed header
        f.seek(int.from_bytes(header[26:28], "little") + int.from_bytes(header[28:30], "little"), 1)
        raw = f.read(size)
        if compression == zipfile.ZIP_DEFLATED:
            raw = zlib.decompress(raw, -15)
        if zlib.crc32(raw) != crc:
            raise zipfile.BadZipFile(f"CRC mismatch for {self.names[idx]}")
        return raw

    def _load_one(self, idx: int):
        return _decode(io.BytesIO(self._read(idx)), self._transform)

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
        self._tar_paths = self._archives = tar_paths
        self._prefetch_threads = prefetch_threads
        self._pool: ThreadPoolExecutor | None = None
        self._local: threading.local | None = None

        rows: list[tuple[int, int, int]] = []
        for ti, tp in enumerate(tar_paths):
            with tarfile.open(tp, "r:") as tf:  # "r:" rejects compressed tars
                count = 0
                for member in tf:
                    tf.members = []  # tarfile otherwise keeps every header in memory
                    if member.isfile() and member.name.lower().endswith(EXTS):
                        rows.append((ti, member.offset_data, member.size))
                        count += 1
            logger.info(f"Indexed {count} images from {tp}")
        self.index = np.array(rows, dtype=np.int64).reshape(-1, 3)  # archive, offset, size

    def __len__(self):
        return len(self.index)

    def keys(self) -> list[str]:
        archives = [Path(p).name for p in self._tar_paths]
        return [f"{archives[i]}:{offset}:{size}" for i, offset, size in self.index.tolist()]

    def _load_one(self, idx: int):
        tar_idx, offset, size = self.index[idx].tolist()
        f = self._get_file(tar_idx)
        f.seek(offset)
        return _decode(io.BytesIO(f.read(size)), self._transform)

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
