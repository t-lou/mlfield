import io
import json
import os
import tarfile
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import torch
from components.definitions.mmperc_params import MmpercParams
from components.mmperc.label.bev_labels import generate_bev_labels_bbox2d
from components.utils.image_utils import rescale_image
from PIL import Image
from torch.utils.data import Dataset


def _open_tar(path: Path) -> tarfile.TarFile:
    """Open a tar whose handle is kept by the caller (no context manager)."""
    return tarfile.open(path, mode="r")


class Split(Enum):
    TRAIN = "train"
    VAL = "val"
    FULL = "full"


def bev_collate(batch, params: MmpercParams):
    """
    Collate function for A2D2Dataset with fixed-size padded A2D2 tar data.
    """

    points = torch.stack([item["points"] for item in batch])  # (B, P, C)
    camera = torch.stack([item["camera"] for item in batch])  # (B, 3, H, W)
    semantics = torch.stack([item["semantics"] for item in batch])  # (B, H, W)
    gt_boxes = torch.stack([item["gt_boxes"] for item in batch])  # (B, M, 7)

    semantics_mapping_color = [item["semantics_mapping_color"] for item in batch]
    semantics_mapping_name = [item["semantics_mapping_name"] for item in batch]

    gt_boxes_list = [gt_boxes[i] for i in range(gt_boxes.shape[0])]
    heatmap_gt, reg_gt, mask_gt = generate_bev_labels_bbox2d(gt_boxes_list, mmperc_params=params)

    return {
        "points": points,
        "camera": camera,
        "semantics": semantics,
        "semantics_mapping_color": semantics_mapping_color,
        "semantics_mapping_name": semantics_mapping_name,
        "gt_boxes": gt_boxes,
        "heatmap_gt": heatmap_gt,
        "reg_gt": reg_gt,
        "mask_gt": mask_gt,
    }


# Camera, label and 3D box file of a frame, plus its LiDAR points.
_EXPECTED_EXTENSIONS = {"camera": ".png", "label": ".png", "label3D": ".json", "lidar": "npz"}


def _count_extensions(members: list[str]) -> dict[str, int]:
    counts = {".json": 0, ".png": 0, ".npz": 0}
    for p in members:
        for ext in counts:
            if p.endswith(ext):
                counts[ext] += 1
                break
    return counts


def _cluster_paths(members: list[str]) -> dict[str, dict[str, dict[str, str]]]:
    """Group the member paths by measurement time, frame and sensor type."""
    clustered: dict[str, dict[str, dict[str, str]]] = {}
    for p in members:
        _, timestamp0, sensor_type, _, filename = p.split("/")
        frame_id = filename.replace("_", ".").split(".")[-2]
        if p.endswith(_EXPECTED_EXTENSIONS[sensor_type]):  # Avoid loading additional data
            clustered.setdefault(timestamp0, {}).setdefault(frame_id, {})[sensor_type] = p
    return clustered


def _complete_frames(clustered: dict[str, dict[str, dict[str, str]]]) -> list[tuple[str, str]]:
    """(timestamp, frame id) of all frames, checking that each has every sensor type."""
    indexing = []
    for timestamp0, frames in clustered.items():
        for frame_id, entry in frames.items():
            assert all(k in entry for k in _EXPECTED_EXTENSIONS), (
                f"not all keys available in {timestamp0}/{frame_id}: {entry}"
            )
            indexing.append((timestamp0, frame_id))
    return indexing


def _split_indexing(indexing: list[tuple[str, str]], split: Split) -> list[tuple[str, str]]:
    """Shuffle (in place, fixed seed) and take the 80 / 20 train / val share, or all of it."""
    # Shuffle the indexing randomly to avoid bias from sequential data, with a fixed seed for reproducibility
    rng = np.random.RandomState(seed=42)
    rng.shuffle(indexing)

    assert split in (Split.TRAIN, Split.VAL, Split.FULL), f"Unknown split: {split}"
    train_size = int(0.8 * len(indexing))
    if split == Split.TRAIN:
        return indexing[:train_size]
    if split == Split.VAL:
        return indexing[train_size:]
    return indexing[:]


class A2D2Dataset(Dataset):
    """
    PyTorch Dataset for reading A2D2 directly from a tar archive.

    This is safe to use with DataLoader workers because each worker opens its
    own tar handle lazily. The main process only indexes the archive and then
    closes the temporary reader.
    """

    def __init__(self, params: MmpercParams, split: Split = Split.FULL):
        self.params = params
        self.path_tar = Path(params.path_data)
        self._name = "cam_front_center"
        self._root_parsing = "camera"
        self._tar = None
        self._tar_pid = -1
        # name -> (data offset, size) of every cam_front_center member, built once in the main process. Workers only
        # seek into the tar; they neither re-scan the archive nor do the O(n) name lookup of tarfile.extractfile(str).
        self._offsets: dict[str, tuple[int, int]] = {}
        self._members: frozenset[str] = frozenset()
        self.color_to_class: dict[tuple[int, int, int], int] = {}
        self.class_to_color: dict[int, tuple[int, int, int]] = {}
        self.class_to_name: dict[int, str] = {}

        if not self.path_tar.exists():
            raise RuntimeError(f"A2D2 tar archive not found: {self.path_tar}")

        self._init_archive(split)

        # Precompute a sorted (key, class) lookup table once, so per-item semantic
        # decoding can use a vectorized searchsorted instead of one full-image
        # comparison per class.
        self.color_key_to_class = {(r << 16) + (g << 8) + b: cid for (r, g, b), cid in self.color_to_class.items()}
        keys = np.array(list(self.color_key_to_class.keys()), dtype=np.uint32)
        classes = np.array(list(self.color_key_to_class.values()), dtype=np.uint8)
        order = np.argsort(keys)
        self._sorted_keys = keys[order]
        self._sorted_classes = classes[order]

    def _init_archive(self, split: Split) -> None:
        with tarfile.open(self.path_tar, mode="r") as tar:
            tar_members = tar.getmembers()
            all_members = [member.name for member in tar_members]
            self.color_to_class, self.class_to_color, self.class_to_name = self._load_semantic_mapping(tar, all_members)
            needle_offsets = f"/{self._name}/"
            self._offsets = {
                m.name: (m.offset_data, m.size)
                for m in tar_members
                if m.isfile() and m.name.count("/") == 4 and needle_offsets in m.name
            }
            del tar_members

        assert max(p.count("/") for p in all_members) == 4  # "path/start_time/sensor_type/sensor_name/filename"

        # Keep only cam_front_center members.
        needle = f"/{self._name}/"
        for ext, count in _count_extensions(all_members).items():
            print(f"Found {count} files with extension {ext} in {self.path_tar}")
        filtered_members = [p for p in all_members if p.count("/") == 4 and needle in p]

        self._members = frozenset(filtered_members)  # O(1) membership checks in _build_paths

        self.clustered_paths = _cluster_paths(filtered_members)
        self.indexing = _split_indexing(_complete_frames(self.clustered_paths), split)

    def _get_tar(self) -> tarfile.TarFile:
        pid = os.getpid()
        if self._tar is None or self._tar_pid != pid:
            # One handle per process. A forked DataLoader worker inherits the parent's open file with the SAME file
            # offset, so concurrent seek+read from several workers would return mixed-up bytes: always reopen after
            # a fork (the inherited handle is only dropped, not closed, to leave the parent's untouched).
            self._tar = _open_tar(self.path_tar)
            self._tar_pid = pid
        return self._tar

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_tar"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._tar = None

    def __len__(self) -> int:
        return len(self.indexing)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        timestamp0, frame_id = self.indexing[idx]
        frame = self._load_frame(self.clustered_paths[timestamp0][frame_id])

        points = torch.from_numpy(frame["points"]).float()
        camera = frame["camera"]
        # frame["semantics"] is a freshly allocated array owned only by this call,
        # so no defensive .clone() is needed here.
        semantics = torch.from_numpy(frame["semantics"])
        semantics = rescale_image(semantics, scale_factor=self.params.image_scale, is_label=True)
        # Map unknown/invalid pixels to the invalid class (num_sem_classes - 1 = 38)
        semantics[semantics >= self.params.num_sem_classes - 1] = self.params.num_sem_classes - 1
        gt_boxes = torch.from_numpy(frame["gt_boxes"]).float()

        return {
            "points": points,
            "camera": camera,
            "semantics": semantics,
            "semantics_mapping_color": list(self.class_to_color.items()),
            "semantics_mapping_name": list(self.class_to_name.items()),
            "gt_boxes": gt_boxes,
        }

    def __del__(self) -> None:
        try:
            if self._tar is not None:
                self._tar.close()
        except Exception:
            pass

    def find_fc_files(self) -> list[str]:
        """
        Find all front-center camera PNGs inside the tar.
        """
        fc_frames: list[str] = []

        for name in self._members:
            path = PurePosixPath(name)
            if len(path.parts) >= 4:
                sensor_type, cam_name = path.parts[2], path.parts[3]
                if sensor_type == self._root_parsing and cam_name == self._name and path.suffix.lower() == ".png":
                    fc_frames.append(name)

        return fc_frames

    def _read_member(self, path: PurePosixPath | str, what: str) -> bytes:
        """Raw bytes of a tar member by direct seek (offsets were indexed once at construction)."""
        entry = self._offsets.get(str(path))
        if entry is None:
            raise FileNotFoundError(f"{what} file {path} not found in tar")
        fileobj = self._get_tar().fileobj
        fileobj.seek(entry[0])
        data = fileobj.read(entry[1])
        if len(data) != entry[1]:
            raise OSError(f"Short read for {path}: expected {entry[1]} bytes, got {len(data)}")
        return data

    def load_img(self, path: PurePosixPath, mode: str) -> np.ndarray:
        with Image.open(io.BytesIO(self._read_member(path, "Image"))) as img:
            return np.array(img.convert(mode))

    def load_lidar(self, path: PurePosixPath) -> tuple[np.ndarray, np.ndarray]:
        # np.load on an .npz is lazy (zip member arrays are decompressed on access), so every array we need is pulled
        # out while the NpzFile is still open.
        with np.load(io.BytesIO(self._read_member(path, "LIDAR"))) as data:
            points = data["points"]
            reflectance = data["reflectance"][:, None]
            # float32: float16 has only 11 mantissa bits, i.e. 3 cm steps at 32-64 m and 6 cm beyond, which is
            # quantization noise of the same size as the sensor noise (the model converts to float32 anyway).
            arr = np.concatenate([points, reflectance], axis=1).astype(np.float32)
            timestamp = data["timestamp"]
            total = arr.shape[0]
            n = min(total, self.params.num_lidar_points)
            if total > n:
                # evenly spaced subsample instead of arr[:n]: the sweep is ordered, so cutting the tail would drop
                # whole sectors / one of the merged lidars systematically. Identical to before when total <= cap.
                keep = np.linspace(0, total - 1, n).round().astype(np.int64)
                arr, timestamp = arr[keep], timestamp[keep]

            padded = np.zeros((self.params.num_lidar_points, arr.shape[1]), dtype=arr.dtype)
            padded[:n] = arr[:n]

            padded_timestamp = np.zeros((self.params.num_lidar_points,), dtype=np.int64)
            padded_timestamp[:n] = timestamp[:n]

        return padded, padded_timestamp

    def load_boxes(self, path: PurePosixPath) -> np.ndarray:
        data = json.loads(self._read_member(path, "3D box"))

        boxes: list[list[float]] = [obj["center"] + obj["size"] + [obj["rot_angle"]] for obj in data.values()]

        padded = np.zeros((self.params.num_gt_boxes, 7), dtype=np.float32)
        n = min(len(boxes), self.params.num_gt_boxes)
        if n > 0:
            padded[:n] = np.array(boxes[:n], dtype=np.float32)

        return padded

    def _load_semantic_mapping(
        self, tar: tarfile.TarFile, members: list[str]
    ) -> tuple[dict[tuple[int, int, int], int], dict[int, tuple[int, int, int]], dict[int, str]]:
        json_candidates = [name for name in members if name.endswith("class_list.json")]
        if len(json_candidates) != 1:
            raise FileNotFoundError("A2D2 class_list.json not found in tar or multiple candidates found.")

        json_path = json_candidates[0]
        fileobj = tar.extractfile(json_path)
        if fileobj is None:
            raise FileNotFoundError(f"Could not extract {json_path}")

        with fileobj:
            data = json.load(fileobj)

        color_to_class: dict[tuple[int, int, int], int] = {}
        class_to_color: dict[int, tuple[int, int, int]] = {}
        class_to_name: dict[int, str] = {}

        for cid, (hex_color, name) in enumerate(data.items()):
            hex_color = hex_color.lstrip("#")
            rgb = tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
            color_to_class[rgb] = cid
            class_to_color[cid] = rgb
            class_to_name[cid] = name

        return color_to_class, class_to_color, class_to_name

    def convert_semantic_rgb_to_class(self, rgb_img: np.ndarray) -> np.ndarray:
        """
        Vectorized color -> class-id lookup.

        Instead of looping over every class and comparing against the full image
        (O(num_classes * H * W)), pack each pixel's RGB into one integer key and
        binary-search it against a precomputed sorted key table (O(H * W * log(num_classes))).
        """
        H, W, _ = rgb_img.shape
        flat = rgb_img.reshape(-1, 3).astype(np.uint32)
        keys = (flat[:, 0] << 16) + (flat[:, 1] << 8) + flat[:, 2]

        idx = np.searchsorted(self._sorted_keys, keys)
        idx = np.clip(idx, 0, len(self._sorted_keys) - 1)
        matched = self._sorted_keys[idx] == keys
        classes = np.where(matched, self._sorted_classes[idx], 255).astype(np.uint8)

        return classes.reshape(H, W)

    def _build_paths(self, fc_path: str) -> dict[str, PurePosixPath]:
        p = PurePosixPath(fc_path)
        parts = list(p.parts)
        if len(parts) < 4:
            raise ValueError(f"Unexpected frame path structure: {fc_path}")
        if parts[2] != self._root_parsing:
            raise ValueError(f"Expected camera path in position 2, got {parts[2]} from {fc_path}")

        def with_kind(kind: str, suffix: str) -> PurePosixPath:
            new = list(parts)
            new[2] = kind
            return PurePosixPath(*new).with_suffix(suffix)

        paths = {
            "camera": p,
            "lidar": with_kind("lidar", ".npz"),
            "semantics": with_kind("label", ".png"),
            "gt_boxes": with_kind("label3D", ".json"),
        }

        for key, path in paths.items():
            if str(path) not in self._members:  # frozenset membership -> O(1)
                msg = f"{key} file {path} not found in tar, expected paths:\n\t"
                msg += "\n\t".join([f"{k}: {v}" for k, v in paths.items()])
                raise FileNotFoundError(msg)

        return paths

    def _load_frame(self, paths: dict[str, str]) -> dict[str, np.ndarray]:
        # The paths are indexed with "camera", "label", "label3D", "lidar"
        sem_rgb = self.load_img(paths["label"], mode="RGB")
        sem_class = self.convert_semantic_rgb_to_class(sem_rgb)

        lidar_xyzi, lidar_timestamp = self.load_lidar(paths["lidar"])
        camera_img = self.load_img(paths["camera"], mode="RGB")

        camera = torch.from_numpy(camera_img).permute(2, 0, 1).float() / 255.0
        camera = rescale_image(camera, scale_factor=self.params.image_scale, is_label=False)

        return {
            "points": lidar_xyzi,
            "points_timestamp": lidar_timestamp,
            "camera": camera,
            "semantics": sem_class,
            "gt_boxes": self.load_boxes(paths["label3D"]),
        }
