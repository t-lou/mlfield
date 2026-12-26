"""COCO-like detection dataset with optional instance masks and person keypoints.

Efficiency notes (why this file looks the way it does):

- The annotation JSON is parsed once into a handful of flat numpy arrays (boxes, category indices, areas,
  crowd flags, per-image offsets, file names) and the parsed JSON is dropped. A ``pycocotools.COCO`` object
  holds millions of small Python objects; DataLoader workers are forked, and Python's reference counting
  writes to every object it touches, so each worker gradually duplicates the whole index (several GB for
  COCO train with a handful of workers). Flat numpy arrays are never written to and stay shared.
- The index is cached as ``.npz`` next to the annotation file (or in ``cache_dir`` / ``~/.cache``), so
  later runs skip the JSON parsing entirely.
- Optional segmentations are stored as packed JSON bytes and decoded per sample; person keypoints
  are joined by annotation ID into flat arrays. Detection-only runs do not load either payload.
- ``pycocotools.COCO`` is still available as the lazy ``dataset.coco`` property (e.g. for COCOeval in the
  main process); it is only loaded when accessed and is never sent to the workers.
- Images are decoded with PIL using JPEG draft mode (DCT-domain downscaling for images much larger than the
  target size), resized in uint8 and converted with ``pil_to_tensor`` (no float conversion on the CPU).
- ``return_uint8=True`` returns uint8 CHW tensors and leaves ``/255`` + ImageNet normalization to the
  consumer (ideally on the GPU): 4x less CPU work, 4x less inter-process and host-to-device traffic.
"""

import hashlib
import json
import os
from collections.abc import Callable
from enum import Enum
from functools import cached_property
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.v2 import functional as TF

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_INDEX_VERSION = 2


class Mode(Enum):
    YOLO = "yolo"
    DETR = "detr"


def _build_index(
    ann_file: Path, *, include_masks: bool = False, include_keypoints: bool = False
) -> dict[str, np.ndarray]:
    """Parse a COCO annotation file into flat numpy arrays (annotations grouped per image, file order kept)."""
    with open(ann_file, encoding="utf-8") as f:
        data = json.load(f)

    images = data.get("images", [])
    image_ids = np.array([image["id"] for image in images], dtype=np.int64)
    file_names = np.array([image["file_name"].encode("utf-8") for image in images], dtype=np.bytes_)
    category_ids = np.array(sorted(category["id"] for category in data.get("categories", [])), dtype=np.int64)

    annotations = data.get("annotations", [])
    position = {image_id: index for index, image_id in enumerate(image_ids.tolist())}
    ann_image = np.array([position.get(a["image_id"], -1) for a in annotations], dtype=np.int64)
    ann_bbox = np.array([a["bbox"] for a in annotations], dtype=np.float32).reshape(-1, 4)
    ann_category = np.array([a["category_id"] for a in annotations], dtype=np.int64)
    ann_area = np.array([a.get("area", 0.0) for a in annotations], dtype=np.float32)
    ann_iscrowd = np.array([a.get("iscrowd", 0) for a in annotations], dtype=np.uint8)

    # category id -> contiguous index, -1 for ids that are not in "categories"
    if len(category_ids):
        slot = np.searchsorted(category_ids, ann_category).clip(max=len(category_ids) - 1)
        ann_category_index = np.where(category_ids[slot] == ann_category, slot, -1)
    else:
        ann_category_index = np.full_like(ann_category, -1)

    # group per image, keeping the annotation order of the file (as pycocotools does)
    valid = ann_image >= 0
    order = np.flatnonzero(valid)[np.argsort(ann_image[valid], kind="stable")]
    counts = np.bincount(ann_image[order], minlength=len(image_ids))
    offsets = np.zeros(len(image_ids) + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])

    index = {
        "image_ids": image_ids,
        "file_names": file_names,
        "category_ids": category_ids,
        "offsets": offsets,
        "ann_bbox": ann_bbox[order],
        "ann_category_index": ann_category_index[order].astype(np.int32),
        "ann_area": ann_area[order],
        "ann_iscrowd": ann_iscrowd[order],
        "ann_ids": np.array([a.get("id", -1) for a in annotations], dtype=np.int64)[order],
    }
    if include_masks:
        index["image_sizes"] = np.array([[image["height"], image["width"]] for image in images], dtype=np.int64)
        segments = [json.dumps(annotations[i]["segmentation"]).encode("utf-8") for i in order]
        index["segmentation_offsets"] = np.concatenate(
            [np.zeros(1, dtype=np.int64), np.cumsum([len(segment) for segment in segments], dtype=np.int64)]
        )
        index["segmentation_data"] = np.frombuffer(b"".join(segments), dtype=np.uint8)
    if include_keypoints:
        index["ann_keypoints"] = np.array([a["keypoints"] for a in annotations], dtype=np.float32).reshape(-1, 17, 3)[
            order
        ]
        index["ann_num_keypoints"] = np.array([a["num_keypoints"] for a in annotations], dtype=np.int64)[order]
    return index


def _index_cache_candidates(
    ann_file: Path, cache_dir: str | os.PathLike | None, *, include_masks: bool = False, include_keypoints: bool = False
) -> list[Path]:
    stat = ann_file.stat()
    key = hashlib.sha1(
        f"{ann_file.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|{_INDEX_VERSION}|{include_masks}|{include_keypoints}".encode()
    ).hexdigest()[:16]
    name = f".{ann_file.stem}.{key}.index.npz"
    if cache_dir is not None:
        return [Path(cache_dir) / name]
    return [ann_file.parent / name, Path.home() / ".cache" / "coco_like_index" / name]


def load_annotation_index(
    ann_file: str | os.PathLike,
    cache_dir: str | os.PathLike | None = None,
    *,
    include_masks: bool = False,
    include_keypoints: bool = False,
) -> dict[str, np.ndarray]:
    """Flat annotation index of a COCO json, cached as .npz (first writable cache location wins)."""
    ann_file = Path(ann_file)
    candidates = _index_cache_candidates(
        ann_file, cache_dir, include_masks=include_masks, include_keypoints=include_keypoints
    )
    for path in candidates:
        if path.exists():
            try:
                with np.load(path, allow_pickle=False) as cached:
                    return {key: cached[key] for key in cached.files}
            except (OSError, ValueError, KeyError):
                pass  # corrupt / partial cache, rebuild below

    index = _build_index(ann_file, include_masks=include_masks, include_keypoints=include_keypoints)
    for path in candidates:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp.npz")
            np.savez(tmp_path, **index)
            tmp_path.replace(path)
            break
        except OSError:
            continue  # read-only dataset directory etc., try the next location
    return index


class COCOLikeDetectionDataset(Dataset):
    """
    COCO dataset wrapper for object detection.
    Handles loading images and annotations from COCO format.
    """

    def __init__(
        self,
        coco_root: str,
        split: str = "train",
        image_size: int | None = 640,
        mode: Mode = Mode.YOLO,
        yolo_transform: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
        return_uint8: bool = False,
        cache_dir: str | None = None,
        detr_transform: Callable[[torch.Tensor, dict[str, torch.Tensor]], tuple[torch.Tensor, dict[str, torch.Tensor]]]
        | None = None,
        include_masks: bool = False,
        include_keypoints: bool = False,
        mask_size: int | None = None,
    ):
        """
        By default only object boxes are loaded; ``include_masks`` / ``include_keypoints`` add the other tasks.

        Args:
            coco_root: Root directory containing train2017, val2017, annotations
            split: "train" or "val"
            image_size: Target image size for model input. Required for YOLO mode.
                In DETR mode, pass None to keep each image at its original size
                (canonical DETR-style), or an int to resize to a fixed square
                (simplified, YOLO-like) — boxes/areas are scaled to match either way.
            yolo_transform: Optional joint transform of the image tensor and normalized YOLO targets,
                applied before ImageNet normalization. It receives a uint8 image if ``return_uint8`` is True,
                otherwise a float image in [0, 1] (as before).
            return_uint8: Return uint8 (3, H, W) images without normalization; the consumer applies
                ``/255`` and the ImageNet normalization (see ``IMAGENET_MEAN`` / ``IMAGENET_STD``), ideally on
                the GPU. False keeps the previous behavior (normalized float32).
            cache_dir: Where to cache the parsed annotation index (default: next to the annotation file,
                falling back to ``~/.cache/coco_like_index``).
            detr_transform: Joint image and absolute-XYWH target transform, DETR mode only.
                Applied before normalization, with the same image dtype convention as yolo_transform.
                When multi-task targets are enabled, it must also transform/filter masks and keypoints
                jointly with boxes (including swapping left/right keypoints on horizontal flips).
            include_masks: Add uint8 binary ``masks`` (N, H, W), decoded from instance polygons or RLE.
                DETR mode: image resolution. YOLO mode: ``mask_size`` x ``mask_size``.
            include_keypoints: Join ``person_keypoints_{split}2017.json`` to instances by annotation ID.
                Add float32 ``keypoints`` (N, 17, 3) with COCO visibility flags unchanged, and int64
                ``num_keypoints`` (N,). x/y are image pixels in DETR mode and normalized to [0, 1] in
                YOLO mode. Objects without keypoint annotations have zeros; filter by ``num_keypoints > 0``
                for pose supervision. All 80 classes remain.
            mask_size: YOLO mode with ``include_masks`` only: side length of the returned masks (default
                ``image_size``). Polygons are rasterized directly at this size.

        In YOLO mode the targets are a (N, 5) tensor when only boxes are loaded. With masks or keypoints they
        are a dict with ``boxes`` (N, 5), bool ``iscrowd`` (N,) and the enabled entries, all in the same
        instance order. ``yolo_transform`` cannot be combined with the dict form yet.
        """
        if mode == Mode.YOLO:
            assert image_size is not None, "In YOLO mode the image size is necessary."
        elif yolo_transform is not None:
            raise ValueError("yolo_transform is only supported in YOLO mode")
        if detr_transform is not None and mode != Mode.DETR:
            raise ValueError("detr_transform is only supported in DETR mode")
        if (include_masks or include_keypoints) and yolo_transform is not None:
            raise ValueError("yolo_transform only transforms boxes; it cannot be used with masks or keypoints yet")
        if mask_size is not None and (mode != Mode.YOLO or not include_masks):
            raise ValueError("mask_size needs YOLO mode and include_masks")

        self.image_size = image_size
        self.split = split
        self.mode = mode
        self.yolo_transform = yolo_transform
        self.detr_transform = detr_transform
        self.return_uint8 = return_uint8
        self.include_masks = include_masks
        self.include_keypoints = include_keypoints
        self.mask_size = mask_size if mask_size is not None else image_size

        self.image_dir = os.path.join(coco_root, f"{split}2017")
        self.ann_file = os.path.join(coco_root, "annotations", f"instances_{split}2017.json")

        index = load_annotation_index(self.ann_file, cache_dir, include_masks=include_masks)
        self.image_ids = index["image_ids"]  # numpy int64 array, same order as the json "images" list
        self._file_names = index["file_names"]
        self._offsets = index["offsets"]
        self._ann_bbox = index["ann_bbox"]
        self._ann_category_index = index["ann_category_index"]
        self._ann_area = index["ann_area"]
        self._ann_iscrowd = index["ann_iscrowd"]
        self._ann_ids = index["ann_ids"]
        if include_masks:
            self._image_sizes = index["image_sizes"]
            self._segmentation_offsets = index["segmentation_offsets"]
            self._segmentation_data = index["segmentation_data"]
        if include_keypoints:
            self.keypoints_ann_file = os.path.join(coco_root, "annotations", f"person_keypoints_{split}2017.json")
        # COCO category IDs are sparse/non-contiguous, so map them to [0, num_classes-1].
        self.category_ids = index["category_ids"].tolist()
        self.category_id_to_index = {category_id: i for i, category_id in enumerate(self.category_ids)}
        if include_keypoints:
            self._ann_keypoints, self._ann_num_keypoints = self._load_keypoints(cache_dir)

        self._mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    def _load_keypoints(self, cache_dir: str | None) -> tuple[np.ndarray, np.ndarray]:
        """Join pose annotations by ID, not per-image order or bounding-box coordinates."""
        pose = load_annotation_index(self.keypoints_ann_file, cache_dir, include_keypoints=True)
        instance_ids = self._ann_ids
        if (instance_ids < 0).any() or len(np.unique(instance_ids)) != len(instance_ids):
            raise ValueError("Instance annotation IDs must be unique to join person keypoints")
        pose_ids = pose["ann_ids"]
        if len(np.unique(pose_ids)) != len(pose_ids):
            raise ValueError("Person keypoint annotation IDs must be unique")
        keypoints = np.zeros((len(instance_ids), 17, 3), dtype=np.float32)
        counts = np.zeros(len(instance_ids), dtype=np.int64)
        order = np.argsort(instance_ids)
        slots = np.searchsorted(instance_ids[order], pose_ids)
        if len(pose_ids):
            if (slots >= len(instance_ids)).any() or not np.array_equal(instance_ids[order[slots]], pose_ids):
                raise ValueError("Person keypoint annotation IDs must match instance annotation IDs")
            matched = order[slots]
            pose_image_ids = np.repeat(pose["image_ids"], np.diff(pose["offsets"]))
            instance_image_ids = np.repeat(self.image_ids, np.diff(self._offsets))
            instance_categories = self._ann_category_index[matched]
            pose_categories = pose["ann_category_index"]
            if (
                (instance_categories < 0).any()
                or (pose_categories < 0).any()
                or not np.array_equal(instance_image_ids[matched], pose_image_ids)
                or not np.array_equal(
                    np.array(self.category_ids)[instance_categories], pose["category_ids"][pose_categories]
                )
            ):
                raise ValueError("Person keypoint image/category IDs must match instance annotations")
            keypoints[matched] = pose["ann_keypoints"]
            counts[matched] = pose["ann_num_keypoints"]
        return keypoints, counts

    @cached_property
    def coco(self):
        """The pycocotools API object, loaded lazily (only needed for e.g. COCOeval, never in the workers)."""
        from pycocotools.coco import COCO

        return COCO(self.ann_file)

    def __getstate__(self):
        # never ship a loaded COCO object to workers (matters for the "spawn" start method)
        state = self.__dict__.copy()
        state.pop("coco", None)
        return state

    def __len__(self):
        return len(self.image_ids)

    def get_category_indices(self, index: int) -> list[int]:
        """Return unique contiguous class indices without decoding the image."""
        start, end = int(self._offsets[index]), int(self._offsets[index + 1])
        labels = np.unique(self._ann_category_index[start:end])
        if (labels < 0).any():
            raise ValueError(f"Image {int(self.image_ids[index])} contains an unknown category ID")
        return labels.tolist()

    def _load_image(self, path: str) -> tuple[torch.Tensor, int, int]:
        """uint8 (3, H, W) image (resized if ``image_size`` is set) and its original width / height."""
        with Image.open(path) as img:
            orig_w, orig_h = img.size
            if self.image_size is not None:
                # JPEG only: let libjpeg decode at a reduced scale (1/2, 1/4, 1/8) that is still >= the target
                # size in both dimensions. A no-op for images that are not much larger than the target.
                img.draft("RGB", (self.image_size, self.image_size))
            img = img.convert("RGB")
            if self.image_size is not None and img.size != (self.image_size, self.image_size):
                img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
            return TF.pil_to_tensor(img), orig_w, orig_h

    def _normalize(self, img: torch.Tensor) -> torch.Tensor:
        if img.dtype == torch.uint8:
            img = TF.to_dtype(img, torch.float32, scale=True)
        return (img - self._mean) / self._std

    def get_annotations(self, idx: int) -> dict[str, np.ndarray]:
        """Raw annotations in original pixels, including enabled masks/keypoints (boxes are XYWH)."""
        start, end = int(self._offsets[idx]), int(self._offsets[idx + 1])
        annotations = {
            "boxes": self._ann_bbox[start:end],
            "labels": self._ann_category_index[start:end],
            "area": self._ann_area[start:end],
            "iscrowd": self._ann_iscrowd[start:end].astype(bool),
        }
        if self.include_masks:
            height, width = self._image_sizes[idx]
            annotations["masks"] = self._decode_masks(start, end, int(height), int(width))
        if self.include_keypoints:
            annotations["keypoints"] = self._ann_keypoints[start:end]
            annotations["num_keypoints"] = self._ann_num_keypoints[start:end]
        return annotations

    def _decode_masks(
        self, start: int, end: int, height: int, width: int, size: tuple[int, int] | None = None
    ) -> np.ndarray:
        """Masks of the annotations [start, end) of a (height, width) image, optionally at ``size`` (h, w).

        Polygons are scaled and rasterized directly at the output size (much cheaper than full resolution);
        RLE (crowd regions) is decoded at full size and resized with nearest-neighbor sampling.
        """
        from pycocotools import mask as mask_utils

        out_h, out_w = size if size is not None else (height, width)
        masks = np.zeros((end - start, out_h, out_w), dtype=np.uint8)
        for i, annotation in enumerate(range(start, end)):
            left, right = self._segmentation_offsets[annotation : annotation + 2]
            segmentation = json.loads(self._segmentation_data[left:right].tobytes())
            if isinstance(segmentation, list):
                if not segmentation:
                    continue  # COCO permits an empty segmentation.
                if (out_h, out_w) != (height, width):
                    scale = np.array([out_w / width, out_h / height])
                    segmentation = [(np.reshape(part, (-1, 2)) * scale).ravel().tolist() for part in segmentation]
                masks[i] = mask_utils.decode(mask_utils.merge(mask_utils.frPyObjects(segmentation, out_h, out_w)))
                continue
            if isinstance(segmentation["counts"], list):
                segmentation = mask_utils.frPyObjects(segmentation, height, width)
            mask = mask_utils.decode(segmentation)
            if mask.shape != (out_h, out_w):
                mask = np.asarray(Image.fromarray(mask).resize((out_w, out_h), Image.NEAREST))
            masks[i] = mask
        return masks

    def image_path(self, idx: int) -> str:
        return os.path.join(self.image_dir, self._file_names[idx].decode("utf-8"))

    def load_image(self, idx: int) -> tuple[torch.Tensor, int, int]:
        """Load an image without reading its annotations, returning uint8 pixels and original size."""
        return self._load_image(self.image_path(idx))

    def _format_multitask(self, start: int, end: int, orig_w: int, orig_h: int) -> dict[str, torch.Tensor]:
        targets = {}
        height = orig_h if self.image_size is None else self.image_size
        width = orig_w if self.image_size is None else self.image_size
        if self.include_masks:
            masks = torch.from_numpy(self._decode_masks(start, end, orig_h, orig_w))
            if self.image_size is not None and len(masks):
                masks = TF.resize(masks, [height, width], interpolation=TF.InterpolationMode.NEAREST)
            targets["masks"] = masks.reshape(-1, height, width)
        if self.include_keypoints:
            keypoints = self._ann_keypoints[start:end].copy()
            keypoints[:, :, :2] *= np.array([width / orig_w, height / orig_h], dtype=np.float32)
            keypoints[keypoints[:, :, 2] == 0] = 0
            targets["keypoints"] = torch.from_numpy(keypoints)
            targets["num_keypoints"] = torch.from_numpy(self._ann_num_keypoints[start:end].copy())
        return targets

    def __getitem__(self, idx):
        img_id = int(self.image_ids[idx])
        img, orig_w, orig_h = self.load_image(idx)

        start, end = int(self._offsets[idx]), int(self._offsets[idx + 1])
        if self.mode == Mode.YOLO:
            targets = self._format_yolo(start, end, orig_w, orig_h)
            if self.include_masks or self.include_keypoints:
                targets = self._format_yolo_multitask(targets, start, end, orig_w, orig_h)
        else:
            targets = self._format_detr(start, end, img_id, orig_w, orig_h)
            targets.update(self._format_multitask(start, end, orig_w, orig_h))

        if self.yolo_transform is not None:
            if not self.return_uint8:
                img = TF.to_dtype(img, torch.float32, scale=True)  # previous behavior: transform in [0, 1] float
            img, targets = self.yolo_transform(img, targets)
        if self.detr_transform is not None:
            if not self.return_uint8:
                img = TF.to_dtype(img, torch.float32, scale=True)
            img, targets = self.detr_transform(img, targets)

        if not self.return_uint8:
            img = self._normalize(img)
        return img, targets, img_id

    def _format_yolo(self, start, end, orig_w, orig_h):
        """Return YOLO-style normalized center-based boxes (n, 5): [x_center, y_center, w, h, class_id].

        The image is resized to a square, so normalizing by the original size equals normalizing by the
        resized one. Very small objects (area < 1) and unknown categories are skipped, and, when only boxes are
        loaded, crowd regions.
        """
        bbox = self._ann_bbox[start:end]
        class_index = self._ann_category_index[start:end]
        keep = self._yolo_keep(start, end)
        if not (self.include_masks or self.include_keypoints):
            # crowd regions are not objects; the dict form keeps them and flags them as ``iscrowd``
            keep = keep & (self._ann_iscrowd[start:end] == 0)
        if not keep.any():
            return torch.zeros((0, 5))
        x, y, w, h = bbox[keep].T
        width, height = float(max(orig_w, 1)), float(max(orig_h, 1))
        targets = np.stack(
            [(x + w / 2) / width, (y + h / 2) / height, w / width, h / height, class_index[keep]], axis=1
        ).astype(np.float32)
        return torch.from_numpy(targets)

    def _yolo_keep(self, start, end) -> np.ndarray:
        """Annotations used in YOLO mode; boxes, masks and keypoints must all be filtered by this."""
        return (self._ann_area[start:end] >= 1) & (self._ann_category_index[start:end] >= 0)

    def _format_yolo_multitask(self, boxes, start, end, orig_w, orig_h) -> dict[str, torch.Tensor]:
        keep = self._yolo_keep(start, end)
        targets = {"boxes": boxes, "iscrowd": torch.from_numpy(self._ann_iscrowd[start:end][keep].astype(bool))}
        if self.include_masks:
            size = (self.mask_size, self.mask_size)
            # skipped annotations are not decoded
            masks = [self._decode_masks(start + i, start + i + 1, orig_h, orig_w, size) for i in np.flatnonzero(keep)]
            stacked = np.concatenate(masks) if masks else np.zeros((0, *size), dtype=np.uint8)
            targets["masks"] = torch.from_numpy(stacked)
        if self.include_keypoints:
            keypoints = self._ann_keypoints[start:end][keep].copy()
            keypoints[:, :, :2] /= np.array([max(orig_w, 1), max(orig_h, 1)], dtype=np.float32)
            keypoints[keypoints[:, :, 2] == 0] = 0
            targets["keypoints"] = torch.from_numpy(keypoints)
            targets["num_keypoints"] = torch.from_numpy(self._ann_num_keypoints[start:end][keep])
        return targets

    def _format_detr(self, start, end, img_id, orig_w, orig_h):
        """Return DETR-style absolute XYWH + metadata.

        If self.image_size is None, boxes/areas are left in the original image's
        pixel coordinates (canonical DETR-style, no resizing). If self.image_size
        is set, boxes/areas are scaled to match the resized (image_size, image_size)
        image returned by __getitem__.
        """
        if self.image_size is not None:
            scale_x = self.image_size / max(orig_w, 1)
            scale_y = self.image_size / max(orig_h, 1)
        else:
            scale_x = scale_y = 1.0

        labels = self._ann_category_index[start:end].astype(np.int64)
        if (labels < 0).any():
            raise KeyError(f"Image {img_id} has annotations with a category id that is not in 'categories'")
        boxes = self._ann_bbox[start:end] * np.array([scale_x, scale_y, scale_x, scale_y], dtype=np.float32)

        return {
            "boxes": torch.from_numpy(boxes.astype(np.float32)).reshape(-1, 4),
            "labels": torch.from_numpy(labels),
            "image_id": torch.tensor([img_id]),
            "area": torch.from_numpy((self._ann_area[start:end] * (scale_x * scale_y)).astype(np.float32)),
            "iscrowd": torch.from_numpy(self._ann_iscrowd[start:end].astype(np.int64)),
        }
