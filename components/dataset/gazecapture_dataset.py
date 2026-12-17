"""GazeCapture (Krafka et al., "Eye Tracking for Everyone", CVPR 2016) as a ``GazeDataset``.

Expected layout, as in the official release (https://github.com/CSAILVision/GazeCapture):

    <root>/<subject>/frames/00000.jpg ...        one folder per recording session (e.g. 00002)
    <root>/<subject>/{frames,appleFace,appleLeftEye,appleRightEye,dotInfo,faceGrid,screen,info}.json

The Kaggle layout ``<root>/<subject>/<subject>/...`` is also supported.

* ``appleFace``: box in frame pixels. ``appleLeftEye`` / ``appleRightEye``: boxes relative to the face box,
  so the face offset is added here. "Left" is the physical left eye (right side of the image).
* ``dotInfo`` ``XCam`` / ``YCam``: dot position in cm relative to the camera, used as is as the target.
* ``faceGrid``: 25x25 face box, 1-indexed in the files, converted to 0-indexed here.
* ``info.json`` ``Dataset``: "train" / "val" / "test". The split is per subject, never per frame.
* Frames are kept only if face, both eyes and the face grid were detected (``only_valid``).

Not verified against the real data (no copy was available while writing this): the sign of ``XCam``
relative to the image x axis, and how the official Matlab preprocessing enlarges the eye boxes.
"""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
from components.dataset.gaze_dataset import (
    SPLITS,
    GazeDataset,
    GazeIndex,
    SampleFormat,
    file_name_array,
    scale_boxes,
)
from components.dataset.image_only_dataset import DEFAULT_PREFETCH_THREAD
from components.utils.logger import logger


def _read_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _box(data: dict, n: int) -> np.ndarray:
    return np.stack([np.asarray(data[key][:n], dtype=np.float32) for key in ("X", "Y", "W", "H")], axis=1)


def _valid(data: dict, n: int) -> np.ndarray:
    return np.asarray(data["IsValid"][:n]).astype(bool)


def index_subject(
    subject_dir: Path,
    only_valid: bool = True,
    eye_scale: float = 1.0,
    face_scale: float = 1.0,
    square_eyes: bool = False,
) -> GazeIndex | None:
    """Index of one recording session; None if a required file is missing or no frame is usable."""
    try:
        frames = _read_json(subject_dir / "frames.json")
        face = _read_json(subject_dir / "appleFace.json")
        left = _read_json(subject_dir / "appleLeftEye.json")
        right = _read_json(subject_dir / "appleRightEye.json")
        grid = _read_json(subject_dir / "faceGrid.json")
        dots = _read_json(subject_dir / "dotInfo.json")
    except (OSError, json.JSONDecodeError) as error:
        logger.warning(f"Skipping GazeCapture subject {subject_dir.name}: {error}")
        return None
    screen_path = subject_dir / "screen.json"
    screen = _read_json(screen_path) if screen_path.exists() else None

    n = len(frames)
    fields = {
        **{
            f"{name}.{key}": values[key]
            for name, values in (("face", face), ("left", left), ("right", right), ("grid", grid))
            for key in ("X", "Y", "W", "H", "IsValid")
        },
        "dots.XCam": dots["XCam"],
        "dots.YCam": dots["YCam"],
    }
    if "DotNum" in dots:
        fields["dots.DotNum"] = dots["DotNum"]
    if screen:
        fields["screen.Orientation"] = screen["Orientation"]
    mismatch = [f"{name}={len(values)}" for name, values in fields.items() if len(values) != n]
    if mismatch:
        raise ValueError(f"{subject_dir}: expected {n} entries per field, got {', '.join(mismatch)}")
    face_box, grid_box = _box(face, n), _box(grid, n)
    left_box, right_box = _box(left, n), _box(right, n)
    left_box[:, :2] += face_box[:, :2]  # eye boxes are relative to the face box
    right_box[:, :2] += face_box[:, :2]
    grid_box[:, :2] -= 1  # 1-indexed in the files

    gaze = np.stack([np.asarray(dots["XCam"][:n]), np.asarray(dots["YCam"][:n])], axis=1).astype(np.float32)
    keep = np.isfinite(gaze).all(1)
    for box in (face_box, left_box, right_box):
        keep &= np.isfinite(box).all(1) & (box[:, 2:] > 0).all(1)
    if only_valid:
        keep &= _valid(face, n) & _valid(left, n) & _valid(right, n) & _valid(grid, n)
    grid_usable = np.isfinite(grid_box).all(1) & (grid_box[:, 2:] > 0).all(1)
    grid_box[~grid_usable] = -1
    if not keep.any():
        return None

    orientation = np.asarray(screen["Orientation"][:n], dtype=np.int8) if screen else np.zeros(n, np.int8)
    if face_scale != 1.0:
        grid_box[:] = -1  # the released grid describes the unscaled face box
    index = GazeIndex(
        sources=[str(subject_dir / "frames")],
        subjects=[subject_dir.name],
        source_idx=np.zeros(n, np.int32),
        subject_idx=np.zeros(n, np.int32),
        file_names=file_name_array(frames[:n]),
        face_box=scale_boxes(face_box, face_scale),
        left_eye_box=scale_boxes(left_box, eye_scale, square_eyes),
        right_eye_box=scale_boxes(right_box, eye_scale, square_eyes),
        face_grid=grid_box,
        gaze=gaze,
        extras={
            "orientation": orientation,
            "dot_num": np.asarray(dots.get("DotNum", [0] * n)[:n], dtype=np.int32),
        },
    )
    return index.select(keep)


class GazeCaptureDataset(GazeDataset):
    """GazeCapture frames of the subjects in ``split`` ("train", "val", "test" or "all")."""

    dataset_name = "gazecapture"

    def __init__(
        self,
        root: str,
        split: str = "train",
        sample_format: SampleFormat | None = None,
        transform: Callable[[dict], dict] | None = None,
        only_valid: bool = True,
        eye_scale: float = 1.0,
        face_scale: float = 1.0,
        square_eyes: bool = False,
        max_subjects: int | None = None,
        prefetch_threads: int = DEFAULT_PREFETCH_THREAD,
    ):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        root_path = Path(root)
        subject_dirs = []
        if root_path.is_dir():
            subject_dirs = sorted(p for p in root_path.iterdir() if p.is_dir() and p.name.isdigit())
            subject_dirs = [
                p / p.name
                if (p / p.name).is_dir() and not (p / "info.json").exists() and not (p / "frames.json").exists()
                else p
                for p in subject_dirs
            ]
        if not subject_dirs:
            raise FileNotFoundError(f"No GazeCapture subject folders (e.g. 00002) found in {root}")

        parts = []
        for subject_dir in subject_dirs:
            if split != "all":
                try:
                    if _read_json(subject_dir / "info.json").get("Dataset") != split:
                        continue
                except (OSError, json.JSONDecodeError) as error:
                    logger.warning(f"Skipping GazeCapture subject {subject_dir.name}: {error}")
                    continue
            part = index_subject(subject_dir, only_valid, eye_scale, face_scale, square_eyes)
            if part is not None:
                parts.append(part)
            if max_subjects and len(parts) >= max_subjects:
                break
        index = GazeIndex.concat(parts)
        logger.info(f"GazeCapture {split}: {len(index)} frames from {len(index.subjects)} subjects in {root}")
        super().__init__(index, sample_format, transform, prefetch_threads)
