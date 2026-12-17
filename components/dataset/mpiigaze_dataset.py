"""MPIIGaze (Zhang et al., CVPR 2015 / TPAMI 2019) as a ``GazeDataset``.

Reads the ``Data/Original`` part of the release:

    <root>/Data/Original/p00/day01/0005.jpg ...      (the folder may also be given directly as ``root``)
    <root>/Data/Original/p00/day01/annotation.txt    one row of 41 numbers per image, in sorted file order

The parent of the ``MPIIGaze`` release folder can also be given as ``root``.

Columns of a row (0-indexed, from the dataset page): ``[0:24]`` detected eye landmarks in frame pixels,
``[24:26]`` on-screen gaze target, ``[26:29]`` 3D gaze target in camera coordinates, ``[29:35]`` head pose,
``[35:38]`` right and ``[38:41]`` left eye center in camera coordinates.

MPIIGaze has no face box and the standard release no mouth landmarks, so the iTracker inputs are *derived*:

* Eye boxes: bounding box of each eye's landmarks, enlarged by ``eye_scale`` to a square.
* Face box: a square from the eye centers (side ``face_scale`` x inter-eye distance, centered
  ``face_center_offset`` x inter-eye distance below the eye midpoint). A heuristic, not an annotation.
* Face grid: computed from that face box and the frame size when a sample is loaded.
* Target: the 3D gaze target (assumed mm, camera x right / y down / z forward) converted to cm in the screen
  plane relative to the camera, see ``camera_target_to_screen_cm``.

The 24 landmark values are 12 ``(x, y)`` pairs, six for each eye. The 3D target is in millimetres.
Images and annotation rows are paired through file names sorted by their number. A day whose
image count differs from its row count is skipped with a warning, and so is a day whose landmarks lie outside
the images (the release page calls the images "cropped" but gives the landmarks in "whole image" coordinates;
cropping with such landmarks would silently produce black patches). The "Normalized" 36x60 eye patches
contain no face and no frame, so they cannot provide the full iTracker input and are not supported.
"""

import io
import re
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from components.dataset.gaze_dataset import GazeDataset, GazeIndex, SampleFormat, file_name_array, scale_boxes
from components.dataset.image_only_dataset import DEFAULT_PREFETCH_THREAD
from components.utils.logger import logger
from PIL import Image

ANNOTATION_COLUMNS = 41
LANDMARKS = slice(0, 24)
SCREEN_TARGET = slice(24, 26)
GAZE_TARGET_3D = slice(26, 29)

_SUBJECT = re.compile(r"p\d+")
_SPLITS = ("train", "test", "all")


def camera_target_to_screen_cm(target: np.ndarray, unit_to_cm: float = 0.1, project: str = "unfold") -> np.ndarray:
    """``(N, 3)`` camera-frame points to ``(N, 2)`` cm ``(x right, y up)`` relative to the camera.

    ``"unfold"``: the screen is a plane through the camera, so the vertical offset is the in-plane distance
    ``hypot(y, z)`` (negative below the camera) and the screen tilt is folded into it. ``"xy"``: drop z.
    """
    x, y, z = (target[:, i].astype(np.float64) * unit_to_cm for i in range(3))
    if project == "xy":
        return np.stack([x, -y], axis=1).astype(np.float32)
    if project == "unfold":
        return np.stack([x, np.where(y >= 0, -1.0, 1.0) * np.hypot(y, z)], axis=1).astype(np.float32)
    raise ValueError(f"project must be 'unfold' or 'xy', got {project!r}")


def eye_boxes_from_landmarks(landmarks: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return physical right and left eye boxes from their six ordered landmarks."""
    if landmarks.ndim != 3 or landmarks.shape[1:] != (12, 2):
        raise ValueError(f"Expected (N, 12, 2) eye landmarks, got {landmarks.shape}")

    def bounding_box(points: np.ndarray) -> np.ndarray:
        x0, y0 = points.min(axis=1).T
        x1, y1 = points.max(axis=1).T
        return np.stack([x0, y0, x1 - x0, y1 - y0], axis=1)

    image_left = bounding_box(landmarks[:, :6])
    image_right = bounding_box(landmarks[:, 6:])
    valid = np.isfinite(landmarks).all((1, 2))
    valid &= (image_left[:, 2:] > 0).all(1) & (image_right[:, 2:] > 0).all(1)
    return image_left, image_right, valid


def face_boxes_from_eyes(
    image_left: np.ndarray, image_right: np.ndarray, face_scale: float, center_offset: float
) -> tuple[np.ndarray, np.ndarray]:
    """Heuristic square face boxes ``(N, 4)`` from two eye boxes, plus a validity mask (eyes apart)."""
    center_a = image_left[:, :2] + image_left[:, 2:] / 2
    center_b = image_right[:, :2] + image_right[:, 2:] / 2
    distance = np.linalg.norm(center_b - center_a, axis=1)
    middle = (center_a + center_b) / 2
    cx, cy = middle[:, 0], middle[:, 1] + center_offset * distance
    side = face_scale * distance
    boxes = np.stack([cx - side / 2, cy - side / 2, side, side], axis=1).astype(np.float32)
    return boxes, distance > 1.0


def _image_order(name: str) -> tuple[int, str]:
    """Sort key: numeric file names by number (``2.jpg`` < ``10.jpg``), others after them by name."""
    stem = Path(name).stem
    return (int(stem), name) if stem.isdigit() else (2**62, name)


def landmarks_fit_images(day_dir: Path, names: list[str], landmarks: np.ndarray, valid: np.ndarray) -> bool:
    """True if the eye landmarks lie inside the image for most of up to three sampled valid images.

    Only image headers are read. Small tolerance: landmark detectors may land a pixel outside the frame.
    """
    rows = np.flatnonzero(valid)
    picks = sorted({int(rows[0]), int(rows[len(rows) // 2]), int(rows[-1])})
    fits = 0
    for i in picks:
        with Image.open(day_dir / names[i]) as image:
            width, height = image.size
        x, y = landmarks[i, :, 0], landmarks[i, :, 1]
        fits += bool(x.min() >= -2 and y.min() >= -2 and x.max() <= width + 2 and y.max() <= height + 2)
    return fits * 2 > len(picks)


def _read_annotation(path: Path) -> np.ndarray:
    return np.loadtxt(io.StringIO(path.read_text().replace(",", " ")), ndmin=2)


def index_day(
    day_dir: Path,
    subject: str,
    eye_scale: float,
    face_scale: float,
    face_center_offset: float,
    unit_to_cm: float,
    project: str,
) -> GazeIndex | None:
    images = sorted((p.name for p in day_dir.glob("*.jpg")), key=_image_order)
    try:
        annotation = _read_annotation(day_dir / "annotation.txt")
    except (OSError, ValueError) as error:
        logger.warning(f"Skipping MPIIGaze {subject}/{day_dir.name}: {error}")
        return None
    if annotation.shape[0] != len(images) or annotation.shape[1] < ANNOTATION_COLUMNS:
        logger.warning(
            f"Skipping MPIIGaze {subject}/{day_dir.name}: {len(images)} images but annotation {annotation.shape}"
        )
        return None

    landmarks = annotation[:, LANDMARKS].reshape(len(images), -1, 2)
    image_left, image_right, valid = eye_boxes_from_landmarks(landmarks)
    face, apart = face_boxes_from_eyes(image_left, image_right, face_scale, face_center_offset)
    valid &= apart & np.isfinite(annotation[:, SCREEN_TARGET.start : GAZE_TARGET_3D.stop]).all(1)
    if not valid.any():
        return None
    if not landmarks_fit_images(day_dir, images, landmarks, valid):
        logger.warning(f"Skipping MPIIGaze {subject}/{day_dir.name}: eye landmarks lie outside the images")
        return None

    n = len(images)
    gaze = camera_target_to_screen_cm(annotation[:, GAZE_TARGET_3D], unit_to_cm, project)
    index = GazeIndex(
        sources=[str(day_dir)],
        subjects=[subject],
        source_idx=np.zeros(n, np.int32),
        subject_idx=np.zeros(n, np.int32),
        file_names=file_name_array(images),
        face_box=face,
        # "left" is the subject's physical left eye, which is on the right side of the image
        left_eye_box=scale_boxes(image_right, eye_scale, square=True),
        right_eye_box=scale_boxes(image_left, eye_scale, square=True),
        face_grid=np.full((n, 4), -1, np.float32),  # derive from the face box at load time
        gaze=gaze,
        extras={
            "screen_x": annotation[:, SCREEN_TARGET.start].astype(np.float32),
            "screen_y": annotation[:, SCREEN_TARGET.start + 1].astype(np.float32),
        },
    )
    return index.select(valid)


def _original_dir(root: Path) -> Path:
    for candidate in (root / "Data" / "Original", root / "Original", root, root / "MPIIGaze" / "Data" / "Original"):
        if candidate.is_dir() and any(c.is_dir() and _SUBJECT.fullmatch(c.name) for c in candidate.iterdir()):
            return candidate
    raise FileNotFoundError(f"No MPIIGaze participant folders (p00, p01, ...) found under {root}")


def _validate_geometry(eye_scale, face_scale, face_center_offset, target_unit_to_cm, project):
    if any(not np.isfinite(value) or value <= 0 for value in (eye_scale, face_scale, target_unit_to_cm)):
        raise ValueError("eye_scale, face_scale and target_unit_to_cm must be finite and positive")
    if not np.isfinite(face_center_offset):
        raise ValueError("face_center_offset must be finite")
    if project not in ("unfold", "xy"):
        raise ValueError(f"project must be 'unfold' or 'xy', got {project!r}")


class MPIIGazeDataset(GazeDataset):
    """MPIIGaze ``Original`` images of all participants, or a leave-out split by participant.

    ``split="all"`` uses everyone. ``"train"`` / ``"test"`` need ``held_out``, the participants that form
    the test set (e.g. ``["p00"]`` for leave-one-person-out); train is everyone else.
    """

    dataset_name = "mpiigaze"

    def __init__(
        self,
        root: str,
        split: str = "all",
        held_out: Sequence[str] | None = None,
        sample_format: SampleFormat | None = None,
        transform: Callable[[dict], dict] | None = None,
        eye_scale: float = 1.6,
        face_scale: float = 3.2,
        face_center_offset: float = 0.6,
        target_unit_to_cm: float = 0.1,
        project: str = "unfold",
        prefetch_threads: int = DEFAULT_PREFETCH_THREAD,
    ):
        if split not in _SPLITS:
            raise ValueError(f"split must be one of {_SPLITS}, got {split!r}")
        if split != "all" and not held_out:
            raise ValueError("MPIIGaze has no official split: pass held_out=[...] for split 'train' or 'test'")
        _validate_geometry(eye_scale, face_scale, face_center_offset, target_unit_to_cm, project)
        original = _original_dir(Path(root))
        subjects = sorted(c.name for c in original.iterdir() if c.is_dir() and _SUBJECT.fullmatch(c.name))
        if isinstance(held_out, str):  # a bare "p00" in a YAML file would otherwise become a set of characters
            held_out = [held_out]
        held = set(held_out or ())
        unknown = held - set(subjects)
        if unknown:
            raise ValueError(f"held_out participants not found: {sorted(unknown)}; available: {subjects}")
        if split == "train":
            subjects = [s for s in subjects if s not in held]
        elif split == "test":
            subjects = [s for s in subjects if s in held]

        parts = []
        for subject in subjects:
            for day_dir in sorted(p for p in (original / subject).iterdir() if p.is_dir()):
                part = index_day(
                    day_dir, subject, eye_scale, face_scale, face_center_offset, target_unit_to_cm, project
                )
                if part is not None:
                    parts.append(part)
        index = GazeIndex.concat(parts)
        logger.info(f"MPIIGaze {split}: {len(index)} images from {len(index.subjects)} participants in {root}")
        super().__init__(index, sample_format, transform, prefetch_threads)
