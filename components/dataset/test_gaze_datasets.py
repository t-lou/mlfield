"""Basic tests of the gaze datasets on tiny synthetic copies of the GazeCapture / MPIIGaze file layouts.

Run from the repository root: ``python3 -m pytest components/dataset/test_gaze_datasets.py``.
"""

import json

import numpy as np
import pytest
import torch
from components.dataset.gaze_dataset import (
    GazeIndex,
    SampleFormat,
    build_gaze_dataset,
    face_grid_from_box,
    gaze_collate,
    scale_boxes,
)
from components.dataset.gazecapture_dataset import GazeCaptureDataset
from components.dataset.mpiigaze_dataset import (
    MPIIGazeDataset,
    _image_order,
    camera_target_to_screen_cm,
    eye_boxes_from_landmarks,
)
from components.gaze.itracker import ITracker, euclidean_loss
from components.gaze.itracker_config import ITrackerConfig
from PIL import Image

W, H = 128, 96  # frame size of the synthetic images
FACE_COLOR = (200, 50, 50)
SIZE = 64  # small crops keep the tests fast


def _frame(face_box) -> Image.Image:
    """Black frame with a solid colored face rectangle."""
    image = Image.new("RGB", (W, H))
    x, y, w, h = face_box
    image.paste(FACE_COLOR, (x, y, x + w, y + h))
    return image


# --------------------------------------------------------------------------------------------------
# synthetic GazeCapture: subjects 00002 (train, one invalid frame), 00003 (val), 00004 (test)
# --------------------------------------------------------------------------------------------------

GC_FACE = (20, 10, 80, 70)  # x, y, w, h in the frame
GC_LEFT_EYE = (10, 15, 20, 12)  # relative to the face box
GC_RIGHT_EYE = (45, 15, 20, 12)
GC_GRID = (6, 3, 12, 14)  # 1-indexed x, y and size on the 25x25 grid


def make_gazecapture(root, subjects: dict[str, str], frames: int = 4, invalid: dict[str, int] | None = None):
    invalid = invalid or {}
    for name, split in subjects.items():
        folder = root / name
        (folder / "frames").mkdir(parents=True)
        names = [f"{i:05d}.jpg" for i in range(frames)]
        for file_name in names:
            _frame(GC_FACE).save(folder / "frames" / file_name)

        def boxes(box, name=name):
            ok = [0 if i == invalid.get(name) else 1 for i in range(frames)]
            return {k: [v] * frames for k, v in zip("XYWH", box)} | {"IsValid": ok}

        files = {
            "frames": names,
            "appleFace": boxes(GC_FACE),
            "appleLeftEye": boxes(GC_LEFT_EYE),
            "appleRightEye": boxes(GC_RIGHT_EYE),
            "faceGrid": boxes(GC_GRID),
            "dotInfo": {
                "DotNum": list(range(frames)),
                "XPts": [0.0] * frames,
                "YPts": [0.0] * frames,
                "XCam": [0.5 * i for i in range(frames)],
                "YCam": [-3.0 - i for i in range(frames)],
                "Time": [0.1] * frames,
            },
            "screen": {"H": [568] * frames, "W": [320] * frames, "Orientation": [1] * frames},
            "info": {"TotalFrames": frames, "Dataset": split, "DeviceName": "iPhone 5s"},
        }
        for key, value in files.items():
            (folder / f"{key}.json").write_text(json.dumps(value))


@pytest.fixture
def gazecapture_root(tmp_path):
    root = tmp_path / "GazeCapture"
    make_gazecapture(root, {"00002": "train", "00003": "val", "00004": "test"}, invalid={"00002": 1})
    return root


# --------------------------------------------------------------------------------------------------
# synthetic MPIIGaze: participants p00 and p01 with two days each
# --------------------------------------------------------------------------------------------------

MPII_RIGHT_EYE_X, MPII_LEFT_EYE_X, MPII_EYE_Y = 54, 74, 40  # landmark anchor x of the physical right / left eye
MPII_TARGET_MM = (60.0, 30.0, 40.0)  # camera frame; unfolds to x = 6 cm, y = -hypot(3, 4) = -5 cm


def make_mpiigaze(root, days: dict[str, int]):
    """``days`` maps "p00/day01" to the number of images."""
    for day, count in days.items():
        folder = root / "Data" / "Original" / day
        folder.mkdir(parents=True)
        rows = []
        for i in range(count):
            _frame((20, 10, 80, 70)).save(folder / f"{i + 1:04d}.jpg")
            offsets = np.array([[-8, -2], [-4, -3], [0, -3], [4, -2], [0, 3], [-4, 2]], dtype=float)
            right = offsets + [MPII_RIGHT_EYE_X, MPII_EYE_Y]
            left = offsets + [MPII_LEFT_EYE_X, MPII_EYE_Y]
            landmarks = np.concatenate([right, left]).ravel()
            rows.append([*landmarks, 640, 360, *MPII_TARGET_MM, *np.zeros(6), *np.zeros(3), *np.zeros(3)])
        np.savetxt(folder / "annotation.txt", np.array(rows), fmt="%.3f")


@pytest.fixture
def mpiigaze_root(tmp_path):
    root = tmp_path / "MPIIGaze"
    make_mpiigaze(root, {"p00/day01": 3, "p00/day02": 2, "p01/day01": 3, "p01/day02": 2})
    return root


# --------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------


def test_scale_boxes_and_face_grid():
    boxes = scale_boxes(np.array([[10, 20, 40, 20]]), scale=2.0, square=True)
    assert boxes.tolist() == [[-10.0, -10.0, 80.0, 80.0]]
    # x: 32..96 of 128 px is cells 6.25..18.75, y: 24..72 of 96 px likewise; touched cells are 6..18 (13 each)
    grid = face_grid_from_box((32, 24, 64, 48), frame_w=128, frame_h=96, grid_size=25)
    assert grid.shape == (25, 25)
    assert grid[6:19, 6:19].min() == 1 and grid.sum() == 13 * 13
    assert face_grid_from_box((0, 0, 0.1, 0.1), 128, 96).sum() == 1  # tiny boxes still mark one cell


def test_mpii_unfold_target():
    xy = camera_target_to_screen_cm(np.array([MPII_TARGET_MM, [0.0, -30.0, 40.0]]))
    np.testing.assert_allclose(xy, [[6.0, -5.0], [0.0, 5.0]], atol=1e-5)  # below the camera is negative
    np.testing.assert_allclose(camera_target_to_screen_cm(np.array([MPII_TARGET_MM]), project="xy"), [[6.0, -3.0]])


def test_mpii_eye_landmarks_keep_their_annotated_groups():
    right = np.array([[0, 0], [1, 1], [2, 0], [8, 1], [9, 0], [10, 1]])
    left = right + [5, 2]
    a, b, valid = eye_boxes_from_landmarks(np.array([np.concatenate([right, left])]))
    np.testing.assert_array_equal(a[0], [0, 0, 10, 1])
    np.testing.assert_array_equal(b[0], [5, 2, 10, 1])
    assert valid[0]


# --------------------------------------------------------------------------------------------------
# GazeCapture
# --------------------------------------------------------------------------------------------------


def test_gazecapture_splits_and_invalid_frames(gazecapture_root):
    root = str(gazecapture_root)
    train = GazeCaptureDataset(root, "train")
    assert len(train) == 3  # one of four frames has IsValid == 0
    assert train.index.subjects == ["00002"]
    assert len(GazeCaptureDataset(root, "train", only_valid=False)) == 4
    assert len(GazeCaptureDataset(root, "val")) == 4 and len(GazeCaptureDataset(root, "test")) == 4
    assert len(GazeCaptureDataset(root, "all")) == 11
    assert len(GazeCaptureDataset(root, "all", max_subjects=2)) == 7
    with pytest.raises(ValueError):
        GazeCaptureDataset(root, "bogus")


def test_gazecapture_nested_and_direct_subjects(gazecapture_root):
    for name in ("00002", "00004"):
        subject = gazecapture_root / name
        temporary = gazecapture_root / f"tmp-{name}"
        subject.rename(temporary)
        subject.mkdir()
        temporary.rename(subject / name)

    ds = GazeCaptureDataset(str(gazecapture_root), "all")
    assert len(ds) == 11 and ds.index.subjects == ["00002", "00003", "00004"]
    assert [ds[i]["meta"]["subject"] for i in (0, 3, 7)] == ["00002", "00003", "00004"]
    assert len(GazeCaptureDataset(str(gazecapture_root), "train")) == 3
    assert len(GazeCaptureDataset(str(gazecapture_root), "test")) == 4
    assert len(GazeCaptureDataset(str(gazecapture_root), "all", max_subjects=2)) == 7


def test_gazecapture_sample(gazecapture_root):
    ds = GazeCaptureDataset(str(gazecapture_root), "val", SampleFormat(image_size=SIZE))
    sample = ds[2]
    for key in ("face", "left_eye", "right_eye"):
        assert sample[key].shape == (3, SIZE, SIZE) and sample[key].dtype == torch.uint8
    # the face box covers exactly the colored rectangle
    assert (sample["face"].float().mean((1, 2)) - torch.tensor(FACE_COLOR)).abs().max() < 2
    # eye boxes are shifted by the face position
    assert ds.index.left_eye_box[0].tolist() == [30.0, 25.0, 20.0, 12.0]
    assert ds.index.right_eye_box[0].tolist() == [65.0, 25.0, 20.0, 12.0]
    # 1-indexed grid (6, 3, 12, 14) is rows 2..15 and columns 5..16 when 0-indexed
    grid = sample["face_grid"]
    assert grid.shape == (25, 25) and grid.sum() == 12 * 14
    assert grid[2:16, 5:17].min() == 1 and grid[:2].sum() == 0
    np.testing.assert_allclose(sample["gaze"].numpy(), [1.0, -5.0])
    assert sample["meta"] == {
        "dataset": "gazecapture",
        "subject": "00003",
        "file": "00002.jpg",
        "orientation": 1,
        "dot_num": 2,
    }


def test_gazecapture_grid_follows_scaled_face_and_custom_grid(gazecapture_root):
    ds = GazeCaptureDataset(str(gazecapture_root), "val", SampleFormat(image_size=SIZE), face_scale=1.5)
    expected = face_grid_from_box(ds.index.face_box[0], W, H, 25)
    np.testing.assert_array_equal(ds[0]["face_grid"].numpy(), expected)
    ds = GazeCaptureDataset(str(gazecapture_root), "val", SampleFormat(image_size=SIZE, grid_size=10))
    expected = face_grid_from_box(ds.index.face_box[0], W, H, 10)
    np.testing.assert_array_equal(ds[0]["face_grid"].numpy(), expected)


def test_gazecapture_rejects_misaligned_annotations(gazecapture_root):
    path = gazecapture_root / "00003" / "dotInfo.json"
    data = json.loads(path.read_text())
    data["YCam"].pop()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="dots.YCam"):
        GazeCaptureDataset(str(gazecapture_root), "val")


def test_float_format_is_normalized(gazecapture_root):
    ds = GazeCaptureDataset(str(gazecapture_root), "val", SampleFormat(image_size=SIZE, return_uint8=False))
    face = ds[0]["face"]
    assert face.dtype == torch.float32
    expected = (torch.tensor(FACE_COLOR) / 255.0 - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor(
        [0.229, 0.224, 0.225]
    )
    assert torch.allclose(face.mean((1, 2)), expected, atol=0.05)


# --------------------------------------------------------------------------------------------------
# MPIIGaze
# --------------------------------------------------------------------------------------------------


def test_mpiigaze_sample(mpiigaze_root):
    ds = MPIIGazeDataset(str(mpiigaze_root), sample_format=SampleFormat(image_size=SIZE))
    assert len(ds) == 10 and ds.index.subjects == ["p00", "p01"]
    sample = ds[0]
    for key in ("face", "left_eye", "right_eye"):
        assert sample[key].shape == (3, SIZE, SIZE)
    assert sample["face_grid"].shape == (25, 25) and 0 < sample["face_grid"].sum() < 625
    np.testing.assert_allclose(sample["gaze"].numpy(), [6.0, -5.0], atol=1e-5)
    assert sample["meta"]["dataset"] == "mpiigaze" and sample["meta"]["subject"] == "p00"
    assert sample["meta"]["screen_x"] == 640.0
    # physical left eye is the one on the right side of the image
    assert ds.index.left_eye_box[0, 0] > ds.index.right_eye_box[0, 0]
    left_center = ds.index.left_eye_box[0, 0] + ds.index.left_eye_box[0, 2] / 2
    assert abs(left_center - (MPII_LEFT_EYE_X - 2)) < 1  # landmark offsets span x - 8 .. x + 4


def test_mpiigaze_leave_one_out_and_root_resolution(mpiigaze_root):
    root = str(mpiigaze_root)
    train = MPIIGazeDataset(root, "train", held_out=["p01"])
    test = MPIIGazeDataset(root, "test", held_out=["p01"])
    assert train.index.subjects == ["p00"] and test.index.subjects == ["p01"]
    assert len(train) + len(test) == 10
    assert len(MPIIGazeDataset(str(mpiigaze_root / "Data" / "Original"))) == 10  # Original folder as root
    assert len(MPIIGazeDataset(str(mpiigaze_root.parent))) == 10  # extracted MPIIGaze folder
    with pytest.raises(ValueError):
        MPIIGazeDataset(root, "train")  # no official split: held_out is required
    with pytest.raises(ValueError):
        MPIIGazeDataset(root, "test", held_out=["p99"])


def test_mpiigaze_skips_mismatching_day(tmp_path):
    root = tmp_path / "MPIIGaze"
    make_mpiigaze(root, {"p00/day01": 3, "p00/day02": 2})
    (root / "Data" / "Original" / "p00" / "day02" / "0002.jpg").unlink()  # 1 image, 2 annotation rows
    assert len(MPIIGazeDataset(str(root))) == 3


def test_mpiigaze_image_order_is_numeric():
    names = ["10.jpg", "2.jpg", "0001.jpg", "b.jpg"]
    assert sorted(names, key=_image_order) == ["0001.jpg", "2.jpg", "10.jpg", "b.jpg"]


def test_mpiigaze_skips_day_with_landmarks_outside_images(tmp_path):
    root = tmp_path / "MPIIGaze"
    make_mpiigaze(root, {"p00/day01": 3, "p00/day02": 2})
    for path in (root / "Data" / "Original" / "p00" / "day02").glob("*.jpg"):
        Image.new("RGB", (30, 20)).save(path)  # crops: the landmarks (x ~ 50..80) do not fit
    ds = MPIIGazeDataset(str(root))
    assert len(ds) == 3 and set(ds.index.file_names.tolist()) == {b"0001.jpg", b"0002.jpg", b"0003.jpg"}
    assert ds.index.sources == [str(root / "Data" / "Original" / "p00" / "day01")]


def test_mpiigaze_held_out_may_be_a_single_name(mpiigaze_root):
    ds = MPIIGazeDataset(str(mpiigaze_root), "test", held_out="p01")
    assert ds.index.subjects == ["p01"] and len(ds) == 5


# --------------------------------------------------------------------------------------------------
# unified interface
# --------------------------------------------------------------------------------------------------


def test_index_concat_and_select(gazecapture_root, mpiigaze_root):
    a = GazeCaptureDataset(str(gazecapture_root), "all").index
    assert len(a.select(np.arange(len(a)) % 2 == 0)) == 6
    with pytest.raises(ValueError):  # different extras cannot be mixed
        GazeIndex.concat([a, MPIIGazeDataset(str(mpiigaze_root)).index])


def test_factory_keys_and_concat_dataloader(gazecapture_root, mpiigaze_root):
    fmt = SampleFormat(image_size=SIZE)
    gc = build_gaze_dataset("GazeCapture", str(gazecapture_root), split="all", sample_format=fmt)
    mpii = build_gaze_dataset("mpii_gaze", str(mpiigaze_root), sample_format=fmt)
    assert isinstance(gc, GazeCaptureDataset) and isinstance(mpii, MPIIGazeDataset)
    assert len(set(mpii.keys())) == len(mpii) == 10  # file names repeat across days, keys do not
    with pytest.raises(ValueError):
        build_gaze_dataset("nope", "/tmp")

    both = torch.utils.data.ConcatDataset([gc, mpii])
    for workers in (0, 2):
        loader = torch.utils.data.DataLoader(both, batch_size=4, num_workers=workers, collate_fn=gaze_collate)
        batches = list(loader)
        assert sum(len(b["gaze"]) for b in batches) == 21
        batch = batches[0]
        assert batch["face"].shape == (4, 3, SIZE, SIZE) and batch["face_grid"].shape == (4, 25, 25)
        assert batch["gaze"].shape == (4, 2) and len(batch["meta"]["file"]) == 4
    mixed = gaze_collate([both[0], both[len(gc)]])  # one sample of each dataset: extras are None where absent
    assert mixed["meta"]["dataset"] == ["gazecapture", "mpiigaze"]
    assert mixed["meta"]["orientation"] == [1, None] and mixed["meta"]["screen_x"] == [None, 640.0]


def test_threaded_getitems_keeps_order(mpiigaze_root):
    ds = MPIIGazeDataset(str(mpiigaze_root), sample_format=SampleFormat(image_size=SIZE))
    items = ds.__getitems__([5, 1, 3])
    assert [i["meta"]["file"] for i in items] == [ds.meta(j)["file"] for j in (5, 1, 3)]


def test_itracker_trains_on_both_datasets(gazecapture_root, mpiigaze_root):
    fmt = SampleFormat(image_size=SIZE)
    both = torch.utils.data.ConcatDataset(
        [
            GazeCaptureDataset(str(gazecapture_root), "all", fmt),
            MPIIGazeDataset(str(mpiigaze_root), sample_format=fmt),
        ]
    )
    batch = gaze_collate([both[i] for i in (0, 4, 12, 20)])
    model = ITracker(ITrackerConfig(image_size=SIZE))
    pred = model.forward_batch(batch)
    assert pred.shape == (4, 2)
    loss = euclidean_loss(pred, batch["gaze"])
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
