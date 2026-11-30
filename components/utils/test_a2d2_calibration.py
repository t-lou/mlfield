"""A2D2-style calibration JSON -> old loader -> new pinhole geometry. Run from /home/claude/work_int (stub tree with the real loader)."""

import json
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/claude/work_int")
from components.utils.calibration import load_camera_pinhole, load_sensor_calibration

pass
from components.mmperc.fusion.camera_geometry import CameraCalib, calib_from_sensor_calibration

W, H = 1920, 1208
K = [[1687.0, 0, 965.0], [0, 1783.0, 604.0], [0, 0, 1]]
# camera 1.5 m forward / 0.3 m left / 1.2 m up, optical axis = vehicle x, image-right = -y (right), image-down = -z
view = {
    "origin": [1.5, 0.3, 1.2],
    "x-axis": [1.0, 0.002, 0.001],
    "y-axis": [-0.001, 1.0, 0.003],
}  # slightly non-orthogonal
cfg = {
    "cameras": {
        "front_center": {
            "view": view,
            "CamMatrix": K,
            "CamMatrixOriginal": K,
            "Resolution": [W, H],
            "Distortion": [0, 0, 0, 0, 0],
            "Lens": "Telecam",
        }
    },
    "lidars": {},
}
p = Path(tempfile.mkdtemp()) / "cal.json"
p.write_text(json.dumps(cfg))

cal = load_sensor_calibration(p, "front_center")
assert cal.resolution == (H, W), cal.resolution  # loader swaps [W,H] -> (H,W)
assert cal.pose.axes == "flu" and cal.has_pinhole


def check(cam, hw, crop=(0, 0), s=(1, 1)):
    # point 10 m ahead, 2 m to the left, at camera height -> left of centre, same row as cy
    pts = np.array([[11.5, 2.3, 1.2], [11.5, -2.7, 1.2], [11.5, 0.3, 3.2]])
    uv, z = cam.project(pts)
    kk = cam.K
    assert (z > 0).all()
    assert uv[0, 0] > kk[0, 2] and uv[1, 0] < kk[0, 2], uv  # +y (left) -> larger... see below
    return uv


# y is LEFT in the view frame, image u grows to the right -> a point to the left must have SMALLER u
cam = cal.to_pinhole()
uv, z = cam.project(np.array([[11.5, 2.3, 1.2], [11.5, -2.7, 1.2], [11.5, 0.3, 3.2]]))
assert uv[0, 0] < K[0][2] < uv[1, 0], uv  # left point left of cx, right point right of cx
assert abs(uv[0, 1] - K[1][1] * 0 - K[1][2]) < 6, uv  # same height -> row ~ cy (small tilt tolerated)
assert uv[2, 1] < K[1][2], uv  # point above -> smaller v
np.testing.assert_allclose(z, 10.0, atol=0.1)
R = cam.vehicle_from_camera[:3, :3]
np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)  # orthonormalized despite sloppy axes

# resize + crop: projection of the same world points must scale / shift consistently
hw = (604, 960)
cam_s = cal.to_pinhole(hw)
uv_s, _ = cam_s.project(np.array([[11.5, 2.3, 1.2], [11.5, -2.7, 1.2]]))
np.testing.assert_allclose(uv_s, uv[:2] * 0.5, atol=1e-6)
cam_c = cal.to_pinhole(hw, crop_xy=(100, 50))
uv_c, _ = cam_c.project(np.array([[11.5, 2.3, 1.2]]))
np.testing.assert_allclose(uv_c[0], uv_s[0] - [100, 50], atol=1e-6)

# torch bridge: auto axes + resolution, no warnings, agrees with the numpy side
with warnings.catch_warnings():
    warnings.simplefilter("error")
    cc = calib_from_sensor_calibration(cal, image_hw=hw)
assert isinstance(cc, CameraCalib) and cc.image_hw == hw
np.testing.assert_allclose(cc.K.numpy(), cam_s.K, rtol=1e-6)
np.testing.assert_allclose(cc.vehicle_from_cam.numpy(), cam_s.vehicle_from_camera, atol=1e-5)
uv_t, _ = cc.project_points(torch.tensor([[11.5, 2.3, 1.2]])) if hasattr(cc, "project_points") else (None, None)
if uv_t is not None:
    np.testing.assert_allclose(uv_t[0].numpy(), uv_s[0], atol=1e-2)

# old API untouched
assert cal.intrinsic.dtype == np.float32 and cal.pose.vehicle_from_sensor.shape == (4, 4)
assert load_camera_pinhole(p, "front_center", hw).image_hw == hw
print("A2D2 calibration tests OK")
