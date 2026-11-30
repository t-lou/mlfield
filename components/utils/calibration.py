from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from components.utils.logger import logger

# A2D2 sensor views are expressed with vehicle-like axes: x forward (for a camera the optical axis), y left, z up.
# The OpenCV camera axes (x right = image u, y down = image v, z forward) written in those axes are the columns of
# this matrix: p_view = _VIEW_FROM_CV @ p_cv.
_VIEW_FROM_CV = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)


def _orthonormalize(rotation: np.ndarray) -> np.ndarray:
    """Closest proper rotation (the A2D2 view axes are only normalized, not exactly orthogonal)."""
    u, _, vt = np.linalg.svd(rotation)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


@dataclass
class PinholeCamera:
    """Pinhole camera for geometry code (numpy only). The camera frame is OpenCV: x right, y down, z forward.

    K are intrinsics in pixels of an image of size ``image_hw`` (continuous pixel coordinates, the first pixel
    spans [0, 1)); ``vehicle_from_camera`` maps camera coordinates to vehicle coordinates: X_veh = R @ X_cam + t.
    """

    K: np.ndarray
    vehicle_from_camera: np.ndarray
    image_hw: tuple[int, int]

    def project(self, points_vehicle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(N, 3) vehicle-frame points -> pixel coordinates (N, 2) and depth (N,) along the optical axis."""
        pose = self.vehicle_from_camera
        xc = (np.asarray(points_vehicle, dtype=np.float64) - pose[:3, 3]) @ pose[:3, :3]
        z = xc[:, 2]
        zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
        k = self.K.astype(np.float64)
        y = xc[:, 1] / zs
        u = k[0, 0] * xc[:, 0] / zs + k[0, 1] * y + k[0, 2]
        v = k[1, 1] * y + k[1, 2]
        return np.stack([u, v], axis=-1), z


@dataclass
class SensorPose:
    name: str
    origin: np.ndarray
    x_axis: np.ndarray
    y_axis: np.ndarray
    z_axis: np.ndarray
    vehicle_from_sensor: np.ndarray
    sensor_from_vehicle: np.ndarray
    # axes convention of the sensor frame: "flu" = x forward, y left, z up (A2D2 views), "opencv" = x right, y down,
    # z forward. Geometry code reads it instead of guessing.
    axes: str = "flu"


@dataclass
class SensorCalibration:
    name: str
    pose: SensorPose
    intrinsic: np.ndarray | None = None
    distortion: np.ndarray | None = None
    resolution: tuple[int, int] | None = None

    # ---- pinhole geometry for the multimodal model (additive; nothing above changes) ----------------------------
    @property
    def has_pinhole(self) -> bool:
        return self.intrinsic is not None and self.resolution is not None

    def intrinsic_for(
        self, image_hw: tuple[int, int] | None = None, crop_xy: tuple[float, float] = (0.0, 0.0)
    ) -> np.ndarray:
        """Intrinsics for the image the model actually sees.

        ``image_hw`` is the (H, W) of the model input after an aspect-preserving or per-axis *resize of the whole
        calibrated image* (default: the calibrated ``resolution``); ``crop_xy`` is the top-left corner of a crop taken
        from the resized image, in resized pixels. ``intrinsic`` belongs to the undistorted images (CamMatrix).
        """
        if self.intrinsic is None or self.resolution is None:
            raise ValueError(f"Calibration '{self.name}' has no intrinsics / resolution (not a camera).")
        h0, w0 = self.resolution
        h, w = (h0, w0) if image_hw is None else (int(image_hw[0]), int(image_hw[1]))
        sx, sy = w / w0, h / h0
        k = np.asarray(self.intrinsic, dtype=np.float64).reshape(3, 3).copy()
        k[0, :] *= sx
        k[1, :] *= sy
        k[0, 2] -= crop_xy[0]
        k[1, 2] -= crop_xy[1]
        return k.astype(np.float32)

    def vehicle_from_camera(self) -> np.ndarray:
        """4x4 camera -> vehicle transform with OpenCV camera axes and an exactly orthonormal rotation."""
        pose = self.pose
        transform = np.asarray(pose.vehicle_from_sensor, dtype=np.float64).copy()
        rotation = _orthonormalize(transform[:3, :3])
        if pose.axes == "flu":
            rotation = rotation @ _VIEW_FROM_CV
        elif pose.axes != "opencv":
            raise ValueError(f"Unsupported sensor axes '{pose.axes}'. Expected 'flu' or 'opencv'.")
        transform[:3, :3] = rotation
        return transform

    def to_pinhole(
        self, image_hw: tuple[int, int] | None = None, crop_xy: tuple[float, float] = (0.0, 0.0)
    ) -> PinholeCamera:
        """Pinhole camera (OpenCV camera frame, vehicle-frame pose, intrinsics for ``image_hw``)."""
        h0, w0 = self.resolution if self.resolution is not None else (None, None)
        hw = (h0, w0) if image_hw is None else (int(image_hw[0]), int(image_hw[1]))
        return PinholeCamera(self.intrinsic_for(hw, crop_xy), self.vehicle_from_camera(), tuple(hw))


@dataclass
class CamsLidarsCalibration:
    camera: SensorCalibration
    lidar: SensorCalibration
    lidar_to_camera: np.ndarray
    camera_to_lidar: np.ndarray


def _build_pose_from_view(name: str, view: dict[str, Any]) -> SensorPose:
    origin = np.asarray(view["origin"], dtype=np.float64)
    x_axis = np.asarray(view["x-axis"], dtype=np.float64)
    y_axis = np.asarray(view["y-axis"], dtype=np.float64)

    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)
    z_axis = np.cross(x_axis, y_axis)
    z_axis = z_axis / np.linalg.norm(z_axis)

    rotation = np.stack([x_axis, y_axis, z_axis], axis=1)
    vehicle_from_sensor = np.eye(4, dtype=np.float64)
    vehicle_from_sensor[:3, :3] = rotation
    vehicle_from_sensor[:3, 3] = origin
    sensor_from_vehicle = np.linalg.inv(vehicle_from_sensor)

    return SensorPose(
        name=name,
        origin=origin,
        x_axis=x_axis,
        y_axis=y_axis,
        z_axis=z_axis,
        vehicle_from_sensor=vehicle_from_sensor,
        sensor_from_vehicle=sensor_from_vehicle,
    )


def _load_camera_info(name: str, info: dict[str, Any]) -> SensorCalibration:
    view = info.get("view") or info.get("view_")
    if view is None:
        raise ValueError(f"Camera calibration for '{name}' missing view information.")

    pose = _build_pose_from_view(name=name, view=view)
    intrinsic = np.asarray(info["CamMatrix"], dtype=np.float32)
    distortion = np.asarray(info.get("Distortion", []), dtype=np.float32).reshape(-1)
    resolution_raw = info.get("Resolution")
    if resolution_raw is None or len(resolution_raw) != 2:
        raise ValueError(f"Camera calibration for '{name}' missing Resolution.")

    resolution = (int(resolution_raw[1]), int(resolution_raw[0]))
    return SensorCalibration(
        name=name,
        pose=pose,
        intrinsic=intrinsic,
        distortion=distortion,
        resolution=resolution,
    )


def _load_lidar_info(name: str, info: dict[str, Any]) -> SensorCalibration:
    view = info.get("view")
    if view is None:
        raise ValueError(f"LIDAR calibration for '{name}' missing view information.")

    pose = _build_pose_from_view(name=name, view=view)
    return SensorCalibration(name=name, pose=pose)


def load_sensor_calibration(path: Path, sensor_name: str, sensor_type: str = "camera") -> SensorCalibration:
    """Load a single sensor calibration relative to the vehicle frame.

    This is the single-sensor API that should be used by standalone encoders. The
    vehicle-frame pose is stored on the sensor itself and remains independent from
    any front-lidar reference.
    """
    if not path.exists():
        raise FileNotFoundError(f"Calibration file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    sensor_kind = sensor_type.lower()
    if sensor_kind == "camera":
        sensors = data.get("cameras")
        if sensors is None:
            raise ValueError("Calibration JSON must contain a 'cameras' section.")
        sensor_info = sensors.get(sensor_name)
        if sensor_info is None:
            raise KeyError(f"Camera '{sensor_name}' not found in calibration file.")
        return _load_camera_info(sensor_name, sensor_info)

    if sensor_kind == "lidar":
        logger.warning("A2D2 dataset lidar data doesn't seem to fit the raw calibration, use with caution")
        sensors = data.get("lidars")
        if sensors is None:
            raise ValueError("Calibration JSON must contain a 'lidars' section.")
        sensor_info = sensors.get(sensor_name)
        if sensor_info is None:
            raise KeyError(f"LIDAR '{sensor_name}' not found in calibration file.")
        return _load_lidar_info(sensor_name, sensor_info)

    raise ValueError(f"Unsupported sensor type '{sensor_type}'. Expected 'camera' or 'lidar'.")


def load_camera_pinhole(
    path: Path,
    sensor_name: str = "front_center",
    image_hw: tuple[int, int] | None = None,
    crop_xy: tuple[float, float] = (0.0, 0.0),
) -> PinholeCamera:
    """Camera calibration of ``sensor_name`` as a PinholeCamera for the image size the model sees."""
    return load_sensor_calibration(path, sensor_name, "camera").to_pinhole(image_hw, crop_xy)


def load_cams_lidars_calibration(
    path: Path,
    camera_name: str = "front_center",
    lidar_name: str = "front_center",
) -> CamsLidarsCalibration:
    if not path.exists():
        raise FileNotFoundError(f"Calibration file not found: {path}")

    camera_calib = load_sensor_calibration(path=path, sensor_name=camera_name, sensor_type="camera")
    lidar_calib = load_sensor_calibration(path=path, sensor_name=lidar_name, sensor_type="lidar")

    # Both sensor poses are expressed in the vehicle frame, so the transform between
    # them is the usual sensor-to-sensor composition from the common reference.
    lidar_to_camera = camera_calib.pose.sensor_from_vehicle @ lidar_calib.pose.vehicle_from_sensor
    camera_to_lidar = np.linalg.inv(lidar_to_camera)

    return CamsLidarsCalibration(
        camera=camera_calib,
        lidar=lidar_calib,
        lidar_to_camera=lidar_to_camera.astype(np.float32),
        camera_to_lidar=camera_to_lidar.astype(np.float32),
    )
