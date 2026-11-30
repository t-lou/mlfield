from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from components.mmperc.fusion.perceiver_fusion import TokenSet

# =========================================================================== #
# Optional camera geometry for the multimodal fusion.
#
# Design rules
#   * Calibration is consumed ONLY here / in the fusion. The ViT backbone (and with it every SSL objective:
#     MAE, DINO, I-JEPA) never sees intrinsics or extrinsics.
#   * Everything is optional per camera and per sample: a camera without calibration is just a plain token
#     sequence with a 2D grid position, exactly as before.
#   * Geometry is expressed in angles and metres, not pixels. A 480p and a 4K camera that see the same scene
#     produce the same ray directions; they differ only in the angular footprint of a token, which is handed to
#     the fusion as a feature, so it can weigh a blurry camera less.
#
# Convention (check your loader against `project_points` once!)
#   camera frame: OpenCV, x right, y down, z forward; vehicle_from_cam maps camera -> vehicle coordinates:
#       X_vehicle = R @ X_cam + t
#   K are pinhole intrinsics in pixels of the image the feature map was computed from (after resize / crop, use
#   `CameraCalib.transformed`). Pixel coordinates are "continuous" (the first pixel spans [0, 1)); a calibration in
#   the OpenCV integer-centre convention differs by 0.5 px in cx, cy, which is far below one 14-16 px token.
#   If your sensor frame is not OpenCV (x forward, y left, z up is common), use `CameraCalib.from_sensor(...,
#   axes="flu")` and verify with `axes_inlier_fraction` on a real lidar sweep.
# =========================================================================== #

# OpenCV camera axes (x right, y down, z forward) expressed in x-forward / y-left / z-up sensor axes
_FLU_FROM_CV = torch.tensor([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


@dataclass(frozen=True)
class CameraCalib:
    K: Tensor  # (3, 3)
    vehicle_from_cam: Tensor  # (4, 4)
    image_hw: tuple[int, int]  # (H, W) of the image K refers to

    @staticmethod
    def from_params(
        fx: float, fy: float, cx: float, cy: float, vehicle_from_cam: Tensor, image_hw: tuple[int, int]
    ) -> CameraCalib:
        K = torch.tensor([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=torch.float32)
        return CameraCalib(K, torch.as_tensor(vehicle_from_cam, dtype=torch.float32), tuple(image_hw))

    @staticmethod
    def from_sensor(
        vehicle_from_sensor,
        K,
        image_hw: tuple[int, int],
        axes: Literal["opencv", "flu"] = "opencv",
    ) -> CameraCalib:
        """From a sensor pose (4x4, sensor -> vehicle) whose axes are `axes`, plus 3x3 intrinsics for `image_hw`."""
        T = torch.as_tensor(vehicle_from_sensor, dtype=torch.float32).clone()
        # calibration files often carry only normalized, not exactly orthogonal axes -> nearest proper rotation
        u, _, vh = torch.linalg.svd(T[:3, :3].double())
        R = u @ vh
        if torch.linalg.det(R) < 0:
            u[:, -1] = -u[:, -1]
            R = u @ vh
        T[:3, :3] = R.float()
        if axes == "flu":
            T[:3, :3] = T[:3, :3] @ _FLU_FROM_CV
        elif axes != "opencv":
            raise ValueError("axes must be 'opencv' or 'flu'")
        return CameraCalib(torch.as_tensor(K, dtype=torch.float32).reshape(3, 3), T, tuple(image_hw))

    def transformed(
        self,
        scale: tuple[float, float] = (1.0, 1.0),
        crop_xy: tuple[float, float] = (0.0, 0.0),
        new_hw: tuple[int, int] | None = None,
    ) -> CameraCalib:
        """Calibration of the image after `resize by scale (sx, sy)` and then `crop starting at crop_xy` (resized px)."""
        sx, sy = scale
        x0, y0 = crop_xy
        K = self.K.clone()
        K[0, 0] *= sx
        K[1, 1] *= sy
        K[0, 2] = K[0, 2] * sx - x0
        K[1, 2] = K[1, 2] * sy - y0
        if new_hw is None:
            new_hw = (round(self.image_hw[0] * sy), round(self.image_hw[1] * sx))
        return CameraCalib(K, self.vehicle_from_cam, tuple(new_hw))

    def to(self, device) -> CameraCalib:
        return CameraCalib(self.K.to(device), self.vehicle_from_cam.to(device), self.image_hw)


def project_points(calib: CameraCalib, points_vehicle: Tensor) -> tuple[Tensor, Tensor]:
    """(N, 3) vehicle-frame points -> pixel coordinates (N, 2) and depth (N,). Use it to sanity-check a loader."""
    R, t = calib.vehicle_from_cam[:3, :3], calib.vehicle_from_cam[:3, 3]
    xc = (points_vehicle - t) @ R  # R^T (X - t)
    z = xc[:, 2]
    zs = z.clamp(min=1e-6)
    K = calib.K
    uv = torch.stack([K[0, 0] * xc[:, 0] / zs + K[0, 2], K[1, 1] * xc[:, 1] / zs + K[1, 2]], dim=-1)
    return uv, z


def axes_inlier_fraction(vehicle_from_sensor, K, image_hw: tuple[int, int], points_vehicle: Tensor) -> dict[str, float]:
    """Fraction of vehicle-frame points (e.g. one lidar sweep) that project into the image, per axis convention.

    The right convention puts a plausible share of the scene (typically 5-40 %) in the camera's view; the wrong one
    almost nothing. Run it once per camera when wiring a new loader.
    """
    out = {}
    for axes in ("opencv", "flu"):
        calib = CameraCalib.from_sensor(vehicle_from_sensor, K, image_hw, axes)
        uv, z = project_points(calib, points_vehicle.float())
        H, W = image_hw
        ok = (z > 0.5) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        out[axes] = ok.float().mean().item()
    return out


def _lookup(obj, names):
    for n in names:
        if isinstance(obj, dict):
            if n in obj:
                return obj[n]
        elif hasattr(obj, n):
            return getattr(obj, n)
    return None


def _as_K(x) -> Tensor | None:
    if x is None:
        return None
    parts = [_lookup(x, [a]) for a in ("fx", "fy", "cx", "cy")]
    if all(q is not None for q in parts):
        fx, fy, cx, cy = (float(q) for q in parts)
        return torch.tensor([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    try:
        t = torch.as_tensor(x, dtype=torch.float32)
    except (TypeError, ValueError, RuntimeError):
        return None
    if t.numel() == 9:
        return t.reshape(3, 3)
    if t.numel() == 4:
        fx, fy, cx, cy = t.tolist()
        return torch.tensor([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    return None


def calib_from_sensor_calibration(
    calibration,
    image_hw: tuple[int, int],
    axes: Literal["opencv", "flu", "auto"] = "auto",
    intrinsics=None,
    calib_hw: tuple[int, int] | None = None,
) -> CameraCalib | None:
    """Best-effort bridge from a loaded sensor calibration (`.pose.vehicle_from_sensor` + intrinsics) to CameraCalib.

    intrinsics: explicit 3x3 matrix, (fx, fy, cx, cy) or an object/dict with those fields. If omitted the common
        attribute names (intrinsics / intrinsic / camera_matrix / cam_matrix / K ...) are searched on `calibration`.
    axes: axes convention of the pose. "auto" (default) uses `pose.axes` if present (the A2D2 loader sets "flu"),
        otherwise "opencv".
    calib_hw: (H, W) the intrinsics were calibrated for. If omitted, `calibration.resolution` ((H, W), as in
        SensorCalibration) or width/height style attributes are searched; if none exist K is assumed to refer to
        `image_hw` (a warning says so).
    Returns the calibration for `image_hw` (the image the backbone sees; K is rescaled by calib_hw -> image_hw),
    or None (with a warning) if no intrinsics can be found, in which case the camera is simply used without geometry.
    """
    pose = _lookup(calibration, ["pose"])
    T = _lookup(pose, ["vehicle_from_sensor"]) if pose is not None else None
    if T is None:
        warnings.warn("calibration has no pose.vehicle_from_sensor; camera geometry disabled for this camera")
        return None
    if axes == "auto":
        axes = _lookup(pose, ["axes"]) or "opencv"
    K = _as_K(intrinsics)
    if K is None:
        for holder in (calibration, _lookup(calibration, ["camera", "cam"]), _lookup(calibration, ["intrinsics"])):
            if holder is None:
                continue
            K = _as_K(_lookup(holder, ["intrinsics", "intrinsic", "camera_matrix", "cam_matrix", "CamMatrix", "K"]))
            if K is None and holder is not calibration:
                K = _as_K(holder)  # the holder itself carries fx, fy, cx, cy
            if K is not None:
                break
    if K is None:
        warnings.warn("no pinhole intrinsics found on the calibration; pass `intrinsics=`. Geometry disabled.")
        return None
    if calib_hw is None:
        res = _lookup(calibration, ["resolution"])
        if res is not None and len(res) == 2:
            calib_hw = (int(res[0]), int(res[1]))  # SensorCalibration.resolution is (H, W)
    if calib_hw is None:
        w = _lookup(calibration, ["width", "image_width"])
        h = _lookup(calibration, ["height", "image_height"])
        if w is not None and h is not None:
            calib_hw = (int(h), int(w))
        else:
            warnings.warn("calibration image size unknown: assuming the intrinsics refer to the model input size")
            calib_hw = tuple(image_hw)
    calib = CameraCalib.from_sensor(T, K, calib_hw, axes)
    if tuple(calib_hw) != tuple(image_hw):
        calib = calib.transformed(scale=(image_hw[1] / calib_hw[1], image_hw[0] / calib_hw[0]), new_hw=tuple(image_hw))
    return calib


def bev_cell_xy(
    bev_hw: tuple[int, int],
    extent: tuple[tuple[float, float], tuple[float, float]],
    layout: Literal["row_y_col_x", "row_x_col_y"] = "row_y_col_x",
) -> Tensor:
    """(H*W, 2) vehicle-frame (x, y) of every BEV cell centre in row-major map order.

    layout "row_y_col_x": rows run along y, columns along x (the layout of `scatter_points_to_bev`);
    "row_x_col_y": rows run along x, columns along y. extent = ((x_min, y_min), (x_max, y_max)).
    """
    H, W = bev_hw
    (x0, y0), (x1, y1) = extent
    if layout == "row_y_col_x":
        xs = x0 + (torch.arange(W, dtype=torch.float32) + 0.5) * (x1 - x0) / W
        ys = y0 + (torch.arange(H, dtype=torch.float32) + 0.5) * (y1 - y0) / H
        return torch.stack([xs.view(1, W).expand(H, W), ys.view(H, 1).expand(H, W)], -1).reshape(H * W, 2)
    if layout == "row_x_col_y":
        xs = x0 + (torch.arange(H, dtype=torch.float32) + 0.5) * (x1 - x0) / H
        ys = y0 + (torch.arange(W, dtype=torch.float32) + 0.5) * (y1 - y0) / W
        return torch.stack([xs.view(H, 1).expand(H, W), ys.view(1, W).expand(H, W)], -1).reshape(H * W, 2)
    raise ValueError("layout must be 'row_y_col_x' or 'row_x_col_y'")


@dataclass
class CameraGeometryConfig:
    """Options for calibration use in the multimodal model. Everything is optional; defaults change nothing at init."""

    enabled: bool = True
    sensor_axes: Literal["opencv", "flu", "auto"] = "auto"
    # pool camera tokens to about this angular size in radians (e.g. 0.03); None keeps the backbone's token grid.
    # Equalizes the token density of cameras with very different resolution / focal length.
    target_angle: float | None = None
    geo_dropout: float = 0.1  # per-sample probability to ignore the geometry in training (robustness to missing calib)
    geo_num_bands: int = 8
    geo_max_freq: float = 32.0
    # explicit calibration-driven camera -> BEV lifting (needs the BEV extent and map layout of the lidar branch)
    use_bev_sampler: bool = False
    bev_extent: tuple[tuple[float, float], tuple[float, float]] | None = None
    bev_layout: Literal["row_y_col_x", "row_x_col_y"] = "row_y_col_x"
    z_levels: tuple[float, ...] = (-0.5, 0.5, 1.5, 2.5)


def _unit_rays_cam(K: Tensor, u: Tensor, v: Tensor) -> Tensor:
    d = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], dim=-1)
    return F.normalize(d, dim=-1)


def _angle(a: Tensor, b: Tensor) -> Tensor:
    return torch.atan2(torch.linalg.cross(a, b).norm(dim=-1), (a * b).sum(-1))


def ray_features(
    calib: CameraCalib,
    grid_hw: tuple[int, int],
    patch_px: float | tuple[float, float],
    origin_scale: float = 5.0,
) -> Tensor:
    """Geometry feature for every token of an (h, w) grid whose cells are `patch_px` pixels of the calibrated image.

    Returns (h*w, 7), all roughly in [-1, 1] (ready for Fourier encoding):
      [0:3] unit ray direction in the vehicle frame
      [3:6] camera origin in the vehicle frame / origin_scale
      [6]   log2(angular footprint of the token / 0.01 rad) / 3   (how much of the world one token covers)
    """
    h, w = grid_hw
    px, py = (patch_px, patch_px) if not isinstance(patch_px, tuple) else patch_px
    K = calib.K.float()
    dev = K.device
    u = ((torch.arange(w, device=dev, dtype=torch.float32) + 0.5) * px).view(1, w).expand(h, w)
    v = ((torch.arange(h, device=dev, dtype=torch.float32) + 0.5) * py).view(h, 1).expand(h, w)

    d = _unit_rays_cam(K, u, v)  # (h, w, 3) camera frame
    ang_h = _angle(_unit_rays_cam(K, u - px / 2, v), _unit_rays_cam(K, u + px / 2, v))
    ang_v = _angle(_unit_rays_cam(K, u, v - py / 2), _unit_rays_cam(K, u, v + py / 2))
    foot = (ang_h * ang_v).sqrt()
    foot_feat = (torch.log2(foot / 0.01) / 3.0).clamp(-2.0, 2.0)

    pose = calib.vehicle_from_cam.float()
    d_veh = d @ pose[:3, :3].T
    origin = (pose[:3, 3] / origin_scale).view(1, 1, 3).expand(h, w, 3)
    return torch.cat([d_veh, origin, foot_feat.unsqueeze(-1)], dim=-1).reshape(h * w, 7)


def _px_pair(patch_px: float | tuple[float, float]) -> tuple[float, float]:
    return (patch_px, patch_px) if not isinstance(patch_px, (tuple, list)) else (patch_px[0], patch_px[1])


def angular_pool_stride(calib: CameraCalib, patch_px: float | tuple[float, float], target_angle: float) -> int:
    """Pooling stride that brings a token to about `target_angle` radians (>= 1; never upsamples).

    High-resolution cameras would otherwise contribute many times more tokens per degree than low-resolution ones
    and dominate the attention mass; this equalizes the token density without touching the backbone.
    """
    px, py = _px_pair(patch_px)
    native = math.sqrt(px * py) / math.sqrt(float(calib.K[0, 0] * calib.K[1, 1]))
    return max(1, round(target_angle / native))


def camera_token_set(
    feat: Tensor,
    calib: CameraCalib | None,
    patch_px: float | tuple[float, float] | None = None,
    target_angle: float | None = None,
    geo_valid: Tensor | None = None,
) -> TokenSet:
    """(B, C, h, w) camera feature map (+ optional calibration) -> TokenSet for a 'seq' modality with geo_dim=7.

    calib=None gives a plain grid token sequence (no geometry), so one code path serves calibrated and
    uncalibrated cameras, with and without SSL. With a calibration and `target_angle`, the map is average-pooled to
    that angular token size first.
    geo_valid: optional (B,) bool, False for samples whose calibration should be ignored (e.g. unknown rig).
    """
    B, C, h, w = feat.shape
    if calib is not None and patch_px is None:
        # the feature map tiles the calibrated image: cell size in calibrated-image pixels (x, y)
        patch_px = (calib.image_hw[1] / w, calib.image_hw[0] / h)
    stride = 1
    if calib is not None and target_angle is not None:
        stride = min(angular_pool_stride(calib, patch_px, target_angle), h, w)
    if stride > 1:
        feat = F.avg_pool2d(feat, kernel_size=stride, stride=stride)  # floor mode: the cell centres stay exact
        h, w = feat.shape[-2:]
    tokens = feat.flatten(2).transpose(1, 2)
    coords = None
    if calib is not None:
        px, py = _px_pair(patch_px)
        coords = ray_features(calib.to(feat.device), (h, w), (px * stride, py * stride)).unsqueeze(0).expand(B, -1, -1)
    return TokenSet(tokens, coords=coords, hw=(h, w), geo_valid=geo_valid)


class CameraBEVSampler(nn.Module):
    """Explicit, calibration-driven camera -> BEV lifting (no depth network, no learned geometry).

    Every BEV cell is represented by `z_levels` 3D points. They are projected into each calibrated camera, the
    camera feature map is sampled bilinearly at that location (normalized image coordinates, so any feature map
    resolution works), and invisible points are masked. Cameras are blended per cell by a learned confidence that
    sees only *geometry* (how many feature cells cover the BEV cell, how much of the pillar is visible, distance),
    which is how a low-resolution or far-away view gets less say.

    Uncalibrated cameras (calib None) are skipped. If no camera is calibrated, forward returns (None, None) and
    the fusion simply runs without this modality.

    Cell layout: row = y, column = x, cell centres from `extent=((x0, y0), (x1, y1))` in the vehicle frame (the same
    layout as `scatter_points_to_bev`). If your BEVGridSpec orders axes differently, pass `cell_xy` (H*W, 2) in
    row-major order of your BEV map.

    Typical use (in the model, next to the PTv3 BEV):
        cam_bev, _ = sampler({"front": feat_map}, {"front": calib})          # (B, C, H, W) or None
        fused = fusion.fuse({"bev": lidar_bev, "cam_bev": cam_bev, "camera": token_set}, bev=lidar_bev)
    """

    def __init__(
        self,
        bev_hw: tuple[int, int],
        extent: tuple[tuple[float, float], tuple[float, float]],
        z_levels: tuple[float, ...] = (-0.5, 0.5, 1.5, 2.5),
        hidden: int = 16,
        camera_names: list[str] | None = None,
        cell_xy: Tensor | None = None,
    ):
        super().__init__()
        H, W = bev_hw
        self.bev_hw = (H, W)
        (x0, y0), (x1, y1) = extent
        if cell_xy is None:
            xs = x0 + (torch.arange(W, dtype=torch.float32) + 0.5) * (x1 - x0) / W
            ys = y0 + (torch.arange(H, dtype=torch.float32) + 0.5) * (y1 - y0) / H
            cell_xy = torch.stack([xs.view(1, W).expand(H, W), ys.view(H, 1).expand(H, W)], dim=-1).reshape(H * W, 2)
        z = torch.tensor(z_levels, dtype=torch.float32)
        pts = torch.cat(
            [cell_xy.unsqueeze(0).expand(len(z_levels), -1, -1), z.view(-1, 1, 1).expand(-1, H * W, 1)], dim=-1
        )
        self.register_buffer("pts", pts, persistent=False)  # (Z, HW, 3)
        self.cell_m = 0.5 * ((x1 - x0) / W + (y1 - y0) / H)
        self.num_z = len(z_levels)
        self.conf = nn.Sequential(nn.Linear(3, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.cam_bias = nn.ParameterDict({n: nn.Parameter(torch.zeros(())) for n in (camera_names or [])})

    def _one_camera(self, feat: Tensor, calib: CameraCalib, name: str) -> tuple[Tensor, Tensor, Tensor]:
        B, C, h, w = feat.shape
        H, W = self.bev_hw
        pts = self.pts
        K = calib.K.to(pts)
        pose = calib.vehicle_from_cam.to(pts)
        xc = (pts - pose[:3, 3]) @ pose[:3, :3]  # (Z, HW, 3) camera frame
        z = xc[..., 2]
        zs = z.clamp(min=1e-3)
        u = K[0, 0] * xc[..., 0] / zs + K[0, 2]
        v = K[1, 1] * xc[..., 1] / zs + K[1, 2]
        Hin, Win = calib.image_hw
        gx, gy = u / Win * 2 - 1, v / Hin * 2 - 1
        vis = ((z > 0.1) & (gx.abs() <= 1) & (gy.abs() <= 1)).to(feat.dtype)  # (Z, HW)

        acc = feat.new_zeros(B, C, H * W)
        for i in range(self.num_z):  # one level at a time: peak memory is a single (B, C, H, W) sample
            grid = torch.stack([gx[i], gy[i]], dim=-1).view(1, H, W, 2).expand(B, -1, -1, -1).to(feat.dtype)
            s = F.grid_sample(feat, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            acc = acc + s.flatten(2) * vis[i]
        den = vis.sum(0)  # (HW,)
        cam_feat = acc / den.clamp(min=1.0)

        depth = (z * vis).sum(0) / den.clamp(min=1.0)
        f_mean = (K[0, 0] * K[1, 1]).sqrt()
        px_per_cell = Win / w  # input pixels covered by one feature cell
        cover = self.cell_m * f_mean / depth.clamp(min=1.0) / px_per_cell  # feature cells per BEV cell (side)
        geo = torch.stack(
            [torch.log2(cover.clamp(min=1e-3)) / 4.0, den / self.num_z, torch.log(depth.clamp(min=1.0)) / 4.0], dim=-1
        )
        logit = self.conf(geo.to(self.conf[0].weight.dtype)).squeeze(-1)
        if name in self.cam_bias:
            logit = logit + self.cam_bias[name]
        return cam_feat, logit, den > 0

    def forward(
        self, feats: dict[str, Tensor], calibs: dict[str, CameraCalib | None]
    ) -> tuple[Tensor | None, Tensor | None]:
        """feats: {camera: (B, C, h, w)}, calibs: {camera: CameraCalib | None}
        -> cam_bev (B, C, H, W) and the per-cell visibility count (1, 1, H, W), or (None, None)."""
        H, W = self.bev_hw
        cam_feats, logits, visible = [], [], []
        for name, feat in feats.items():
            calib = calibs.get(name)
            if calib is None:
                continue
            f, lg, vis = self._one_camera(feat, calib, name)
            cam_feats.append(f)
            logits.append(lg.masked_fill(~vis, -1e4))
            visible.append(vis)
        if not cam_feats:
            return None, None
        w = torch.softmax(torch.stack(logits, 0), dim=0)  # (cams, HW): sums to 1 over the cameras that see the cell
        any_vis = torch.stack(visible, 0).any(0)
        w = w * any_vis
        out = sum(wi.to(fi.dtype) * fi for wi, fi in zip(w, cam_feats))  # (B, C, HW)
        count = torch.stack(visible, 0).sum(0).view(1, 1, H, W)
        return out.view(out.shape[0], out.shape[1], H, W), count
