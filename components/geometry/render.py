"""Small software renderer (numpy z-buffer, sun with shadow map, sky ambient) for previews without Blender.

It is a preview, not a path tracer: flat shading, two-sided faces, no reflections, no refraction.
"""

import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from components.geometry.materials import Material, surface_color
from components.geometry.mesh import Mesh


@dataclass
class Camera:
    position: tuple
    target: tuple
    fov_deg: float = 40.0  # horizontal


@dataclass
class Light:
    azimuth_deg: float = 225.0  # where the sun is: 0 = +Y (back), 90 = +X (right), 180 = -Y (camera side)
    elevation_deg: float = 35.0
    color: tuple = (1.0, 0.93, 0.82)
    strength: float = 1.0
    ambient: tuple = (0.45, 0.52, 0.65)
    sky: tuple = (0.62, 0.74, 0.90)

    def direction(self) -> np.ndarray:
        """Unit vector from the scene to the sun."""
        a, e = np.radians(self.azimuth_deg), np.radians(self.elevation_deg)
        return np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)])


def _basis(forward: np.ndarray):
    forward = forward / np.linalg.norm(forward)
    up = np.array((0.0, 0.0, 1.0)) if abs(forward[2]) < 0.999 else np.array((0.0, 1.0, 0.0))
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    return right, np.cross(right, forward), forward


def _raster(xy: np.ndarray, depth: np.ndarray, width: int, height: int, inverse_depth: bool):
    """For screen triangles (T, 3, 2): nearest triangle id and barycentric weights per pixel."""
    zbuf = np.full(width * height, np.inf)
    ids = np.full(width * height, -1)
    bary = np.zeros((width * height, 3))
    low = np.clip(np.floor(xy.min(axis=1)).astype(int), 0, [width - 1, height - 1])
    high = np.clip(np.ceil(xy.max(axis=1)).astype(int), 0, [width - 1, height - 1])
    visible = np.all(xy.max(axis=1) >= 0, axis=1) & (xy[..., 0].min(axis=1) < width) & (xy[..., 1].min(axis=1) < height)
    a, b, c = xy[:, 0], xy[:, 1], xy[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    for t in np.flatnonzero(visible & (np.abs(area) > 1e-9)):
        x = np.arange(low[t, 0], high[t, 0] + 1) + 0.5
        y = np.arange(low[t, 1], high[t, 1] + 1) + 0.5
        px, py = np.meshgrid(x, y)
        w0 = ((c[t, 0] - b[t, 0]) * (py - b[t, 1]) - (c[t, 1] - b[t, 1]) * (px - b[t, 0])) / area[t]
        w1 = ((a[t, 0] - c[t, 0]) * (py - c[t, 1]) - (a[t, 1] - c[t, 1]) * (px - c[t, 0])) / area[t]
        w2 = 1 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue
        w = np.stack([w0[inside], w1[inside], w2[inside]], 1)
        if inverse_depth:  # perspective correct
            q = w / depth[t]
            z = 1 / q.sum(axis=1)
            w = q * z[:, None]
        else:
            z = w @ depth[t]
        index = py[inside].astype(int) * width + px[inside].astype(int)
        nearer = z < zbuf[index]
        index = index[nearer]
        zbuf[index], ids[index], bary[index] = z[nearer], t, w[nearer]
    return zbuf, ids, bary


def render(
    parts: list[tuple[Mesh, Material]],
    camera: Camera,
    light: Light,
    width: int = 800,
    height: int = 500,
    shadows: bool = True,
    seed: int = 0,
    coverage: dict | None = None,
) -> np.ndarray:
    """RGB uint8 image of the parts (each mesh in world space).

    ``coverage``, if given, is filled with {index in ``parts``: fraction of the image in which that part is in front}."""
    ss = 2  # supersampling
    w, h = width * ss, height * ss
    original = [i for i, (m, _) in enumerate(parts) if not m.empty]
    parts = [(m, mat) for m, mat in parts if not m.empty]
    sky = np.asarray(light.sky)
    gradient = np.linspace(0.0, 1.0, h)[:, None, None]
    image = np.broadcast_to(sky * (1 - gradient) + np.clip(sky * 0.6 + 0.4, 0, 1) * gradient, (h, w, 3)).copy()
    if parts:
        tris = np.concatenate([m.vertices[m.faces] for m, _ in parts])
        owner = np.concatenate([np.full(len(m.faces), i) for i, (m, _) in enumerate(parts)])
        eye = np.asarray(camera.position, dtype=float)
        right, up, forward = _basis(np.asarray(camera.target) - eye)
        view = (tris - eye) @ np.stack([right, up, forward], 1)
        front = np.all(view[..., 2] > 0.05, axis=1)  # no near-plane clipping: faces behind the camera are dropped
        tris, owner, view = tris[front], owner[front], view[front]
        focal = (w / 2) / np.tan(np.radians(camera.fov_deg) / 2)
        xy = np.stack([w / 2 + focal * view[..., 0] / view[..., 2], h / 2 - focal * view[..., 1] / view[..., 2]], -1)
        flat = image.reshape(-1, 3)
        solid = np.array([mat.opacity >= 1 for _, mat in parts])[owner]
        depth = np.full(w * h, np.inf)
        visible = np.full(w * h, -1)  # the part in front at each pixel
        for layer in (solid, ~solid):  # see-through parts go last, over what lies behind them
            chosen = np.flatnonzero(layer)
            if not len(chosen):
                continue
            _, ids, bary = _raster(xy[chosen], view[chosen, :, 2], w, h, inverse_depth=True)
            hit = np.flatnonzero(ids >= 0)
            face = chosen[ids[hit]]
            distance = np.einsum("nk,nk->n", bary[hit], view[face, :, 2])
            near = distance < depth[hit]
            hit, face, distance = hit[near], face[near], distance[near]
            if not len(hit):
                continue
            depth[hit] = distance
            points = np.einsum("nk,nkj->nj", bary[hit], tris[face])
            normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
            normal = normal[face]
            normal[np.einsum("nj,nj->n", normal, eye - points) < 0] *= -1  # two-sided
            sun = light.direction()
            lambert = np.clip(normal @ sun, 0, 1)
            lit = np.ones(len(hit))
            if shadows:
                lit = _shadow(tris[solid] if solid.any() else tris, points, normal, sun, 1600)
            color = np.zeros((len(hit), 3))
            gloss = np.zeros(len(hit))
            glow = np.zeros(len(hit))
            alpha = np.ones(len(hit))
            part = owner[face]
            visible[hit] = part
            for i, (mesh, material) in enumerate(parts):
                sel = part == i
                if not sel.any():
                    continue
                color[sel] = surface_color(points[sel], material, seed)
                gloss[sel] = (1 - material.roughness) * (0.3 + 0.7 * material.metallic)
                glow[sel] = material.emission
                alpha[sel] = material.opacity
            ambient = np.asarray(light.ambient) * (0.55 + 0.45 * (normal[:, 2:3] * 0.5 + 0.5))
            direct = np.asarray(light.color) * (light.strength * lambert * lit)[:, None]
            half = sun + (eye - points) / np.linalg.norm(eye - points, axis=1, keepdims=True)
            half /= np.linalg.norm(half, axis=1, keepdims=True)
            spec = gloss * lit * np.clip(np.einsum("nj,nj->n", normal, half), 0, 1) ** 40
            shaded = color * (0.75 * ambient + 0.95 * direct) + spec[:, None] * np.asarray(light.color)
            shaded += color * glow[:, None]
            flat[hit] = shaded * alpha[:, None] + flat[hit] * (1 - alpha[:, None])
        if coverage is not None:
            for i, n in zip(*np.unique(visible[visible >= 0], return_counts=True)):
                coverage[original[i]] = float(n) / (w * h)
    image = image.reshape(height, ss, width, ss, 3).mean(axis=(1, 3))
    return (np.clip(image, 0, 1) * 255).astype(np.uint8)


def _shadow(tris: np.ndarray, points: np.ndarray, normal: np.ndarray, sun: np.ndarray, size: int) -> np.ndarray:
    right, up, forward = _basis(-sun)
    basis = np.stack([right, up, forward], 1)
    s = tris @ basis
    p = (points + normal * 0.02) @ basis
    low = p[:, :2].min(axis=0) - 0.5
    scale = (size - 1) / max(float((p[:, :2].max(axis=0) - low).max()) + 0.5, 1e-6)
    zbuf, _, _ = _raster((s[..., :2] - low) * scale, s[..., 2], size, size, inverse_depth=False)
    q = np.clip(((p[:, :2] - low) * scale).astype(int), 0, size - 2)
    lit = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            lit = lit + (p[:, 2] <= zbuf[(q[:, 1] + dy) * size + q[:, 0] + dx] + 0.05)
    return lit / 4.0


def save_png(path: Path, image: np.ndarray) -> None:
    height, width, _ = image.shape

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    rows = b"".join(b"\x00" + image[y].tobytes() for y in range(height))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows, 6))
        + chunk(b"IEND", b"")
    )
