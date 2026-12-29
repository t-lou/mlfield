"""Triangle mesh and the transforms on it. Units are meters, Z is up, faces are wound counter-clockwise outwards."""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Mesh:
    vertices: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    faces: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.int64))

    def __post_init__(self):
        self.vertices = np.asarray(self.vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.asarray(self.faces, dtype=np.int64).reshape(-1, 3)

    @property
    def empty(self) -> bool:
        return len(self.faces) == 0

    def copy(self) -> "Mesh":
        return Mesh(self.vertices.copy(), self.faces.copy())

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if len(self.vertices) == 0:
            return np.zeros(3), np.zeros(3)
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def size(self) -> np.ndarray:
        low, high = self.bounds()
        return high - low

    def transformed(self, rotation=None, translation=None, scale=None) -> "Mesh":
        """Scale, then rotate (3x3 matrix), then translate. A mirroring transform keeps the faces outward."""
        v, f = self.vertices.copy(), self.faces.copy()
        flip = False
        if scale is not None:
            s = np.broadcast_to(np.asarray(scale, dtype=np.float64), (3,))
            v *= s
            flip = np.prod(s) < 0
        if rotation is not None:
            v = v @ np.asarray(rotation).T
        if translation is not None:
            v = v + np.asarray(translation, dtype=np.float64)
        return Mesh(v, f[:, ::-1] if flip else f)


def merge(meshes: list[Mesh]) -> Mesh:
    meshes = [m for m in meshes if not m.empty]
    if not meshes:
        return Mesh()
    offsets = np.cumsum([0] + [len(m.vertices) for m in meshes[:-1]])
    return Mesh(
        np.concatenate([m.vertices for m in meshes]),
        np.concatenate([m.faces + o for m, o in zip(meshes, offsets)]),
    )


def rotation_matrix(degrees) -> np.ndarray:
    """Rotation about X, then Y, then Z (Blender's default XYZ Euler order)."""
    x, y, z = np.radians(np.asarray(degrees, dtype=np.float64))
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def axis_rotation(axis: str) -> np.ndarray:
    """Rotation that turns the local +Z axis into +X, +Y or +Z."""
    return {"x": rotation_matrix((0, 90, 0)), "y": rotation_matrix((-90, 0, 0)), "z": np.eye(3)}[axis]


def face_areas(mesh: Mesh) -> np.ndarray:
    a, b, c = (mesh.vertices[mesh.faces[:, i]] for i in range(3))
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def _split_faces(f: np.ndarray, mid: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Triangles after splitting. ``mid`` holds per face the new vertex on edge 01, 12, 20 (or -1), ``count``
    the number of split edges."""
    out = [f[count == 0]]
    # rotate every face so that the pattern of split edges is canonical
    for n, pattern in ((1, (True, False, False)), (2, (True, True, False)), (3, (True, True, True))):
        sel = count == n
        if not sel.any():
            continue
        ff, mm = f[sel], mid[sel]
        done = np.zeros(len(ff), dtype=bool)  # all three rotations match a fully split face
        for shift in range(3):
            rolled = np.roll(mm, -shift, axis=1)
            match = np.all((rolled >= 0) == np.array(pattern), axis=1) & ~done
            done |= match
            if not match.any():
                continue
            corners = np.roll(ff[match], -shift, axis=1).T
            out += [np.stack(t, axis=1) for t in _split_pattern(n, corners, rolled[match].T)]
    return np.concatenate(out)


def _split_pattern(n: int, corners: np.ndarray, mids: np.ndarray) -> list[tuple]:
    """Children of faces with ``n`` split edges, rotated so that the split edges come first."""
    a, b, c = corners
    ab, bc, ca = mids
    if n == 1:
        return [(a, ab, c), (ab, b, c)]
    if n == 2:
        return [(ab, b, bc), (a, ab, bc), (a, bc, c)]
    return [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]


def subdivide(mesh: Mesh, max_edge: float, max_faces: int) -> Mesh:
    """Split edges longer than ``max_edge`` (crack-free), stopping before ``max_faces`` is exceeded."""
    v, f = mesh.vertices, mesh.faces
    for _ in range(8):
        if len(f) == 0:
            break
        edges = np.sort(np.stack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=1), axis=2)  # (F, 3, 2)
        unique, inverse = np.unique(edges.reshape(-1, 2), axis=0, return_inverse=True)
        long = np.linalg.norm(v[unique[:, 0]] - v[unique[:, 1]], axis=1) > max_edge
        if not long.any():
            break
        index = np.full(len(unique), -1)
        index[long] = len(v) + np.arange(long.sum())
        mid = index[inverse.reshape(-1, 3)]  # per face: new vertex on edge 01, 12, 20 or -1
        count = (mid >= 0).sum(axis=1)
        if count.sum() + len(f) > max_faces:
            break
        v = np.concatenate([v, (v[unique[long, 0]] + v[unique[long, 1]]) / 2])
        f = _split_faces(f, mid, count)
    return Mesh(v, f)
