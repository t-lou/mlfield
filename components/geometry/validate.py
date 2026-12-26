"""Deterministic mesh checks. Every finding is a dict a repair step can read: {code, severity, message}."""

import numpy as np

from components.geometry.mesh import Mesh, face_areas


def issue(code: str, message: str, severity: str = "error", **extra) -> dict:
    return {"code": code, "severity": severity, "message": message, **extra}


def check_mesh(mesh: Mesh, max_faces: int | None = None, max_extent: float = 1000.0) -> list[dict]:
    if mesh.empty:
        return [issue("empty_mesh", "the mesh has no faces")]
    out = []
    if not np.isfinite(mesh.vertices).all():
        return [issue("invalid_coordinates", "the mesh has NaN or infinite coordinates")]
    if mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices):
        return [issue("invalid_indices", "faces refer to vertices that do not exist")]
    degenerate = float(np.mean(face_areas(mesh) < 1e-12))
    if degenerate > 0.05:
        out.append(issue("degenerate_faces", f"{degenerate:.0%} of the faces have no area"))
    if np.abs(mesh.vertices).max() > max_extent:
        out.append(issue("extent", f"coordinates exceed {max_extent:g} m"))
    if max_faces is not None and len(mesh.faces) > max_faces:
        out.append(issue("too_many_faces", f"{len(mesh.faces)} triangles, the limit is {max_faces}"))
    return out


def is_watertight(mesh: Mesh) -> bool:
    edges = np.sort(np.concatenate([mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return bool(np.all(counts == 2))
