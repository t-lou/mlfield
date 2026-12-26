"""Mesh files: binary PLY with vertex colors and OBJ + MTL with one object per part."""

from pathlib import Path

import numpy as np

from components.geometry.mesh import Mesh


def write_ply(path: Path, mesh: Mesh, colors: np.ndarray | None = None) -> None:
    """``colors`` are per vertex, sRGB in 0..1."""
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    header = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(mesh.vertices)}\n"
    header += "property float x\nproperty float y\nproperty float z\n"
    if colors is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
        header += "property uchar red\nproperty uchar green\nproperty uchar blue\n"
    header += f"element face {len(mesh.faces)}\nproperty list uchar int vertex_indices\nend_header\n"
    vertex = np.empty(len(mesh.vertices), dtype=fields)
    for i, key in enumerate("xyz"):
        vertex[key] = mesh.vertices[:, i]
    if colors is not None:
        rgb = np.clip(np.round(colors * 255), 0, 255).astype(np.uint8)
        for i, key in enumerate(("red", "green", "blue")):
            vertex[key] = rgb[:, i]
    face = np.empty(len(mesh.faces), dtype=[("n", "u1"), ("v", "<i4", (3,))])
    face["n"], face["v"] = 3, mesh.faces
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(header.encode("ascii"))
        vertex.tofile(f)
        face.tofile(f)


def read_ply(path: Path) -> tuple[Mesh, np.ndarray | None]:
    """Reads what ``write_ply`` writes (used to verify outputs)."""
    data = Path(path).read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:end].decode("ascii").splitlines()
    n_vertex = int(next(h for h in header if h.startswith("element vertex")).split()[-1])
    n_face = int(next(h for h in header if h.startswith("element face")).split()[-1])
    colored = "property uchar red" in header
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")] + ([("rgb", "u1", (3,))] if colored else [])
    vertex = np.frombuffer(data, dtype=fields, count=n_vertex, offset=end)
    face = np.frombuffer(data, dtype=[("n", "u1"), ("v", "<i4", (3,))], count=n_face, offset=end + vertex.nbytes)
    mesh = Mesh(np.stack([vertex[k] for k in "xyz"], 1), face["v"])
    return mesh, vertex["rgb"] / 255 if colored else None


def write_obj(path: Path, objects: list[tuple[str, Mesh, str]], colors: dict[str, tuple]) -> None:
    """``objects``: (name, mesh, material name); ``colors``: material name -> diffuse color."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mtl = path.with_suffix(".mtl")
    mtl.write_text("".join(f"newmtl {n}\nKd {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}\n\n" for n, c in colors.items()))
    offset = 1
    with path.open("w") as f:
        f.write(f"mtllib {mtl.name}\n")
        for name, mesh, material in objects:
            f.write(f"o {name}\nusemtl {material}\n")
            f.writelines(f"v {x:.5f} {y:.5f} {z:.5f}\n" for x, y, z in mesh.vertices)
            f.writelines(f"f {a} {b} {c}\n" for a, b, c in mesh.faces + offset)
            offset += len(mesh.vertices)
