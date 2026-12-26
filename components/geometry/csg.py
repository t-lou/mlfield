"""Boolean difference of watertight meshes with manifold3d (``pip install manifold3d``)."""

import numpy as np

from components.geometry.mesh import Mesh


def difference(solid: Mesh, cutters: list[Mesh]) -> Mesh:
    try:
        import manifold3d as m3
    except ImportError as e:
        raise ValueError("cutting holes needs manifold3d (pip install manifold3d)") from e

    def to_manifold(mesh: Mesh):
        out = m3.Manifold(m3.Mesh(mesh.vertices.astype(np.float32), mesh.faces.astype(np.uint32)))
        if out.is_empty():
            raise ValueError("a boolean cut needs closed (watertight) shapes")
        return out

    result = to_manifold(solid)
    for cutter in cutters:
        result = result - to_manifold(cutter)
    mesh = result.to_mesh()
    return Mesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts))
