"""Measurable validation of built components and objects. Findings feed the repair agent and the quality report."""

import numpy as np
from components.geometry.mesh import merge
from components.geometry.validate import check_mesh, issue
from experiments.scene_generation.recipe import BuiltPart


def _touch(a, b, tolerance: float) -> bool:
    return bool(np.all(a[0] <= b[1] + tolerance) and np.all(b[0] <= a[1] + tolerance))


def floating_parts(parts: list[BuiltPart], tolerance: float) -> list[str]:
    """Parts whose bounding box is not connected, directly or through others, to the lowest part.

    Bounding boxes over-estimate contact, so this finds clear gaps only. Parts marked ``detached`` are accepted.
    """
    if len(parts) < 2:
        return []
    boxes = [p.mesh.bounds() for p in parts]
    start = int(np.argmin([b[0][2] for b in boxes]))
    seen, stack = {start}, [start]
    while stack:
        i = stack.pop()
        for j in range(len(parts)):
            if j not in seen and _touch(boxes[i], boxes[j], tolerance):
                seen.add(j)
                stack.append(j)
    return [p.name for i, p in enumerate(parts) if i not in seen and not p.detached]


def fit_scale(actual, wanted) -> np.ndarray | None:
    """Per-axis factors that bring ``actual`` to the planned size, or None if that would distort the shape badly
    (some axis more than 2.5 times off): then the geometry stays and the finding remains in the report."""
    actual, wanted = np.asarray(actual, float), np.abs(np.asarray(wanted, float))
    scale = np.where(actual > 0.02, wanted / np.maximum(actual, 0.02), 1.0)
    return None if np.any((scale > 2.5) | (scale < 0.4)) else scale


def check_component(parts: list[BuiltPart], size, max_faces: int) -> list[dict]:
    """Geometry of one component against the size the architect planned for it."""
    if not parts:
        return [issue("missing_geometry", "no parts were produced")]
    whole = merge([p.mesh for p in parts])
    out = check_mesh(whole, max_faces)
    actual = whole.size()
    for axis, name in enumerate("xyz"):
        wanted = max(abs(size[axis]), 0.02)
        ratio = max(actual[axis], 0.02) / wanted
        if ratio > 2.0 or ratio < 0.4:
            out.append(
                issue(
                    "dimensions",
                    f"size along {name} is {actual[axis]:.2f} m but {wanted:.2f} m was planned",
                    axis=name,
                )
            )
    low = whole.bounds()[0][2]
    if abs(low) > max(0.3 * abs(size[2]), 0.1):
        out.append(issue("base_offset", f"lowest point is at z={low:.2f}; the component must start at z=0", "warning"))
    loose = floating_parts(parts, max(0.03, 0.02 * float(actual.max())))
    if loose:
        # a warning here: a component may consist of pieces that another component holds
        out.append(issue("floating_parts", f"not connected to the rest: {', '.join(loose[:6])}", "warning"))
    return out


def errors(findings: list[dict]) -> list[dict]:
    return [f for f in findings if f["severity"] == "error"]


def object_statistics(parts: list[BuiltPart]) -> dict:
    whole = merge([p.mesh for p in parts])
    return {
        "parts": len(parts),
        "triangles": len(whole.faces),
        "size": [round(float(x), 3) for x in whole.size()],
        "materials": sorted({p.material for p in parts}),
    }
