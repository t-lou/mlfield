"""Measurable properties of built objects, for the quality report."""

import numpy as np
from components.geometry.mesh import merge
from experiments.scene_generation.blueprint import BuiltPart


def _touch(a, b, tolerance: float) -> bool:
    return bool(np.all(a[0] <= b[1] + tolerance) and np.all(b[0] <= a[1] + tolerance))


def floating_parts(parts: list[BuiltPart], tolerance: float) -> list[str]:
    """Parts whose bounding box is not connected, directly or through others, to the lowest part.

    Bounding boxes over-estimate contact, so this finds clear gaps only.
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
    return [p.name for i, p in enumerate(parts) if i not in seen]


def object_statistics(parts: list[BuiltPart]) -> dict:
    whole = merge([p.mesh for p in parts])
    return {
        "parts": len(parts),
        "triangles": len(whole.faces),
        "size": [round(float(x), 3) for x in whole.size()],
        "materials": sorted({p.material for p in parts}),
    }
