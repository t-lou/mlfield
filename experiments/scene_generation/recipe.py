"""Turns validated recipes (data, never code) into meshes."""

from dataclasses import dataclass

import numpy as np
from components.geometry import csg, shapes
from components.geometry.mesh import Mesh, axis_rotation, merge, rotation_matrix, subdivide
from components.geometry.noise import fbm
from experiments.scene_generation import schemas as S

MAX_REPEAT_FACES = 400_000


@dataclass
class BuiltPart:
    name: str
    material: str
    mesh: Mesh
    detached: bool = False
    component: str = ""


_PRISM_AXES = {  # maps the prism's (u, v, extrusion) to object axes
    "z": np.eye(3),
    "y": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]),
    "x": np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]]),
}


def _cut(mesh: Mesh, cuts) -> Mesh:
    if not cuts:
        return mesh
    cutters = []
    for c in cuts:
        if c.shape == "box":
            m = shapes.box(c.size)
        elif c.shape == "ellipsoid":
            m = shapes.ellipsoid(c.size)
        else:
            m = shapes.cylinder(abs(c.size[0]) / 2, abs(c.size[2]))
        cutters.append(m.transformed(rotation_matrix(c.rotation), c.position))
    return csg.difference(mesh, cutters)


def _box(part, rng) -> Mesh:
    return _cut(shapes.box(part.size, part.bevel), part.cuts)


def _cylinder(part, rng) -> Mesh:
    mesh = shapes.cylinder(part.radius, part.height, part.top_radius, part.segments)
    return _cut(mesh.transformed(axis_rotation(part.axis)), part.cuts)


def _ellipsoid(part, rng) -> Mesh:
    return _cut(shapes.ellipsoid(part.size), part.cuts)


def _torus(part, rng) -> Mesh:
    return shapes.torus(part.radius, part.tube_radius).transformed(axis_rotation(part.axis))


def _prism(part, rng) -> Mesh:
    mesh = shapes.prism(part.points, part.depth)
    r = _PRISM_AXES[part.axis]
    v = mesh.vertices @ r.T
    faces = mesh.faces[:, ::-1] if np.linalg.det(r) < 0 else mesh.faces
    return _cut(Mesh(v, faces), part.cuts)


def _revolve(part, rng) -> Mesh:
    return shapes.revolve(part.profile, part.segments)


def _tube(part, rng) -> Mesh:
    return shapes.tube(part.path, part.radius, part.end_radius, smooth=part.smooth)


def _panel(part, rng) -> Mesh:
    holes = [(o.x, o.z, o.width, o.height) for o in part.openings]
    mesh = shapes.panel(part.width, part.height, part.thickness, holes)
    return mesh if part.facing == "y" else mesh.transformed(rotation_matrix((0, 0, 90)))


def _foliage(part, rng) -> Mesh:
    return shapes.foliage(part.size, part.count, part.leaf_size, part.leaf_shape, rng)


# shapes that are one mesh of the part's material
_SINGLE_MESH = (
    (S.Box, _box),
    (S.Cylinder, _cylinder),
    (S.Ellipsoid, _ellipsoid),
    (S.Torus, _torus),
    (S.Prism, _prism),
    (S.Revolve, _revolve),
    (S.Tube, _tube),
    (S.Panel, _panel),
    (S.Foliage, _foliage),
)


def _branching(part, rng: np.random.Generator) -> list[tuple[str, Mesh]]:
    wood, tips = shapes.branching(
        part.height, part.radius, rng, part.levels, part.branches, part.angle, part.length_ratio, part.start,
        part.upward,
    )  # fmt: skip
    out = [(part.material, wood)]
    if part.leaf_material and part.leaves_per_tip and len(tips):
        count = min(len(tips) * part.leaves_per_tip, 4000)
        spread = part.leaf_size * 1.6
        centres = tips[rng.integers(0, len(tips), count)] + rng.normal(0, spread / 2, (count, 3))
        out.append((part.leaf_material, shapes.leaves(centres, part.leaf_size, part.leaf_shape, rng)))
    return out


def _solid(part, rng: np.random.Generator) -> list[tuple[str, Mesh]]:
    """Meshes of one copy in the part's local frame as (material, mesh)."""
    if isinstance(part, S.Branching):
        return _branching(part, rng)
    for kind, build in _SINGLE_MESH:
        if isinstance(part, kind):
            return [(part.material, build(part, rng))]
    raise ValueError(f"unsupported shape {part.shape}")


def _deform(mesh: Mesh, taper: float, twist: float, bend: float, roughen: float, seed: int) -> Mesh:
    if taper == 1 and twist == 0 and bend == 0 and roughen == 0:
        return mesh
    size = mesh.size()
    mesh = subdivide(mesh, max(float(size.max()) / 8, 0.05), max(len(mesh.faces) * 4, 3000))
    v = mesh.vertices.copy()
    low, high = v.min(axis=0), v.max(axis=0)
    height = max(high[2] - low[2], 1e-9)
    t = (v[:, 2] - low[2]) / height
    if taper != 1:
        v[:, :2] *= (1 + (taper - 1) * t)[:, None]
    if twist:
        a = np.radians(twist) * t
        x, y = v[:, 0].copy(), v[:, 1].copy()
        v[:, 0], v[:, 1] = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
    if bend:
        total = np.radians(bend)
        radius = height / total
        a = total * t
        x = v[:, 0].copy()
        v[:, 0] = radius - (radius - x) * np.cos(a)
        v[:, 2] = low[2] + (radius - x) * np.sin(a)
    if roughen:
        # displacement is a function of the position, so seams with shared positions do not open
        p = v / max(float(size.max()) / 6, 0.05)
        offset = np.stack([fbm(p, seed + k) for k in range(3)], 1) - 0.5
        v = v + offset * 2 * min(roughen, float(size.max()) / 4)
    return Mesh(v, mesh.faces)


def _placements(repeat: S.Repeat | None, rng: np.random.Generator):
    """(rotation, offset, scale) per copy, plus mirrored copies as (scale vector)."""
    if repeat is None:
        return [(np.eye(3), np.zeros(3), np.ones(3))]
    if repeat.kind == "mirror":
        xs = (1, -1) if "x" in repeat.axes else (1,)
        ys = (1, -1) if "y" in repeat.axes else (1,)
        return [(None, np.zeros(3), np.array((sx, sy, 1.0))) for sx in xs for sy in ys]
    return _vary(_regular_copies(repeat), repeat, rng)


def _regular_copies(repeat: S.Repeat) -> list[tuple]:
    out = []
    if repeat.kind == "linear":
        step = np.asarray(repeat.step, float)
        out = [(np.eye(3), step * (i - (repeat.count - 1) / 2), np.ones(3)) for i in range(repeat.count)]
    elif repeat.kind == "grid":
        step, n = np.asarray(repeat.step, float), repeat.counts
        for i in range(n[0]):
            for j in range(n[1]):
                for k in range(n[2]):
                    index = np.array((i, j, k)) - (np.array(n) - 1) / 2
                    out.append((np.eye(3), step * index, np.ones(3)))
    elif repeat.kind == "radial":
        for i in range(repeat.count):
            r = rotation_matrix((0, 0, 360 * i / repeat.count))
            out.append((r, r @ np.array((repeat.radius, 0, 0)), np.ones(3)))
    return out


def _vary(copies: list, repeat: S.Repeat, rng: np.random.Generator) -> list[tuple]:
    """Random omissions, offsets, turns and sizes."""
    varied = []
    for rotation, offset, scale in copies:
        if repeat.missing and rng.random() < repeat.missing and varied:
            continue
        if repeat.jitter:
            offset = offset + rng.uniform(-repeat.jitter, repeat.jitter, 3) * (1, 1, 0.5)
        if repeat.turn_jitter:
            rotation = rotation_matrix((0, 0, rng.uniform(-repeat.turn_jitter, repeat.turn_jitter))) @ rotation
        if repeat.size_jitter:
            scale = scale * (1 + rng.uniform(-repeat.size_jitter, repeat.size_jitter))
        varied.append((rotation, offset, scale))
    return varied


def _contact(reference: tuple[np.ndarray, np.ndarray], own: tuple[np.ndarray, np.ndarray], side: str) -> np.ndarray:
    """Translation that puts the box ``own`` flush against ``side`` of the box ``reference``."""
    axis, sign = {"top": (2, 1), "bottom": (2, -1), "right": (0, 1), "left": (0, -1), "back": (1, 1), "front": (1, -1)}[
        side
    ]
    low, high = reference
    own_low, own_high = own
    shift = (low + high) / 2 - (own_low + own_high) / 2
    shift[axis] = high[axis] - own_low[axis] if sign > 0 else low[axis] - own_high[axis]
    return shift


def _place_copies(meshes, copies, base, position) -> dict[str, list[Mesh]]:
    """Every copy of every mesh in the component's frame, grouped by material."""
    by_material: dict[str, list[Mesh]] = {}
    for rotation, offset, scale in copies:
        for mat, mesh in meshes:
            if rotation is None:  # mirror: reflect the positioned part
                placed = mesh.transformed(base, position).transformed(scale=scale)
            else:
                placed = mesh.transformed(rotation @ base, np.asarray(position) + offset, scale)
            by_material.setdefault(mat, []).append(placed)
    return by_material


def _attach(part, groups: dict, whole: Mesh, boxes: dict) -> tuple[dict, Mesh]:
    """Move the part into contact with an earlier one."""
    if part.attach.to not in boxes:
        raise ValueError(f"part '{part.name}': attach.to '{part.attach.to}' must name an earlier part")
    # the contact position replaces ``position``, which stays on top of it as an offset
    anchored = whole.bounds()
    own = (anchored[0] - part.position, anchored[1] - part.position)
    shift = _contact(boxes[part.attach.to], own, part.attach.side)
    groups = {mat: m.transformed(translation=shift) for mat, m in groups.items()}
    return groups, whole.transformed(translation=shift)


def build_recipe(recipe: S.Recipe, seed: int = 0, max_faces: int = 60_000) -> list[BuiltPart]:
    """Parts of one component in its local frame (origin at the centre of the base)."""
    built: list[BuiltPart] = []
    boxes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    total = 0
    for index, part in enumerate(recipe.parts):
        rng = np.random.default_rng([seed, index])
        try:
            meshes = _solid(part, rng)
            meshes = [(mat, _deform(m, part.taper, part.twist, part.bend, part.roughen, seed)) for mat, m in meshes]
        except ValueError as e:
            raise ValueError(f"part '{part.name}': {e}") from e
        base = rotation_matrix(part.rotation)
        copies = _placements(part.repeat, rng)
        faces = sum(len(m.faces) for _, m in meshes) * len(copies)
        total += faces
        if faces > MAX_REPEAT_FACES or total > max_faces:
            raise ValueError(f"part '{part.name}': {total} triangles exceed the budget of {max_faces}")
        by_material = _place_copies(meshes, copies, base, part.position)
        groups = {mat: merge(ms) for mat, ms in by_material.items()}
        whole = merge(list(groups.values()))
        if whole.empty:
            raise ValueError(f"part '{part.name}' produced no geometry")
        if part.attach is not None:
            groups, whole = _attach(part, groups, whole, boxes)
        boxes[part.name] = whole.bounds()
        for mat, mesh in groups.items():
            name = part.name if mat == part.material else f"{part.name}_{mat}"
            built.append(BuiltPart(name, mat, mesh, part.detached))
    return built


def assemble_components(components: list[S.Component], built: dict[str, list[BuiltPart]]) -> list[BuiltPart]:
    """Component-local parts -> object frame, applying component position, attach and repeat."""
    out: list[BuiltPart] = []
    boxes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for index, component in enumerate(components):
        parts = built.get(component.name)
        if not parts:
            continue
        rng = np.random.default_rng([index, len(parts)])
        copies = _placements(component.repeat, rng)
        position = np.asarray(component.position, float)
        placed: list[BuiltPart] = []
        for part in parts:
            meshes = []
            for rotation, offset, scale in copies:
                if rotation is None:
                    meshes.append(part.mesh.transformed(translation=position).transformed(scale=scale))
                else:
                    meshes.append(part.mesh.transformed(rotation, position + offset, scale))
            placed.append(
                BuiltPart(f"{component.name}.{part.name}", part.material, merge(meshes), part.detached, component.name)
            )
        whole = merge([p.mesh for p in placed])
        if component.attach is not None and component.attach.to in boxes:
            anchored = whole.bounds()
            own = (anchored[0] - position, anchored[1] - position)
            shift = _contact(boxes[component.attach.to], own, component.attach.side)
            for p in placed:
                p.mesh = p.mesh.transformed(translation=shift)
            whole = whole.transformed(translation=shift)
        boxes[component.name] = whole.bounds()
        out += placed
    return out
