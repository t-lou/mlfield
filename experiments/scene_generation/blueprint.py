"""Turns an object description from the model (data, never code) into meshes.

The model is never asked for coordinates of constructed objects: it names each part's extents and what it is attached
to, and the positions are computed here. This keeps parts connected and upright by construction. Bodies and other
organic or curved things are described as a skeleton instead (joints, limbs between them, blobs on them).
"""

from dataclasses import dataclass

import numpy as np
from components.geometry import shapes
from components.geometry.mesh import Mesh, axis_rotation, merge, rotation_matrix
from experiments.scene_generation import schemas as S

MAX_COPIES = 200
EMBED = 0.002  # parts overlap by this much, so that touching is not a matter of rounding
NORMALS = {
    "top": (2, 1),
    "bottom": (2, -1),
    "right": (0, 1),
    "left": (0, -1),
    "back": (1, 1),
    "front": (1, -1),
}
ALIGN = {"left": (0, -1), "right": (0, 1), "front": (1, -1), "back": (1, 1), "bottom": (2, -1), "top": (2, 1)}


@dataclass
class BuiltPart:
    name: str
    material: str
    mesh: Mesh
    component: str = ""
    see_through: bool = False


def _fit(mesh: Mesh, size) -> Mesh:
    """Centred at the origin with exactly these extents."""
    low, high = mesh.bounds()
    return mesh.transformed(translation=-(low + high) / 2).transformed(scale=np.asarray(size) / (high - low))


def _odd_axis(size) -> int:
    """The axis of a round shape: the one whose extent differs from the two that are most alike."""
    difference = [abs(np.log(size[(i + 1) % 3] / size[(i + 2) % 3])) for i in range(3)]
    if max(difference) < 1e-6:
        return 2
    return int(np.argmin(difference))


def primitive(shape: str, size, rng: np.random.Generator, axis: str | None = None) -> Mesh:
    """One shape filling a box of ``size`` (x, y, z) centred at the origin; its orientation follows from the size."""
    size = np.asarray(size, float)
    if shape == "box":
        return shapes.box(size, float(min(0.012, size.min() * 0.12)))
    if shape == "sphere":
        return shapes.ellipsoid(size)
    if shape == "cylinder":
        direction = axis or "xyz"[_odd_axis(size)]
        return _fit(shapes.cylinder(0.5, 1.0, segments=24).transformed(axis_rotation(direction)), size)
    if shape == "cone":  # the tip points up
        return _fit(shapes.cylinder(0.5, 1.0, 0.0, segments=24), size)
    if shape == "ring":  # flat in its thinnest direction
        axis = int(np.argmin(size))
        return _fit(shapes.torus(0.42, 0.08).transformed(axis_rotation("xyz"[axis])), size)
    if shape == "wedge":  # triangular cross-section, the ridge runs along the longer horizontal side
        mesh = shapes.prism([(-0.5, -0.5), (0.5, -0.5), (0.0, 0.5)], 1.0)
        upright = Mesh(mesh.vertices @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]).T, mesh.faces)
        if size[0] > size[1]:
            upright = upright.transformed(rotation_matrix((0, 0, 90)))
        return _fit(upright, size)
    if shape == "foliage":
        leaf = float(np.clip(size.max() / 12, 0.02, 0.3))
        return _fit(shapes.foliage(size, 350, leaf, "blade", rng), size)
    raise ValueError(f"unsupported shape {shape}")


def _offsets(part: S.Part, parent: np.ndarray, child: np.ndarray, normal: int, round_face: bool) -> list[np.ndarray]:
    """Positions of the copies within the face (the component along ``normal`` stays zero)."""
    u, v = [i for i in range(3) if i != normal]
    room = np.clip((parent - child) / 2, 0, None)
    if round_face:  # the corners of the bounding box of a disc are outside the disc
        room = room * 0.7

    def at(**values):
        out = np.zeros(3)
        for axis, value in values.items():
            out[{"u": u, "v": v}[axis]] = value
        return out

    if part.arrange == "corners":
        return [at(u=a * room[u], v=b * room[v]) for a in (-1, 1) for b in (-1, 1)]
    if part.arrange in ("left_right", "front_back"):
        wanted = 0 if part.arrange == "left_right" else 1
        key, axis = ("u", u) if u == wanted else ("v", v)
        if axis != wanted:  # a pair along the face normal makes no sense: use the other direction of the face
            key, axis = "u", u
        return [at(**{key: sign * room[axis]}) for sign in (-1, 1)]
    if part.arrange in ("row", "ring"):
        count = max(part.count, 1)
        if part.arrange == "ring":
            radius = max(min(parent[u] - child[u], parent[v] - child[v]) / 2, 0)
            angles = 2 * np.pi * np.arange(count) / count
            return [at(u=radius * np.cos(a), v=radius * np.sin(a)) for a in angles]
        key, axis = ("u", u) if parent[u] >= parent[v] else ("v", v)
        spread = np.linspace(-room[axis], room[axis], count) if count > 1 else [0.0]
        return [at(**{key: float(x)}) for x in spread]
    return [_aligned(part.align, room, normal)]


def _aligned(align: str, room: np.ndarray, normal: int) -> np.ndarray:
    offset = np.zeros(3)
    if align != "center":
        axis, sign = ALIGN[align]
        if axis != normal:
            offset[axis] = sign * room[axis]
    return offset


def _repair(blueprint: S.Blueprint) -> tuple[list[S.Part], list[str]]:
    """Corrects mistakes a small model makes often; each rule depends on the sizes only."""
    notes: list[str] = []
    specs = {p.name: p for p in blueprint.parts}
    parts, seen = [], set()
    for index, part in enumerate(blueprint.parts):
        part = part.model_copy()
        parent = specs.get(part.attach_to)
        if index and parent and part.side != "inside":
            slab = parent.height < 0.25 * min(parent.width, parent.depth)
            rod = part.height > 2 * max(part.width, part.depth)
            if part.arrange == "corners" and slab and rod and part.side != "bottom":
                notes.append(f"'{part.name}': supports of a flat piece go under it, not on its {part.side}")
                part.side = "bottom"
            face = [i for i in range(3) if i != NORMALS.get(part.side, (2, 1))[0]]
            size, room = (part.width, part.depth, part.height), (parent.width, parent.depth, parent.height)
            if part.arrange in ("corners", "row") and all(size[i] > 0.6 * room[i] for i in face):
                notes.append(f"'{part.name}': copies that large would lie on top of each other; using one")
                part.arrange = "one"
            long, short = (0, 1) if parent.width >= parent.depth else (1, 0)
            if (
                part.shape == "cylinder" and part.axis is None and part.arrange == "corners" and part.side == "bottom"
                and 0.5 * part.width <= part.height <= 1.2 * part.width and abs(part.width - part.depth) < 1e-6
                and room[long] > 1.5 * room[short] and room[long] > 4 * part.width
            ):  # fmt: skip
                across = min(part.height, 0.45 * part.width)
                part.axis = "xy"[short]
                part.width, part.depth = (part.width, across) if short == 1 else (across, part.width)
                part.height = max(size[0], size[1])
                notes.append(f"'{part.name}': round supports under a long body stand upright, like wheels")
        key = tuple(v for k, v in part.model_dump().items() if k not in ("name", "count"))
        if part.arrange == "corners" and key in seen:
            notes.append(f"'{part.name}' repeats an earlier entry and was left out")
            continue
        seen.add(key)
        parts.append(part)
    return parts, notes


def build_blueprint(blueprint: S.Blueprint, seed: int = 0) -> tuple[list[BuiltPart], list[str]]:
    """Parts in the object frame and notes about what had to be assumed."""
    if len({p.name for p in blueprint.parts}) < len(blueprint.parts):
        raise ValueError("part names must be unique: one name is used twice")
    repaired, notes = _repair(blueprint)
    placed: dict[str, list[np.ndarray]] = {}  # part name -> centres of its copies
    specs: dict[str, S.Part] = {}
    built: list[BuiltPart] = []
    total = 0
    for index, part in enumerate(repaired):
        if part.name in specs:
            raise ValueError(f"part names must be unique: '{part.name}' is used twice")
        size = np.array([part.width, part.depth, part.height], float)
        if index == 0:
            centres = [np.zeros(3)]
        else:
            parent_name = part.attach_to
            if parent_name not in specs:
                parent_name = repaired[0].name
                notes.append(f"'{part.name}' was attached to '{part.attach_to}', which does not exist yet; using the "
                             f"main part '{parent_name}'")  # fmt: skip
            parent = specs[parent_name]
            parent_size = np.array([parent.width, parent.depth, parent.height], float)
            normal, sign = NORMALS.get(part.side, (2, 1))
            round_face = parent.shape in ("cylinder", "sphere", "cone", "ring") and (
                parent.shape == "sphere" or _odd_axis(parent_size) == normal
            )
            offsets = _offsets(part, parent_size, size, normal, round_face)
            if part.side != "inside":
                contact = sign * ((parent_size[normal] + size[normal]) / 2 - EMBED)
                for o in offsets:
                    o[normal] = contact
            centres = [c + o for c in placed[parent_name] for o in offsets]
        total += len(centres)
        if total > MAX_COPIES:
            raise ValueError(f"more than {MAX_COPIES} pieces: use fewer copies")
        specs[part.name], placed[part.name] = part, centres
        rng = np.random.default_rng([seed, index])
        mesh = primitive(part.shape, size, rng, part.axis)
        built.append(BuiltPart(part.name, part.material, merge([mesh.transformed(translation=c) for c in centres])))
    return built, notes


_FLIP_X = np.array([-1.0, 1.0, 1.0])


def _bones(figure: S.Figure, joint) -> list[tuple]:
    """(name, material, start point, end point, start radius, end radius) per limb and mirrored limb."""
    bones = []
    for index, limb in enumerate(figure.limbs):
        a, b = joint(limb.start), joint(limb.end)
        name = f"limb_{index + 1}_{limb.start}_{limb.end}"
        bones.append((name, limb.material, a, b, limb.start_radius, limb.end_radius))
        if limb.mirror and (abs(a[0]) > 1e-3 or abs(b[0]) > 1e-3):
            mirrored = (f"{name}_mirrored", limb.material, a * _FLIP_X, b * _FLIP_X)
            bones.append((*mirrored, limb.start_radius, limb.end_radius))
    return bones


def _blobs(figure: S.Figure, joint) -> list[tuple]:
    """(name, blob, centre, size) per blob and mirrored blob."""
    blobs = []
    for index, blob in enumerate(figure.blobs):
        centre = joint(blob.at)
        size = np.array([blob.width, blob.depth, blob.height], float)
        name = f"blob_{index + 1}_{blob.at}"
        blobs.append((name, blob, centre, size))
        if blob.mirror and abs(centre[0]) > 1e-3:
            blobs.append((f"{name}_mirrored", blob, centre * _FLIP_X, size))
    return blobs


def build_figure(figure: S.Figure, seed: int = 0) -> tuple[list[BuiltPart], list[str]]:
    """A body from a skeleton. ``front`` is towards the viewer (-Y); mirrored entries are repeated on the -X side."""
    notes: list[str] = []
    joints: dict[str, np.ndarray] = {j.name: np.array([j.side, -j.front, j.up], float) for j in figure.joints}

    def joint(name: str) -> np.ndarray:
        if name not in joints:
            raise ValueError(f"joint '{name}' is used but not listed in joints")
        return joints[name]

    bones = _bones(figure, joint)
    blobs = _blobs(figure, joint)

    built = []
    for name, material, a, b, ra, rb in bones:
        pieces = [shapes.ellipsoid((2 * ra,) * 3).transformed(translation=a)]
        if np.linalg.norm(b - a) > 1e-4:
            pieces.append(shapes.tube([a, b], ra, rb, sides=12, smooth=False))
            pieces.append(shapes.ellipsoid((2 * rb,) * 3).transformed(translation=b))
        built.append(BuiltPart(name, material, merge(pieces)))
    for index, (name, blob, centre, size) in enumerate(blobs):
        mesh = primitive(blob.shape, size, np.random.default_rng([seed, index]))
        built.append(BuiltPart(name, blob.material, mesh.transformed(translation=centre)))
    bridged = _bridge(built)
    if bridged:
        notes.append(f"{bridged} disconnected piece(s) of the figure were joined by a thin link")
    return built, notes


def _bridge(built: list[BuiltPart]) -> int:
    """Joins pieces that do not touch: a thin link between the closest vertices of the groups."""
    boxes = [p.mesh.bounds() for p in built]
    groups = list(range(len(built)))

    def root(i):
        while groups[i] != i:
            i = groups[i]
        return i

    for i in range(len(built)):
        for j in range(i):
            if np.all(boxes[i][0] <= boxes[j][1] + 0.01) and np.all(boxes[j][0] <= boxes[i][1] + 0.01):
                groups[root(i)] = root(j)
    links = 0
    pieces = list(built)
    while len({root(i) for i in range(len(pieces))}) > 1:
        main = np.concatenate([p.mesh.vertices for i, p in enumerate(pieces) if root(i) == root(0)])
        best = None
        for i, part in enumerate(pieces):
            if root(i) == root(0):
                continue
            distance = np.linalg.norm(part.mesh.vertices[:, None] - main[None, ::4], axis=2)
            a, b = np.unravel_index(int(distance.argmin()), distance.shape)
            if best is None or distance[a, b] < best[0]:
                best = (distance[a, b], i, part.mesh.vertices[a], main[::4][b])
        _, i, start, end = best
        radius = float(np.clip(pieces[i].mesh.size().min() * 0.15, 0.004, 0.03))
        built.append(
            BuiltPart(f"link_{links + 1}", pieces[i].material, shapes.tube([start, end], radius, smooth=False))
        )
        groups[root(i)] = root(0)
        links += 1
    return links


def stand_and_scale(parts: list[BuiltPart], size, uniform: bool) -> tuple[list[BuiltPart], str | None]:
    """Puts the lowest point on z=0, centres the footprint and brings the object to its planned size.

    Constructed objects are stretched per axis while that stays mild (at most a factor of 2); bodies, and objects
    whose proportions disagree more than that, are scaled uniformly to the planned height.
    """
    whole = merge([p.mesh for p in parts])
    low, high = whole.bounds()
    centre = (low + high) / 2
    move = -np.array([centre[0], centre[1], low[2]])
    actual, wanted = np.maximum(high - low, 1e-3), np.asarray(size, float)
    factors = wanted / actual
    note = None
    if uniform:
        factors = np.full(3, factors[2])
        if np.max(wanted / actual) / np.min(wanted / actual) > 1.5:
            note = (f"proportions differ from the plan: built {np.round(actual * factors, 2).tolist()} m, "
                    f"planned {np.round(wanted, 2).tolist()} m")  # fmt: skip
    for p in parts:
        p.mesh = p.mesh.transformed(translation=move).transformed(scale=factors)
    return parts, note
