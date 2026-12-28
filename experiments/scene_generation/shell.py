"""One smooth body from its outline: the model gives a few cross-sections along the length, the engine lofts a
surface through them, paints areas of it and mounts fittings. This reaches curved and sloped forms that no
arrangement of separate solids can."""

import numpy as np
from components.geometry.mesh import Mesh, merge
from experiments.scene_generation import schemas as S
from experiments.scene_generation.blueprint import BuiltPart, primitive

SLICES, AROUND = 160, 64


class Outline:
    """The cross-sections of a shell as functions of the position along the length (0..1)."""

    def __init__(self, shell: S.Shell, size):
        length, width, height = size
        self.length, self.width, self.height = float(length), float(width), float(height)
        stations = sorted(shell.stations, key=lambda s: s.at)
        at = np.array([s.at for s in stations])
        if np.ptp(at) < 0.5:
            raise ValueError("the stations must cover the whole length: 'at' goes from 0 to 1")
        at = (at - at[0]) / np.ptp(at)
        values = np.array([[s.bottom, s.top, s.width, s.top_width] for s in stations])
        thin = [round(float(a), 2) for a, v in zip(at, values) if v[1] - v[0] < 0.03 or v[2] < 0.05]
        if thin:
            raise ValueError(f"at {thin}: top must be above bottom and width above 0")
        if len(stations) > 1 and np.all(np.ptp(values[:, :3], axis=0) < 0.08):
            raise ValueError("this outline is a plain block: bottom, top and width must change along the length")
        self.t = np.linspace(0, 1, SLICES)
        columns = [np.interp(self.t, at, values[:, i]) for i in range(4)]
        kernel = np.ones(7) / 7  # soften the corners between stations, keep the ends
        self.bottom, self.top, self.wide, self.top_wide = (
            np.convolve(np.pad(c, 3, mode="edge"), kernel, mode="valid") for c in columns
        )
        ends = np.clip(np.minimum(self.t, 1 - self.t) / 0.035, 0, 1)
        round_off = 0.72 + 0.28 * np.sqrt(1 - (1 - ends) ** 2)
        middle, half = (self.top + self.bottom) / 2, (self.top - self.bottom) / 2 * round_off
        self.top, self.bottom, self.wide = middle + half, middle - half, self.wide * round_off
        self.exponent = 2 + 8 * (1 - shell.roundness)

    def recess(self, at: float, up: float, radius: float) -> None:
        """An arch in the underside round a mounted fitting, so that it is free to be seen."""
        x = (self.t - at) * self.length
        inside = np.abs(x) < radius
        arch = up * self.height + np.sqrt(np.clip(radius**2 - x**2, 0, None))
        limit = self.bottom * self.height
        limit[inside] = np.maximum(limit[inside], arch[inside])
        self.bottom = np.minimum(limit / self.height, self.top - 0.05)

    def half_width(self, at: float, up: float) -> float:
        bottom, top = np.interp(at, self.t, self.bottom), np.interp(at, self.t, self.top)
        s = float(np.clip((up - (bottom + top) / 2) / max((top - bottom) / 2, 1e-6), -0.95, 0.95))
        narrow = 1 - (1 - min(np.interp(at, self.t, self.top_wide / np.maximum(self.wide, 1e-6)), 1.0)) * max(s, 0)
        across = (1 - abs(s) ** self.exponent) ** (1 / self.exponent)
        return float(np.interp(at, self.t, self.wide) * self.width / 2 * across * narrow)

    def surface(self) -> Mesh:
        angle = 2 * np.pi * np.arange(AROUND) / AROUND
        power = 2 / self.exponent
        side = np.sign(np.cos(angle)) * np.abs(np.cos(angle)) ** power
        rise = np.sign(np.sin(angle)) * np.abs(np.sin(angle)) ** power
        taper = np.minimum(self.top_wide / np.maximum(self.wide, 1e-6), 1.0)
        x = np.repeat(((self.t - 0.5) * self.length)[:, None], AROUND, 1)
        y = self.wide[:, None] * self.width / 2 * side * (1 - (1 - taper[:, None]) * np.clip(rise, 0, None))
        z = ((self.top + self.bottom)[:, None] / 2 + (self.top - self.bottom)[:, None] / 2 * rise) * self.height
        vertices = np.stack([x, y, z], -1).reshape(-1, 3)
        ring = np.arange(AROUND)
        following = np.roll(ring, -1)
        faces = []
        for i in range(SLICES - 1):
            a, b = i * AROUND, (i + 1) * AROUND
            faces.append(np.c_[a + ring, a + following, b + following])
            faces.append(np.c_[a + ring, b + following, b + ring])
        first, last = len(vertices), len(vertices) + 1
        ends = np.array([vertices[:AROUND].mean(0), vertices[-AROUND:].mean(0)])
        faces.append(np.c_[np.full(AROUND, first), following, ring])
        base = (SLICES - 1) * AROUND
        faces.append(np.c_[np.full(AROUND, last), base + ring, base + following])
        return Mesh(np.vstack([vertices, ends]), np.vstack(faces))


def _cut(mesh: Mesh, axis: int, value: float) -> Mesh:
    """Splits the triangles that cross the plane, so that a painted edge is straight. Stays watertight: two
    triangles sharing an edge share the new point on it."""
    offset = mesh.vertices[:, axis] - value
    offset[np.abs(offset) < 1e-9] = 0
    crossing = (offset[mesh.faces].max(1) > 0) & (offset[mesh.faces].min(1) < 0)
    if not crossing.any():
        return mesh
    points, made, faces = list(mesh.vertices), {}, []

    def on_edge(i, j):
        key = (min(i, j), max(i, j))
        if key not in made:
            a, b = key
            made[key] = len(points)
            points.append(points[a] + (points[b] - points[a]) * offset[a] / (offset[a] - offset[b]))
        return made[key]

    for face in mesh.faces[crossing]:
        below, above = [], []  # the two polygons, in the triangle's own winding
        for i, j in zip(face, np.roll(face, -1)):
            if offset[i] <= 0:
                below.append(i)
            if offset[i] >= 0:
                above.append(i)
            if offset[i] * offset[j] < 0:
                new = on_edge(int(i), int(j))
                below.append(new)
                above.append(new)
        for polygon in (below, above):
            faces.extend((polygon[0], polygon[k], polygon[k + 1]) for k in range(1, len(polygon) - 1))
    return Mesh(np.array(points), np.vstack([mesh.faces[~crossing], np.array(faces)]))


def _painted(mesh: Mesh, outline: Outline, shell: S.Shell) -> list[BuiltPart]:
    """The surface split by material: a later zone paints over an earlier one."""
    for zone in shell.zones:
        for at in (zone.at_from, zone.at_to):
            mesh = _cut(mesh, 0, (at - 0.5) * outline.length)
        for up in (zone.up_from, zone.up_to):
            mesh = _cut(mesh, 2, up * outline.height)
    corners = mesh.vertices[mesh.faces]
    centre = corners.mean(1)
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    at = centre[:, 0] / outline.length + 0.5
    up = centre[:, 2] / outline.height
    sideways = np.abs(normal[:, 1]) > 0.7
    owner = np.full(len(mesh.faces), -1)
    for index, zone in enumerate(shell.zones):
        low, high = sorted((zone.at_from, zone.at_to))
        floor, ceiling = sorted((zone.up_from, zone.up_to))
        inside = (at >= low) & (at <= high) & (up >= floor) & (up <= ceiling)
        if zone.faces == "sides":
            inside &= sideways
        elif zone.faces == "top_and_ends":
            inside &= ~sideways & (normal[:, 2] > -0.3)
        owner[inside] = index
    parts = []
    for index in range(-1, len(shell.zones)):
        selected = mesh.faces[owner == index]
        if not len(selected):
            continue
        used, faces = np.unique(selected, return_inverse=True)
        piece = Mesh(mesh.vertices[used], faces.reshape(-1, 3))
        if index < 0:
            parts.append(BuiltPart("body", shell.material, piece))
        else:
            zone = shell.zones[index]
            parts.append(BuiltPart(f"area_{index + 1}", zone.material, piece, see_through=zone.see_through))
    return parts


def build_shell(shell: S.Shell, size, seed: int = 0) -> tuple[list[BuiltPart], list[str]]:
    """``size``: the planned (length, width, height); the length runs along X, position 0 is at -X."""
    notes: list[str] = []
    outline = Outline(shell, size)
    for fitting in shell.fittings:
        if fitting.arch:
            outline.recess(fitting.at, fitting.up, max(fitting.length, fitting.height) / 2 * 1.14)
    built = _painted(outline.surface(), outline, shell)
    for index, fitting in enumerate(shell.fittings):
        extent = np.array([fitting.length, fitting.thickness, fitting.height], float)
        axis = "y" if fitting.shape == "cylinder" and fitting.side != "centre" else None
        x, z = (fitting.at - 0.5) * outline.length, fitting.up * outline.height
        if fitting.up <= np.interp(fitting.at, outline.t, outline.bottom):  # in an arch: line up with the section
            half = float(np.interp(fitting.at, outline.t, outline.wide)) * outline.width / 2
        else:
            half = outline.half_width(fitting.at, fitting.up)
        if fitting.inside:  # kept clear of the walls, whatever the model asked for
            extent[1] = min(extent[1], half * (1.6 if fitting.side == "centre" else 0.8))
            y = half * 0.45
            places = {"both": [-y, y], "left": [-y], "right": [y], "centre": [0.0]}[fitting.side]
        elif fitting.side == "centre":
            places = [0.0]
        else:  # flush with the body at that height, standing out a little
            y = max(half - extent[1] * 0.35, extent[1] / 2)
            places = {"both": [-y, y], "left": [-y], "right": [y]}[fitting.side]
        rng = np.random.default_rng([seed, index])
        mesh = primitive(fitting.shape, extent, rng, axis)
        built.append(
            BuiltPart(fitting.name, fitting.material, merge([mesh.transformed(translation=(x, y, z)) for y in places]))
        )
    return built, notes
