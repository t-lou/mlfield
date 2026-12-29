"""Generic solids and surfaces. Every function returns a closed, outward-wound mesh unless its docstring says not."""

import numpy as np

from components.geometry.mesh import Mesh, merge


def _grid_faces(rows: int, cols: int, closed: bool = True) -> np.ndarray:
    """Quads between consecutive rings of ``cols`` vertices; counter-clockwise rings bridged bottom to top."""
    last = cols if closed else cols - 1
    r, c = np.meshgrid(np.arange(rows - 1), np.arange(last), indexing="ij")
    a = r * cols + c
    b = r * cols + (c + 1) % cols
    d, e = a + cols, b + cols
    return np.concatenate([np.stack([a, b, e], -1).reshape(-1, 3), np.stack([a, e, d], -1).reshape(-1, 3)])


def _fan(ring: np.ndarray, centre: int, flip: bool) -> np.ndarray:
    nxt = np.roll(ring, -1)
    tri = np.stack([np.full(len(ring), centre), ring, nxt], axis=1)
    return tri[:, [0, 2, 1]] if flip else tri


def box(size, bevel: float = 0.0) -> Mesh:
    """Box centred at the origin; ``bevel`` > 0 chamfers all edges (as the convex hull of the inset corners)."""
    h = np.abs(np.asarray(size, dtype=np.float64)) / 2
    bevel = float(min(bevel, h.min() * 0.45))
    if bevel <= 0:
        v = np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]) * h
        quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
        return Mesh(v, [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])
    points = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                corner = h * (sx, sy, sz)
                for axis in range(3):  # one point per face that meets in this corner
                    inset = corner - bevel * np.array((sx, sy, sz))
                    inset[axis] = corner[axis]
                    points.append(inset)
    return convex_hull(np.array(points))


def convex_hull(points: np.ndarray) -> Mesh:
    """Hull of a small point set (brute force over supporting planes; used for chamfered boxes)."""
    centre = points.mean(axis=0)
    planes: dict[tuple, list[int]] = {}
    n = len(points)
    for i in range(n):
        for j in range(i + 1, n):
            normals = np.cross(points[j] - points[i], points[j + 1 :] - points[i])
            for normal in normals:
                length = np.linalg.norm(normal)
                if length < 1e-12:
                    continue
                normal = normal / length
                if normal @ (points[i] - centre) < 0:
                    normal = -normal
                d = normal @ points[i]
                if np.all(points @ normal <= d + 1e-9):
                    key = tuple(np.round([*normal, d], 6) + 0.0)
                    planes.setdefault(key, sorted(np.flatnonzero(points @ normal >= d - 1e-9)))
    faces = []
    for key, ids in planes.items():
        normal = np.array(key[:3])
        middle = points[ids].mean(axis=0)
        u = points[ids[0]] - middle
        u /= np.linalg.norm(u)
        w = np.cross(normal, u)
        ring = sorted(ids, key=lambda k: np.arctan2((points[k] - middle) @ w, (points[k] - middle) @ u))
        faces += [(ring[0], ring[k], ring[k + 1]) for k in range(1, len(ring) - 1)]
    return Mesh(points, faces)


def cylinder(radius: float, height: float, top_radius: float | None = None, segments: int = 16) -> Mesh:
    """Capped (truncated) cone along Z, centred at the origin. ``top_radius=0`` is a cone."""
    top = radius if top_radius is None else top_radius
    return revolve([(radius, -height / 2), (top, height / 2)], segments)


def revolve(profile, segments: int = 24) -> Mesh:
    """Surface of revolution of an (r, z) profile about Z, ordered from bottom to top; open ends are capped."""
    profile = [(max(0.0, float(r)), float(z)) for r, z in profile]
    theta = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    rings = np.stack([np.stack([r * np.cos(theta), r * np.sin(theta), np.full(segments, z)], 1) for r, z in profile])
    v = rings.reshape(-1, 3)
    faces = [_grid_faces(len(profile), segments)]
    centres = []
    for ring_no, flip in ((0, True), (len(profile) - 1, False)):
        r, z = profile[ring_no]
        if r > 1e-9:
            index = len(v) + len(centres)
            centres.append((0, 0, z))
            faces.append(_fan(np.arange(segments) + ring_no * segments, index, flip))
    if centres:
        v = np.concatenate([v, centres])
    return weld(Mesh(v, np.concatenate(faces)))


def weld(mesh: Mesh, decimals: int = 7) -> Mesh:
    """Merge coincident vertices and drop the triangles that collapse (cone tips, poles)."""
    unique, inverse = np.unique(np.round(mesh.vertices, decimals), axis=0, return_inverse=True)
    f = inverse.reshape(-1)[mesh.faces]
    keep = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    return Mesh(unique, f[keep])


def ellipsoid(size, segments: int = 20, rings: int = 12) -> Mesh:
    phi = np.linspace(-np.pi / 2, np.pi / 2, rings + 1)
    profile = [(np.cos(p) if 0 < i < rings else 0.0, np.sin(p)) for i, p in enumerate(phi)]
    return revolve(profile, segments).transformed(scale=np.abs(size) / 2)


def torus(radius: float, tube_radius: float, segments: int = 32, sides: int = 12) -> Mesh:
    u = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    w = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    uu, ww = np.meshgrid(u, w, indexing="ij")
    r = radius + tube_radius * np.cos(ww)
    v = np.stack([r * np.cos(uu), r * np.sin(uu), tube_radius * np.sin(ww)], -1).reshape(-1, 3)
    faces = []
    for i in range(segments):
        for j in range(sides):
            a, b = i * sides + j, ((i + 1) % segments) * sides + j
            c, d = ((i + 1) % segments) * sides + (j + 1) % sides, i * sides + (j + 1) % sides
            faces += [(a, b, c), (a, c, d)]
    return Mesh(v, faces)


# ---------------------------------------------------------------------------------------------- polygons
def _cross2(o, a, b) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def triangulate(points: np.ndarray) -> list[tuple[int, int, int]]:
    """Ear clipping of a simple counter-clockwise polygon. Raises ValueError for self-intersecting input."""
    ids = list(range(len(points)))
    out = []
    while len(ids) > 3:
        for k in range(len(ids)):
            i, j, m = ids[k - 1], ids[k], ids[(k + 1) % len(ids)]
            a, b, c = points[i], points[j], points[m]
            if _cross2(a, b, c) <= 1e-12:
                continue
            if any(
                _cross2(a, b, points[p]) >= -1e-12
                and _cross2(b, c, points[p]) >= -1e-12
                and _cross2(c, a, points[p]) >= -1e-12
                for p in ids
                if p not in (i, j, m)
            ):
                continue
            out.append((i, j, m))
            del ids[k]
            break
        else:
            raise ValueError("polygon is degenerate or crosses itself; list the outline points in order")
    out.append(tuple(ids))
    return out


def prism(points, depth: float) -> Mesh:
    """Polygon in the XY plane extruded along Z, centred on z=0."""
    p = np.asarray(points, dtype=np.float64)
    keep = np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1) > 1e-9
    p = p[keep]
    if len(p) < 3:
        raise ValueError("a polygon needs at least 3 distinct points")
    x, y = p[:, 0], p[:, 1]
    area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    if abs(area) < 1e-10:
        raise ValueError("the polygon has no area")
    if area < 0:
        p = p[::-1]
    n = len(p)
    v = np.concatenate([np.c_[p, np.full(n, -depth / 2)], np.c_[p, np.full(n, depth / 2)]])
    caps = triangulate(p)
    faces = [(a, c, b) for a, b, c in caps] + [(a + n, b + n, c + n) for a, b, c in caps]
    for i in range(n):
        j = (i + 1) % n
        faces += [(i, j, j + n), (i, j + n, i + n)]
    return Mesh(v, faces)


def _clip_openings(openings, hw: float, hh: float) -> list[tuple]:
    """(x0, x1, z0, z1) of every opening, clipped to the slab; degenerate ones are dropped."""
    holes = []
    for x, z, w, h in openings:
        x0, x1 = np.clip([x - w / 2, x + w / 2], -hw, hw)
        z0, z1 = np.clip([z - h / 2, z + h / 2], -hh, hh)
        if x1 - x0 > 1e-6 and z1 - z0 > 1e-6:
            holes.append((x0, x1, z0, z1))
    return holes


def _cell_quads(solid: np.ndarray, i: int, k: int, x0, x1, z0, z1, t: float) -> list[tuple]:
    """Faces of the solid grid cell (i, k): front, back and the sides that border an empty cell."""
    quads = [
        ((x0, -t, z0), (x1, -t, z0), (x1, -t, z1), (x0, -t, z1)),  # front
        ((x1, t, z0), (x0, t, z0), (x0, t, z1), (x1, t, z1)),  # back
    ]
    if i == 0 or not solid[i - 1, k]:
        quads.append(((x0, t, z0), (x0, -t, z0), (x0, -t, z1), (x0, t, z1)))
    if i == solid.shape[0] - 1 or not solid[i + 1, k]:
        quads.append(((x1, -t, z0), (x1, t, z0), (x1, t, z1), (x1, -t, z1)))
    if k == 0 or not solid[i, k - 1]:
        quads.append(((x0, t, z0), (x1, t, z0), (x1, -t, z0), (x0, -t, z0)))
    if k == solid.shape[1] - 1 or not solid[i, k + 1]:
        quads.append(((x0, -t, z1), (x1, -t, z1), (x1, t, z1), (x0, t, z1)))
    return quads


def panel(width: float, height: float, thickness: float, openings=()) -> Mesh:
    """Upright slab in the XZ plane with rectangular holes.

    ``openings`` are (x, z, width, height) with x, z the hole centre relative to the slab centre. The slab is cut into
    grid cells and only the faces between a solid and an empty cell are emitted, so the result stays watertight.
    """
    hw, hh = width / 2, height / 2
    holes = _clip_openings(openings, hw, hh)
    xs = np.unique(np.round([-hw, hw, *(v for h in holes for v in h[:2])], 7))
    zs = np.unique(np.round([-hh, hh, *(v for h in holes for v in h[2:])], 7))
    cx, cz = (xs[:-1] + xs[1:]) / 2, (zs[:-1] + zs[1:]) / 2
    solid = np.ones((len(cx), len(cz)), dtype=bool)
    for x0, x1, z0, z1 in holes:
        solid[np.ix_((cx > x0) & (cx < x1), (cz > z0) & (cz < z1))] = False
    index: dict[tuple, int] = {}
    verts, faces = [], []

    def vid(x, y, z):
        key = (x, y, z)
        if key not in index:
            index[key] = len(verts)
            verts.append(key)
        return index[key]

    def quad(a, b, c, d):
        i = [vid(*p) for p in (a, b, c, d)]
        faces.extend([(i[0], i[1], i[2]), (i[0], i[2], i[3])])

    t = thickness / 2
    for i, k in np.argwhere(solid):
        for corners in _cell_quads(solid, i, k, xs[i], xs[i + 1], zs[k], zs[k + 1], t):
            quad(*corners)
    return Mesh(verts, faces)


# ---------------------------------------------------------------------------------------------- curves
def smooth_path(points, samples_per_segment: int = 6) -> np.ndarray:
    """Catmull-Rom spline through the points."""
    p = np.asarray(points, dtype=np.float64)
    if len(p) < 3:
        return p
    ext = np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]])
    t = np.linspace(0, 1, samples_per_segment, endpoint=False)[:, None]
    out = []
    for i in range(1, len(ext) - 2):
        a, b, c, d = ext[i - 1 : i + 3]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3))
    return np.concatenate([*out, p[-1:]])


def tube(points, radius: float, end_radius: float | None = None, sides: int = 8, smooth: bool = True) -> Mesh:
    """Round sweep along a polyline, radius interpolated from start to end, both ends capped."""
    p = smooth_path(points) if smooth else np.asarray(points, dtype=np.float64)
    p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-7]]
    if len(p) < 2:
        raise ValueError("a tube needs at least 2 distinct points")
    tangents = np.gradient(p, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-12
    radii = np.linspace(radius, radius if end_radius is None else end_radius, len(p))
    normal = np.cross(tangents[0], (0, 0, 1) if abs(tangents[0][2]) < 0.9 else (1, 0, 0))
    rings = []
    theta = np.linspace(0, 2 * np.pi, sides, endpoint=False)[:, None]
    for point, t, r in zip(p, tangents, radii):
        normal = normal - t * (normal @ t)  # parallel transport: no twisting
        normal /= np.linalg.norm(normal) + 1e-12
        binormal = np.cross(t, normal)
        rings.append(point + r * (np.cos(theta) * normal + np.sin(theta) * binormal))
    v = np.concatenate([*rings, p[:1], p[-1:]])
    faces = [
        _grid_faces(len(p), sides),
        _fan(np.arange(sides), len(v) - 2, True),
        _fan(np.arange(sides) + (len(p) - 1) * sides, len(v) - 1, False),
    ]
    return weld(Mesh(v, np.concatenate(faces)))


# ---------------------------------------------------------------------------------------------- organic
def _random_unit(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3)
    return v / (np.linalg.norm(v) + 1e-12)


def leaves(centres: np.ndarray, size: float, shape: str, rng: np.random.Generator) -> Mesh:
    """Small double-sided cards (open surfaces) at ``centres``: 'blade' (diamond), 'needle' (thin) or 'disc'."""
    outlines = {
        "blade": [(1, 0), (0, 0.45), (-1, 0), (0, -0.45)],
        "needle": [(1, 0), (0, 0.12), (-1, 0), (0, -0.12)],
        "disc": [(np.cos(a), np.sin(a)) for a in np.linspace(0, 2 * np.pi, 7)[:-1]],
    }
    outline = np.array(outlines[shape]) * size / 2
    k = len(outline)
    verts, faces = [], []
    for i, c in enumerate(centres):
        u = _random_unit(rng)
        w = np.cross(u, _random_unit(rng))
        w /= np.linalg.norm(w) + 1e-12
        verts.extend(c + outline[:, :1] * u + outline[:, 1:] * w)
        base = i * k
        faces.extend((base, base + j, base + j + 1) for j in range(1, k - 1))
    return Mesh(verts, faces) if verts else Mesh()


def foliage(size, count: int, leaf_size: float, shape: str, rng: np.random.Generator) -> Mesh:
    """``count`` cards filling an ellipsoid of ``size``, denser towards its surface."""
    d = rng.normal(size=(count, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    r = rng.random(count) ** 0.25
    return leaves(d * r[:, None] * np.abs(size) / 2, leaf_size, shape, rng)


def branching(
    height: float,
    radius: float,
    rng: np.random.Generator,
    levels: int = 2,
    branches: int = 6,
    angle: float = 60.0,
    length_ratio: float = 0.45,
    start: float = 0.3,
    upward: float = 0.2,
    wobble: float = 0.08,
    max_tubes: int = 600,
) -> tuple[Mesh, np.ndarray]:
    """Recursive branching structure growing from the origin along +Z. Returns the wood and the tip points."""
    parts: list[Mesh] = []
    tips: list[np.ndarray] = []

    def grow(origin, direction, length, r, depth):
        if len(parts) >= max_tubes:
            return
        pts = [origin]
        for i in range(1, 4):
            pts.append(origin + direction * length * i / 3 + _random_unit(rng) * wobble * length * (i < 3))
        pts = np.array(pts)
        parts.append(tube(pts, r, r * 0.3, sides=8 if depth == 0 else 5, smooth=depth == 0))
        if depth >= levels:
            tips.extend([pts[-1], pts[2]])
            return
        count = branches if depth == 0 else max(2, branches // 2)
        golden = rng.random() * 360
        for i in range(count):
            f = start + (1 - start) * (i + rng.random() * 0.6) / count  # position along the parent
            seg = min(int(f * 3), 2)
            base = pts[seg] + (pts[seg + 1] - pts[seg]) * (f * 3 - seg)
            side = np.cross(direction, (0, 0, 1) if abs(direction[2]) < 0.9 else (1, 0, 0))
            side /= np.linalg.norm(side)
            turn = np.radians(golden + i * 137.5)
            side = side * np.cos(turn) + np.cross(direction, side) * np.sin(turn)
            tilt = np.radians(angle * rng.uniform(0.85, 1.15))
            child = direction * np.cos(tilt) + side * np.sin(tilt) + np.array((0, 0, upward))
            child /= np.linalg.norm(child)
            child_length = length * length_ratio * (1.15 - 0.6 * f) * rng.uniform(0.85, 1.15)
            grow(base, child, child_length, r * (1 - 0.7 * f) * 0.6, depth + 1)
        tips.append(pts[-1])

    grow(np.zeros(3), np.array((0.0, 0.0, 1.0)), float(height), float(radius), 0)
    return merge(parts), np.array(tips)
