"""World-space scene from object meshes and the layout: ground, walls, camera, light, and all output files."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from components.geometry import shapes
from components.geometry.export import write_obj, write_ply
from components.geometry.materials import Material, surface_color
from components.geometry.mesh import Mesh, merge, rotation_matrix, subdivide
from components.geometry.noise import fbm
from components.geometry.render import Camera, Light, render, save_png
from experiments.scene_generation import schemas as S
from experiments.scene_generation.blueprint import BuiltPart
from experiments.scene_generation.layout import WALL_THICKNESS, Instance, Layout

DEFAULT_MATERIAL = Material("default", (0.6, 0.6, 0.6), (0.5, 0.5, 0.5))


@dataclass
class Node:
    """One placed thing: parts in its own frame plus a transform (instances of a variant share the parts)."""

    id: str
    object_id: str
    mesh_key: str
    parts: list[BuiltPart]
    position: tuple = (0.0, 0.0, 0.0)
    yaw: float = 0.0
    scale: tuple = (1.0, 1.0, 1.0)

    def world(self, part: BuiltPart) -> Mesh:
        return part.mesh.transformed(rotation_matrix((0, 0, self.yaw)), self.position, self.scale)


def support_height(node: Node, xy) -> float | None:
    """Highest point of the node's surfaces straight above / below ``xy`` (where something can stand)."""
    best = None
    for part in node.parts:
        mesh = node.world(part)
        a, b, c = (mesh.vertices[mesh.faces[:, i]] for i in range(3))
        area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        flat = np.abs(area) > 1e-9
        a, b, c, area = a[flat], b[flat], c[flat], area[flat]
        w0 = ((b[:, 0] - xy[0]) * (c[:, 1] - xy[1]) - (b[:, 1] - xy[1]) * (c[:, 0] - xy[0])) / area
        w1 = ((c[:, 0] - xy[0]) * (a[:, 1] - xy[1]) - (c[:, 1] - xy[1]) * (a[:, 0] - xy[0])) / area
        w2 = 1 - w0 - w1
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        if inside.any():
            z = float((w0 * a[:, 2] + w1 * b[:, 2] + w2 * c[:, 2])[inside].max())
            best = z if best is None else max(best, z)
    return best


def _ribbon(points: np.ndarray, width: float, z: float) -> Mesh:
    tangent = np.gradient(points, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    side = np.stack([tangent[:, 1], -tangent[:, 0]], 1) * width / 2  # to the right of the direction of travel
    v = np.concatenate([np.c_[points - side, np.full(len(points), z)], np.c_[points + side, np.full(len(points), z)]])
    n = len(points)
    faces = [t for i in range(n - 1) for t in ((i, n + i, n + i + 1), (i, n + i + 1, i + 1))]
    return Mesh(v, faces)


def _indoor_nodes(env, layout: Layout) -> list[Node]:
    """Floor and the walls that were asked for."""
    w, d = layout.extent
    floor = shapes.box((w, d, 0.1)).transformed(translation=(0, 0, -0.05))
    nodes = [Node("floor", "environment", "floor", [BuiltPart("floor", env.ground, floor)])]
    height = float(np.clip(env.size[2], 2.0, 8.0))
    walls = []
    for wall, length in ((side, w if side == "back" else d) for side in env.wall_sides):
        holes = []
        for along, z, width, tall in layout.wall_openings.get(wall, []):
            u = -along if wall == "right" else along  # the panel is turned to the wall it belongs to
            holes.append((u, z + tall / 2 - height / 2, width, tall))
        mesh = shapes.panel(length, height, WALL_THICKNESS, holes)
        turn, position = {
            "back": (0, (0, d / 2, height / 2)),
            "left": (90, (-w / 2, 0, height / 2)),
            "right": (-90, (w / 2, 0, height / 2)),
        }[wall]
        walls.append(BuiltPart(f"wall_{wall}", env.walls, mesh.transformed(rotation_matrix((0, 0, turn)), position)))
    if walls:
        nodes.append(Node("walls", "environment", "walls", walls))
    return nodes


def _ground_mesh(layout: Layout, strips: dict, seed: int) -> Mesh:
    """Uneven ground with a bed for every strip that has a depth."""
    w, d = layout.extent
    cell = float(np.clip(max(w, d) / 160, 0.1, 0.5))
    for s in layout.strips:
        if strips[s.object_id].depth:
            cell = min(cell, max(s.width / 8, 0.1))
    nx, ny = int(min(w / cell, 220)) + 1, int(min(d / cell, 220)) + 1
    x, y = np.meshgrid(np.linspace(-w / 2, w / 2, nx), np.linspace(-d / 2, d / 2, ny))
    z = (fbm(np.c_[x.ravel() / 3, y.ravel() / 3, np.zeros(x.size)], seed) - 0.5).reshape(x.shape) * 0.05 - 0.02
    for strip in layout.strips:
        depth = strips[strip.object_id].depth
        if depth <= 0:
            continue
        centre = np.interp(y, strip.points[:, 1], strip.points[:, 0])
        slope = np.interp(y, strip.points[:, 1], np.gradient(strip.points[:, 0], strip.points[:, 1]))
        distance = np.abs(x - centre) / np.sqrt(1 + slope**2)
        t = np.clip((strip.width * 0.65 - distance) / (strip.width * 0.3), 0, 1)
        z = z * (1 - t) - depth * t * t * (3 - 2 * t)
    v = np.stack([x, y, z], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(ny - 1), np.arange(nx - 1), indexing="ij")
    a = (i * nx + j).ravel()
    faces = np.concatenate([np.stack([a, a + 1, a + nx + 1], 1), np.stack([a, a + nx + 1, a + nx], 1)])
    return Mesh(v, faces)


def environment_nodes(plan: S.ScenePlan, layout: Layout, seed: int) -> list[Node]:
    env = plan.environment
    if env.setting == "indoor":
        return _indoor_nodes(env, layout)
    nodes = []
    if env.setting == "studio":  # nothing that was not asked for
        return nodes

    strips = {o.id: o for o in plan.objects if o.kind == "ground_strip"}
    ground = BuiltPart("ground", env.ground, _ground_mesh(layout, strips, seed))
    nodes.append(Node("ground", "environment", "ground", [ground]))
    for strip in layout.strips:
        depth = strips[strip.object_id].depth
        level = -0.4 * depth if depth else 0.02
        ribbon = _ribbon(strip.points, strip.width * (1.15 if depth else 1.0), level)
        part = BuiltPart("surface", strip.object_id, ribbon)
        nodes.append(Node(strip.object_id, strip.object_id, strip.object_id, [part]))
    return nodes


def instance_node(instance: Instance, mesh_key: str, parts: list[BuiltPart]) -> Node:
    return Node(
        instance.id,
        instance.object_id,
        mesh_key,
        parts,
        tuple(float(v) for v in instance.position),
        float(instance.yaw),
        tuple(float(v) for v in instance.scale),
    )


def frame_camera(plan: S.ScenePlan, layout: Layout, nodes: list[Node], aspect: float) -> Camera:
    """A three-quarter view from the front that fits all placed objects."""
    corners = []
    for node in nodes:
        if node.object_id == "environment" or node.object_id in {s.object_id for s in layout.strips}:
            continue
        for part in node.parts:
            low, high = node.world(part).bounds()
            corners += [(x, y, z) for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]
    indoor = plan.environment.setting == "indoor"
    if indoor or not corners:
        w, d = layout.extent
        corners += [(x * w / 2, y * d / 2, 0) for x in (-1, 1) for y in (-0.7, 1)]
    corners = np.array(corners)
    target = (corners.min(axis=0) + corners.max(axis=0)) / 2
    azimuth, elevation = np.radians(-8 if indoor else -24), np.radians(33 if indoor else 24)
    back = np.array([np.sin(azimuth) * np.cos(elevation), -np.cos(azimuth) * np.cos(elevation), np.sin(elevation)])
    forward = -back
    right = np.cross(forward, (0, 0, 1))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    fov = 55.0 if indoor else 45.0
    tan_x = np.tan(np.radians(fov) / 2) * 0.92
    tan_y = tan_x / aspect
    rel = corners - target
    needed = np.maximum(np.abs(rel @ right) / tan_x, np.abs(rel @ up) / tan_y) - rel @ forward
    distance = float(needed.max())
    return Camera(tuple(target + back * distance), tuple(target), fov)


def make_light(art: S.ArtDirection, indoor: bool) -> Light:
    lit = art.lighting

    def unit(c):
        return tuple(min(1.0, max(0.0, x / 255 if max(c) > 1 else x)) for x in c)

    azimuth, elevation = lit.sun_azimuth, lit.sun_elevation
    if indoor:  # the sun comes through the open front
        azimuth, elevation = float(np.clip(azimuth, 140, 220)), float(np.clip(elevation, 35, 65))
    else:  # keep the visible sides lit
        azimuth, elevation = float(np.clip(azimuth, 100, 260)), float(np.clip(elevation, 12, 75))
    ambient = unit(lit.ambient_color)
    brightness = max(sum(ambient) / 3, 1e-3)
    if not 0.3 <= brightness <= 0.65:
        ambient = tuple(min(1.0, c * float(np.clip(brightness, 0.3, 0.65)) / brightness) for c in ambient)
    return Light(azimuth, elevation, unit(lit.sun_color), lit.sun_strength, ambient, unit(lit.sky_color))


def world_parts(nodes: list[Node], materials: dict[str, Material]):
    out, owners = [], []
    for node in nodes:
        for part in node.parts:
            out.append((node.world(part), materials.get(part.material, DEFAULT_MATERIAL)))
            owners.append(node.id)
    return out, owners


def render_preview(path: Path, nodes, materials, camera, light, config, seed: int) -> dict[str, float]:
    """Writes the PNG and returns the visible fraction of the image per node."""
    parts, owners = world_parts(nodes, materials)
    coverage: dict[int, float] = {}
    image = render(parts, camera, light, config.width, config.height, config.shadows, seed, coverage)
    save_png(path, image)
    visible: dict[str, float] = {}
    for index, fraction in coverage.items():
        visible[owners[index]] = visible.get(owners[index], 0.0) + fraction
    return {node.id: round(visible.get(node.id, 0.0), 5) for node in nodes}


def write_outputs(out: Path, nodes: list[Node], materials: dict[str, Material], camera: Camera, light: Light, seed: int,
                  max_faces: int) -> dict:  # fmt: skip
    """scene.ply (vertex colors), scene.obj / .mtl, one PLY per object type, and the Blender bundle."""
    parts, _ = world_parts(nodes, materials)
    meshes, colors, obj_parts, total = [], [], [], 0
    budget = max(max_faces - sum(len(m.faces) for m, _ in parts), 0)
    index = 0
    for node in nodes:
        for part in node.parts:
            mesh, material = parts[index]
            index += 1
            obj_parts.append((f"{node.id}/{part.name}", mesh, material.name))
            fine = mesh
            if material.pattern != "solid" and budget > 0:  # vertex colors need vertices to show a pattern
                fine = subdivide(mesh, max(material.scale / 2, 0.08), len(mesh.faces) + budget // 4)
                budget -= len(fine.faces) - len(mesh.faces)
            meshes.append(fine)
            colors.append(surface_color(fine.vertices, material, seed))
            total += len(fine.faces)
    used = [(m, c) for m, c in zip(meshes, colors) if not m.empty]
    write_ply(out / "scene.ply", merge([m for m, _ in used]), np.concatenate([c for _, c in used]))
    write_obj(out / "scene.obj", obj_parts, {p[1].name: p[1].color for p in parts})

    seen = set()
    for node in nodes:
        if node.object_id == "environment" or node.object_id in seen:
            continue
        seen.add(node.object_id)
        pieces = [p.mesh for p in node.parts]
        tints = [surface_color(p.mesh.vertices, materials.get(p.material, DEFAULT_MATERIAL), seed) for p in node.parts]
        write_ply(out / "objects" / f"{node.object_id}.ply", merge(pieces), np.concatenate(tints))

    bundle_dir = out / "bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    arrays, objects = {}, []
    used_materials = {}
    for node in nodes:
        entries = []
        for i, part in enumerate(node.parts):
            if part.mesh.empty:
                continue
            key = f"{node.mesh_key}#{i}"
            arrays[f"{key}.v"], arrays[f"{key}.f"] = part.mesh.vertices, part.mesh.faces
            material = materials.get(part.material, DEFAULT_MATERIAL)
            used_materials[material.name] = asdict(material)
            entries.append({"name": part.name, "component": part.component, "material": material.name, "mesh": key})
        objects.append(
            {"id": node.id, "position": node.position, "yaw": node.yaw, "scale": node.scale, "parts": entries}
        )
    np.savez_compressed(bundle_dir / "meshes.npz", **arrays)
    bundle = {
        "objects": objects,
        "materials": list(used_materials.values()),
        "camera": asdict(camera),
        "light": asdict(light),
    }
    (bundle_dir / "bundle.json").write_text(json.dumps(bundle, indent=1), encoding="utf-8")
    return {"triangles": int(sum(len(m.faces) for m, _ in parts)), "ply_triangles": total}
