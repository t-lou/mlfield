"""Builds a .blend (and optionally .glb and a render) from a scene bundle. Runs *inside* Blender or with ``bpy``:

    blender --background --factory-startup --python blender_scene.py -- BUNDLE_DIR --blend out.blend [--render out.png]
    python blender_scene.py -- BUNDLE_DIR --blend out.blend          # with the ``bpy`` wheel

It only imports ``bpy``, ``numpy`` and the standard library, and it only reads data (``bundle.json``, ``meshes.npz``).
"""

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np


def linear(c):
    """sRGB -> linear, which is what Blender's color sockets expect."""
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c) + (1.0,)


def make_material(spec):
    material = bpy.data.materials.new(spec["name"])
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Roughness"].default_value = spec["roughness"]
    bsdf.inputs["Metallic"].default_value = spec["metallic"]
    bsdf.inputs["Base Color"].default_value = linear(spec["color"])
    material.diffuse_color = linear(spec["color"])
    if spec["opacity"] < 1:
        bsdf.inputs["Alpha"].default_value = spec["opacity"]
    if spec["emission"] > 0:
        bsdf.inputs["Emission Color"].default_value = linear(spec["color"])
        bsdf.inputs["Emission Strength"].default_value = spec["emission"]
    pattern = spec["pattern"]
    if pattern == "solid":
        return material

    coords = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    links.new(coords.outputs["Object"], mapping.inputs["Vector"])
    frequency = 1.0 / max(spec["scale"], 1e-3)
    mapping.inputs["Scale"].default_value = (frequency,) * 3
    if pattern == "grain":  # stretched along X
        mapping.inputs["Scale"].default_value = (frequency * 0.3, frequency * 4, frequency * 4)
    if pattern == "bricks":
        texture = nodes.new("ShaderNodeTexBrick")
        # the brick texture works in XY: lay it on vertical surfaces as (x + y, z)
        split = nodes.new("ShaderNodeSeparateXYZ")
        add = nodes.new("ShaderNodeMath")
        join = nodes.new("ShaderNodeCombineXYZ")
        links.new(mapping.outputs["Vector"], split.inputs[0])
        links.new(split.outputs["X"], add.inputs[0])
        links.new(split.outputs["Y"], add.inputs[1])
        links.new(add.outputs[0], join.inputs["X"])
        links.new(split.outputs["Z"], join.inputs["Y"])
        links.new(join.outputs[0], texture.inputs["Vector"])
        texture.inputs["Color1"].default_value = linear(spec["color"])
        texture.inputs["Color2"].default_value = linear(spec["color"])
        texture.inputs["Mortar"].default_value = linear(spec["color2"])
        texture.inputs["Scale"].default_value = 1.0
        color, factor = texture.outputs["Color"], texture.outputs["Color"]
    else:
        if pattern == "cells":
            texture = nodes.new("ShaderNodeTexVoronoi")
            factor = texture.outputs["Color"]
        elif pattern == "stripes":
            texture = nodes.new("ShaderNodeTexWave")
            factor = texture.outputs["Color"]
        else:  # noise, grain
            texture = nodes.new("ShaderNodeTexNoise")
            texture.inputs["Scale"].default_value = 1.0
            texture.inputs["Detail"].default_value = 4.0
            factor = texture.outputs["Fac"]
        links.new(mapping.outputs["Vector"], texture.inputs["Vector"])
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.35
        ramp.color_ramp.elements[0].color = linear(spec["color"])
        ramp.color_ramp.elements[1].position = 0.65
        ramp.color_ramp.elements[1].color = linear(spec["color2"])
        links.new(factor, ramp.inputs["Fac"])
        color = ramp.outputs["Color"]
    links.new(color, bsdf.inputs["Base Color"])
    if spec["bump"] > 0:
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = spec["bump"]
        bump.inputs["Distance"].default_value = min(spec["scale"] * 0.15, 0.05)
        links.new(factor, bump.inputs["Height"])
        links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return material


def empty(name, collection, parent=None):
    obj = bpy.data.objects.new(name, None)
    collection.objects.link(obj)
    obj.parent = parent
    return obj


def build(bundle_dir: Path):
    bundle = json.loads((bundle_dir / "bundle.json").read_text(encoding="utf-8"))
    arrays = np.load(bundle_dir / "meshes.npz")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    materials = {m["name"]: make_material(m) for m in bundle["materials"]}
    datablocks, groups = {}, {}
    for node in bundle["objects"]:
        collection = scene.collection
        parent = groups.get(node["id"])
        if parent is None:
            parent = groups[node["id"]] = empty(node["id"], collection)
            parent.location = node["position"]
            parent.rotation_euler = (0, 0, math.radians(node["yaw"]))
            parent.scale = node["scale"]
        components = {}
        for part in node["parts"]:
            holder = parent
            if part["component"]:
                holder = components.get(part["component"])
                if holder is None:
                    holder = components[part["component"]] = empty(
                        f"{node['id']}/{part['component']}", collection, parent
                    )
            key = part["mesh"]
            mesh = datablocks.get(key)
            if mesh is None:  # instances of one variant share their mesh data
                mesh = datablocks[key] = bpy.data.meshes.new(key)
                mesh.from_pydata(arrays[f"{key}.v"].tolist(), [], arrays[f"{key}.f"].tolist())
                mesh.materials.append(materials[part["material"]])
                mesh.validate()
                mesh.update()
            obj = bpy.data.objects.new(f"{node['id']}/{part['name']}", mesh)
            obj.parent = holder
            collection.objects.link(obj)

    light = bundle["light"]
    sun_data = bpy.data.lights.new("sun", "SUN")
    sun_data.energy = 3.0 * light["strength"]
    sun_data.color = linear(light["color"])[:3]
    sun = bpy.data.objects.new("sun", sun_data)
    sun.rotation_euler = (math.radians(90 - light["elevation_deg"]), 0, math.radians(180 - light["azimuth_deg"]))
    scene.collection.objects.link(sun)
    world = bpy.data.worlds.new("sky")
    world.use_nodes = True
    background = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    background.inputs["Color"].default_value = linear(light["sky"])
    background.inputs["Strength"].default_value = 0.8
    scene.world = world

    camera = bundle["camera"]
    camera_data = bpy.data.cameras.new("camera")
    camera_data.angle = math.radians(camera["fov_deg"])
    cam = bpy.data.objects.new("camera", camera_data)
    scene.collection.objects.link(cam)
    cam.location = camera["position"]
    target = empty("camera_target", scene.collection)
    target.location = camera["target"]
    track = cam.constraints.new("TRACK_TO")
    track.target, track.track_axis, track.up_axis = target, "TRACK_NEGATIVE_Z", "UP_Y"
    scene.camera = cam
    return scene


def main(argv=None):
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--blend", type=Path, required=True)
    parser.add_argument("--glb", type=Path)
    parser.add_argument("--render", type=Path)
    parser.add_argument("--engine", choices=("cycles", "eevee"), default="cycles")
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--height", type=int, default=500)
    args = parser.parse_args(argv)
    scene = build(args.bundle)
    scene.render.resolution_x, scene.render.resolution_y = args.width, args.height
    if args.engine == "cycles":
        scene.render.engine = "CYCLES"
        scene.cycles.samples = args.samples
        scene.cycles.device = "CPU"
    else:
        for name in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):  # the identifier differs between Blender versions
            try:
                scene.render.engine = name
                break
            except TypeError:
                continue
    args.blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(args.blend.resolve()))
    if args.glb:
        bpy.ops.export_scene.gltf(filepath=str(args.glb.resolve()))
    if args.render:
        scene.render.filepath = str(args.render.resolve())
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
