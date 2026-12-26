"""Prompt texts. They describe the data formats and generic geometry operations only: no knowledge about particular
objects belongs here (``test_scene_generation.py`` checks that)."""

import json


def _j(data) -> str:
    return json.dumps(data, separators=(",", ":"))


def planner(description: str, max_objects: int) -> str:
    return f"""Turn the description into a scene plan.

Description: {description}

JSON fields:
- summary: one sentence
- environment: setting ("indoor"|"outdoor"), size [floor width, floor depth, wall height], ground (material name),
  walls (material name), time_of_day
- objects (at most {max_objects}): id, name, description (shape and condition, from the text), quantity (vague words
  like "several" mean a concrete number), size [width x, depth y, height z] of ONE, kind ("solid", or "ground_strip"
  for a long flat feature lying in the ground; its size is [width, length, 0.1]), depth (ground_strip only: how far
  its bed is sunk below the ground, 0 if it lies flat), attributes (each stated property),
  vary (true if copies naturally differ in size, false for a manufactured set), explicit (true if the text names it)
- relations: subject, relation (on, under, inside, next_to, left_of, right_of, in_front_of, behind, around, across,
  along, on_wall, above, facing), target (an object id; for on_wall: "left", "right" or "back"), hard (true if stated)
- soft_assumptions: what you assumed; free_parameters: what may vary

Every object and property in the text must appear. Do not add the floor, ground, walls or sky as objects."""


def reviewer(description: str, plan: dict) -> str:
    return f"""Review this scene plan against the description.

Description: {description}
Plan: {_j(plan)}

Look for: missing objects or properties, wrong quantities, contradictory relations, unsupported assumptions,
implausible sizes, unclear placement, missing environment. Each finding needs a concrete correction (which field to
change and to what). If the plan is right, approved=true and findings=[].
JSON fields: approved, findings [{{target, problem, correction}}]"""


def revise(description: str, plan: dict, findings: list, max_objects: int) -> str:
    return f"""{planner(description, max_objects)}

Current plan: {_j(plan)}
Apply these corrections and keep everything else unchanged: {_j(findings)}"""


def art(description: str, plan: dict) -> str:
    names = [o["name"] for o in plan["objects"]]
    return f"""Define one visual style for a moderately realistic, game-quality rendering of this scene.

Description: {description}
Objects: {", ".join(names)}

JSON fields: style, detail_priorities, acceptable_simplifications, palette (colors and materials in words),
lighting {{sun_azimuth (180 = from the camera side, 90 = from the right, 270 = from the left), sun_elevation
(low for morning or evening), sun_color [r,g,b 0..1], sun_strength 0.5..1.5, ambient_color, sky_color}}"""


def architect(obj: dict, style: str, box, path: str, can_decompose: bool) -> str:
    nest = (
        "Set decompose=true only for a component that is itself made of several different sub-assemblies."
        if can_decompose
        else "decompose must be false."
    )
    return f"""Break this into its main structural components.

Object: {obj["name"]}. {obj["description"]} Properties: {"; ".join(obj.get("attributes", [])) or "none stated"}
Part to break down: {path}
Its bounding box [x, y, z]: {[round(float(v), 2) for v in box]}
Style: {style}

JSON field components (2 to 8 in most cases), each:
- name, description (what it looks like, how it is built, its material)
- size [x, y, z] of one copy
- position [x, y, z] of the centre of its base inside the box (z=0 is the bottom)
- attach {{to: earlier component name, side: top|bottom|left|right|front|back}} to rest it against another one
  (then position is an offset from there, usually [0,0,0])
- repeat for identical copies, instead of listing them:
  {{kind:"linear",count,step[x,y,z]}} | {{kind:"radial",count,radius}} | {{kind:"grid",counts[nx,ny,nz],step}} |
  {{kind:"mirror",axes:"x"|"y"|"xy"}} (position one, the others are reflections through the centre)
- decompose, essential
{nest} Cover the main body, what carries it, openings, and the secondary details that make it recognizable."""


GEOMETRY_REFERENCE = """Each part has name, shape, material (a short surface name) and position [x,y,z].
Shapes (position is the centre unless noted):
- box: size[x,y,z], bevel, cuts[{shape:box|cylinder|ellipsoid, size, position (from the part centre)}] for holes
- cylinder: radius, height, top_radius (0 = cone), axis x|y|z, segments, cuts
- ellipsoid: size[x,y,z], cuts
- torus: radius, tube_radius, axis
- prism: points[[u,v],...] outline in order, depth, axis (y: points are x,z; x: y,z; z: x,y). Position = outline origin.
- revolve: profile[[radius,z],...] from bottom to top, around Z. Position = base.
- tube: path[[x,y,z],...], radius, end_radius. For curved or slanted members; path points are relative to position.
- panel: upright slab; width, height, thickness, facing y|x, openings[{x,z,width,height}] (from the slab centre)
- branching: recursive branches growing up from position; height, radius, levels 1-3, branches, angle from the parent,
  length_ratio, start (bare fraction), upward -1..1, leaf_material, leaf_shape blade|needle|disc, leaf_size,
  leaves_per_tip
- foliage: cloud of small cards; size[x,y,z], count, leaf_size, leaf_shape
Optional on every part: rotation[x,y,z]; attach{to: earlier part, side} (then position is an offset from the contact);
repeat (linear|radial|grid|mirror as for components, plus jitter, turn_jitter, size_jitter, missing = fraction left
out, for wear and irregularity); roughen (surface noise in m), taper (top scale), twist, bend (degrees);
detached=true if it must not touch anything."""


def geometry(obj: dict, component: dict, style: str, level: int) -> str:
    detail = {
        1: "Only the main silhouette, a few parts.",
        2: "Include secondary structure: frames, edges, supports, openings, natural variation. Typically 4-12 parts.",
        3: "Include secondary structure and small details: frames, trim, joints, edges, wear. Typically 5-15 parts.",
    }[level]
    size = [round(float(v), 2) for v in component["size"]]
    return f"""Construct one component from generic geometry.

Object: {obj["name"]}. {obj["description"]}
Component: {component["name"]}. {component["description"]}
The component must fill a box of size {size}, x from {-size[0] / 2:.2f} to {size[0] / 2:.2f},
y from {-size[1] / 2:.2f} to {size[1] / 2:.2f}, z from 0 to {size[2]:.2f}. Parts must touch each other.
Style: {style}
{detail}

{GEOMETRY_REFERENCE}
JSON field: parts"""


def repair(obj: dict, component: dict, recipe: dict, findings: list, history: list) -> str:
    size = [round(float(v), 2) for v in component["size"]]
    return f"""Fix a component with as few changes as possible.

Object: {obj["name"]}. {obj["description"]}
Required properties: {"; ".join(obj.get("attributes", [])) or "none stated"}
Component: {component["name"]}. {component["description"]} Required box size {size}, base at z=0.
Current parts: {_j(recipe["parts"])}
Problems: {_j([f["message"] for f in findings])}
Earlier attempts that did not help: {_j(history) if history else "none"}

{GEOMETRY_REFERENCE}
JSON field edits: [{{action: "replace"|"add"|"remove", name (part name), part (complete part, not for remove)}}]
Keep the parts that are fine."""


def critique(obj: dict, summary: list) -> str:
    return f"""Judge from this construction data whether the object will be recognizable and plausible. You cannot see
it; only report problems that follow from the data.

Object: {obj["name"]}. {obj["description"]}
Required properties: {"; ".join(obj.get("attributes", [])) or "none stated"}
Components and parts (sizes in m): {_j(summary)}

JSON fields: approved, findings [{{target (component name), problem, correction}}]"""


def visual(obj_names: list, description: str) -> str:
    return f"""These are renders of a 3D scene. The description was: {description}
Objects that should be visible: {", ".join(obj_names)}

Report only what you can see: unrecognizable objects, wrong proportions, missing structural details, inconsistent
materials, poor composition, unnatural geometry, lighting problems.
JSON fields: approved, findings [{{target (object name or "scene"), problem, correction}}]"""


def materials(names: list, context: list, style: str, palette: list) -> str:
    return f"""Define the surface materials of a scene. Define EVERY name in this list: {", ".join(names)}
Where they are used: {_j(context)}
Style: {style} Palette: {"; ".join(palette)}

JSON field materials, each: name, color [r,g,b 0..1], color2 (the second tone of the pattern), roughness, metallic,
pattern (solid, noise, grain = long streaks, bricks = courses with joints, cells = irregular patches, stripes),
scale (size of one pattern feature in m), bump 0..1, opacity, emission. Natural surfaces are never one flat color:
use two clearly different tones and a pattern."""
