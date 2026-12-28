"""Prompt texts. They describe the data formats and generic geometry operations only: no knowledge about particular
objects belongs here (``test_scene_generation.py`` checks that)."""

import json


def _j(data) -> str:
    return json.dumps(data, separators=(",", ":"))


def planner(description: str, max_objects: int) -> str:
    return f"""Turn the description into a scene plan.

Description: {description}

Sizes describe the complete object, not one component. Estimate a realistic scale and aspect ratio in meters; use the
long dimension for objects that are visibly elongated.

JSON fields:
- summary: one sentence
- environment: size [floor width, floor depth, wall height], ground (material name), walls (material name),
  time_of_day
- objects (at most {max_objects}): id, name, description (shape and condition, from the text), quantity (vague words
  like "several" mean a concrete number), size [width x, depth y, height z] of ONE, kind ("solid", or "ground_strip"
  for a long flat feature lying in the ground; its size is [width, length, 0.1]), depth (ground_strip only: how far
  its bed is sunk below the ground, 0 if it lies flat),
  build ("shell": a nonliving thing whose recognisable form is ONE continuous body with a curved or sloping outline,
  such as moulded, streamlined or upholstered things; "assembled": made of separate flat or straight pieces;
  "organic": only living bodies or plants), attributes (each stated property),
  vary (true if copies naturally differ in size, false for a manufactured set), explicit (true if the text names it)
- relations: subject, relation (on, under, inside, next_to, left_of, right_of, in_front_of, behind, around, across,
  along, on_wall, above, facing), target (an object id; for on_wall: "left", "right" or "back"), hard (true if stated).
  Give every object except one scene anchor a placement relation. Include containment and support relations for
  components; use next_to only when the prompt gives no more precise placement.
- soft_assumptions: what you assumed; free_parameters: what may vary

Whatever is a part of an object (its inside, its fittings) belongs to that object's description, not to the list.
Every object and property in the text must appear. Do not add anything the text does not name or clearly need, and
no floor, ground, walls or sky as objects."""


def reviewer(description: str, plan: dict) -> str:
    return f"""Review this scene plan against the description.

Description: {description}
Plan: {_j(plan)}

Look for: missing objects or properties, wrong quantities, contradictory relations, unsupported assumptions,
implausible sizes, missing placement relations, unclear placement, missing environment. Treat valid hard relations as
constraints; do not replace one with a different relation to express a similar placement. Do not invent relation names.
Do not suggest additional objects unless the description explicitly names them or they are essential to represent a
named object. Each finding needs a concrete correction (which field to change and to what). If the plan is right,
approved=true and findings=[].
JSON fields: approved, findings [{{target, problem, correction}}]"""


def revise(description: str, plan: dict, findings: list, max_objects: int) -> str:
    return f"""{planner(description, max_objects)}

Current plan: {_j(plan)}
Apply these corrections only to existing fields and relations: {_j(findings)}
Do not add or remove objects or change existing hard relations. Use only the relation names in the schema. Keep every
existing object id and every other valid field unchanged."""


def art(description: str, plan: dict) -> str:
    names = [o["name"] for o in plan["objects"]]
    return f"""Define one visual style for a moderately realistic, game-quality rendering of this scene.

Description: {description}
Objects: {", ".join(names)}

JSON fields: style, detail_priorities, acceptable_simplifications, palette (colors and materials in words),
lighting {{sun_azimuth (180 = from the camera side, 90 = from the right, 270 = from the left), sun_elevation
(low for morning or evening), sun_color [r,g,b 0..1], sun_strength 0.5..1.5, ambient_color, sky_color}}"""


_PART_COUNT = {1: "3 to 6", 2: "5 to 10", 3: "7 to 16"}
_DETAIL = {1: "Only the main silhouette.", 2: "Include supports, frames and openings.", 3: "Include small details."}


def _object(obj: dict) -> str:
    stated = "; ".join(obj.get("attributes", [])) or "none stated"
    width, depth, height = (round(float(v), 2) for v in obj["size"])
    return f"""    Object: {obj["name"]}. {obj["description"]} Properties: {stated}
    Overall size of the complete object: width {width}, depth {depth}, height {height} (meters). The union of all parts
    must fill this envelope; include missing structure rather than making one part oversized."""


def blueprint(obj: dict, style: str, level: int, findings: list | None = None) -> str:
    fix = f"\nCorrect these problems of the last attempt: {_j(findings)}" if findings else ""
    return f"""Describe how one object is put together from solid parts. Give no coordinates: say how big each part is and
which earlier part it is attached to.

{_object(obj)}
Style: {style}

JSON field parts ({_PART_COUNT[level]} entries). The first is the central piece that the others hang on. Each has:
- name (unique)
- shape: box, cylinder, cone, sphere, ring, wedge (sloped top with a ridge), foliage (mass of leaves)
- width (left to right), depth (front to back), height (bottom to top) of ONE copy, in meters. A round shape takes its
  direction from these: an upright rod has a large height, a flat disc a small height, a lying rod a large width.
- for cylinders, axis (x, y or z) is the cylinder's long axis. State it explicitly whenever the dimensions do not
  uniquely identify it, especially for wheels and axles.
- material (short surface name)
- attach_to: name of an earlier part ("" for the first)
- side: the face of that part it sits against: top, bottom, left, right, front, back, or inside
  (front/back use depth as the face-normal axis; left/right use width; top/bottom use height). The face-normal
  dimension of an attached part is its thickness through that joint.
- arrange: one; corners (4 copies at the corners of the face); left_right or front_back (2 copies); row or ring
  (count copies). Copies are one entry: never list the same piece several times.
- use arrange=one for a separately named piece; use corners/row/ring only when one entry represents identical copies.
- count: only for row and ring
- align: for arrange one, move it to an edge of the face: center, left, right, front, back, top, bottom

Parts that carry the central piece are attached to its bottom. {_DETAIL[level]}
Keep every part within the complete object's stated overall size. Do not extend a part away from its parent face
unless that extension is required by the overall shape.
Format example with unrelated names: {{"parts":[{{"name":"block","shape":"box","width":1,"depth":0.5,"height":0.1,
"material":"m1","attach_to":"","side":"top","arrange":"one"}},{{"name":"peg","shape":"cylinder","width":0.1,
"depth":0.1,"height":0.4,"material":"m1","attach_to":"block","side":"bottom","arrange":"corners"}}]}}{fix}"""


_STATIONS = {1: "6 to 8", 2: "8 to 12", 3: "10 to 16"}


def shell(obj: dict, style: str, level: int, findings: list | None = None) -> str:
    fix = f"\nCorrect these problems of the last attempt: {_j(findings)}" if findings else ""
    return f"""Describe one object as a single smooth body by its outline, seen from the side and from above.

{_object(obj)}
Style: {style}

First picture the side view. Then give:
- stations ({_STATIONS[level]} entries from the front end to the rear end), each a cross-section:
  at (0 = front end, 1 = rear end), bottom and top (height of the lower and upper edge there, as a share 0..1 of the
  total height), width (share of the total width at half height), top_width (share at the upper edge; smaller than
  width where the sides lean inwards). Put a station wherever the upper or lower edge changes direction: the upper
  edge of all stations together IS the silhouette, so follow it closely.
- material: the main surface; roundness: 0 boxy, 1 elliptical cross-section
- zones: areas of the surface with another material: at_from, at_to, up_from, up_to (shares), faces ("sides",
  "top_and_ends" or "all"), see_through (true where one can look inside)
- fittings: things mounted on or inside the body: name, shape, at, up (share; its centre), side ("both" = a mirrored
  pair, "centre", "left", "right"), length (along the body), thickness (across), height (meters), material,
  arch (true if the underside of the body must be recessed round it, as for round things that stick out below),
  inside (true for things within the body; false for things on its surface).
  Things inside the body are fittings with inside=true: size them to fit and make the areas around them see_through.

Format example with unrelated values: {{"material":"m1","roundness":0.6,"stations":[{{"at":0,"bottom":0.3,"top":0.5,
"width":0.6,"top_width":0.5}},{{"at":0.3,"bottom":0.1,"top":0.9,"width":1,"top_width":0.8}},{{"at":0.7,"bottom":0.1,
"top":1,"width":0.9,"top_width":0.7}},{{"at":1,"bottom":0.3,"top":0.7,"width":0.5,"top_width":0.4}}],"zones":[
{{"material":"m2","at_from":0.2,"at_to":0.4,"up_from":0.6,"up_to":0.9,"faces":"sides","see_through":false}}],
"fittings":[{{"name":"knob","shape":"sphere","at":0.5,"up":0.5,"side":"both","length":0.1,"thickness":0.1,
"height":0.1,"material":"m3","arch":false,"inside":false}}]}}{fix}"""


def body(obj: dict, style: str, level: int, findings: list | None = None) -> str:
    fix = f"\nCorrect these problems of the last attempt: {_j(findings)}" if findings else ""
    return f"""Describe one living body or plant. Give NO coordinates: only lengths, thicknesses and directions.

{_object(obj)}
Style: {style}

JSON fields:
- trunk: the main chain, a list of segments in order. For an upright body it starts at its lower end and goes up to the
  very top; for a horizontal one it starts at the rear and goes forward. Each segment: length (meters), radius
  (thickness at its start), end_radius, direction (up, down, forward, back, out, up_forward, up_back, down_forward,
  down_back, up_out, down_out), material.
- branches: everything that grows out of the trunk: name, at (0 = start of the trunk, 1 = its end), side ("pair" = a
  mirrored pair left and right, "around" = count copies in a circle, "centre", "left", "right"), segments (as above,
  in order away from the trunk)
- blobs: rounded or other masses: on ("trunk" or a branch name), at (0..1 along it), shape (sphere, box, cylinder,
  cone, ring, foliage), width, depth, height (meters), material

Lengths must add up to the overall size. Parts that carry the body go down and are long enough to reach the ground.
Thick in the middle, thinner towards the ends. {_DETAIL[level]}
Format example with unrelated values: {{"trunk":[{{"length":0.5,"radius":0.1,"end_radius":0.08,"direction":"up",
"material":"m1"}}],"branches":[{{"name":"prong","at":0.8,"side":"around","count":3,"segments":[{{"length":0.3,
"radius":0.03,"end_radius":0.01,"direction":"up_out","material":"m1"}}]}}],"blobs":[{{"on":"prong","at":1,
"shape":"sphere","width":0.1,"depth":0.1,"height":0.1,"material":"m2"}}]}}{fix}"""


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
