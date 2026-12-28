# Architecture

The model never writes code and, for constructed objects, never writes coordinates. It answers in JSON constrained by a
grammar made from the pydantic schemas (`schemas.py`); code computes all positions.

## Stages (`pipeline.py`)

| Call | Input → output | When |
| --- | --- | --- |
| `planner` | description → objects, sizes, quantities, relations, `shell`, `assembled` or `organic` | once |
| `reviewer`, `revise` | plan → findings → corrected plan | only with `rounds.plan_reviews` > 0 (default 0) |
| `art` | style, palette, lighting | once |
| `blueprint` | assembled object → solids with sizes, what each is attached to, on which side, how copies sit | per object |
| `body` | living body or plant → main chain, branches, masses as lengths and directions; `body.py` computes the joints | per object |
| `shell` | object with one flowing form → cross-sections, painted areas, fittings (lofted in `shell.py`) | per object |
| `materials` | material names → colors and patterns | once |
| `vision` | preview → findings; named objects are described again | only with `vision_url` |

One call describes a whole object, so its pieces are designed together. An invalid answer is returned to the model with
the reason.

## What the code decides (`blueprint.py`, `layout.py`, `environment.py`)

- Part positions from attach / side / arrange; cylinders use an explicit axis when their extents are ambiguous.
- Common mistakes of a small model are repaired (`blueprint._repair`, `tidy.py`); each repair is noted in the report.
- A figure's loose pieces are joined by a thin link (and noted).
- Each object is put on the ground and fitted per axis to its planned size; implausible blueprint proportions are retried.
- Placement of objects from relations; seats face what they surround; only objects marked `vary` are turned randomly.
- All but one scene anchor need a placement relation, preventing unconnected objects from being scattered across the scene.
- Whether there is ground or a wall, from the words of the description.

No object-specific knowledge is in code or prompts (a test checks the prompts).

`tidy.py` corrects the plan from the words of the description: contradicting relations, an unsupported "on", the
smaller of two things goes to the larger one.

## Shared code

- `components/llm/`: hardware detection, model catalogs, llama.cpp backend (moved out of `experiments/coder`),
  `llama-server` client, extraction of code and JSON from answers.
- `components/geometry/`: meshes, shapes, boolean cuts, checks, procedural materials, renderer, PLY / OBJ, Blender.

## Resume

Each stage stores its result in `artifacts/` with a hash of its inputs. A rerun reuses what still matches. Writes are
atomic. Blender runs in its own process and only reads `bundle/`.

## Blender API

`components.geometry.blender.find_blender()` and `export_bundle(bundle_dir, blend, render=..., glb=..., engine=...)`.
The script that runs inside Blender is `components/geometry/blender_scene.py`: one collection / parent per object,
named parts, shared mesh data for instances, procedural node materials, camera and lights. Changes to the look in
Blender belong there and need no model run.
