# Architecture

The model never writes code. It answers in JSON that is constrained by a grammar made from the pydantic schemas
(`schemas.py`), and a fixed numpy engine builds the geometry from it. This replaces "generate Blender Python": no
untrusted code to sandbox, fewer syntax failures for a small model, and the result can be validated and patched part by
part. The cost: it can only express what the part types and operations offer.

## Stages (`pipeline.py`)

| Agent | Input → output | When |
| --- | --- | --- |
| `planner` | description → objects, sizes, quantities, relations (hard or soft) | always |
| `reviewer`, `revise` | plan → findings → corrected plan (named objects may not be dropped) | `rounds.plan_reviews` |
| `art` | style, palette, lighting | always |
| `architect` | object → components, recursively if quality ≥ 2 | per object |
| `geometry` | component → recipe of parts | per component |
| `repair` | measured problems → patch of single parts; stops when the same failure repeats | `rounds.repairs` |
| `critic` | text summary of the recipes → findings (it sees no image) | quality ≥ 2 |
| `materials` | material names → colors and patterns | always |
| `vision` | preview image → findings | only with `vision_url` |

Deterministic, without the model: assembly of components, layout from relations (`layout.py`), ground, walls, camera
and light (`world.py`), geometry checks (`checks.py`), rendering, export, quality report.

Recipes offer box, cylinder, ellipsoid, torus, prism, revolve, tube, panel with openings, branching and foliage, plus
attach, repeat (linear, radial, grid, mirror), boolean cuts, taper, twist, bend and surface noise (`recipe.py`).
Prompts contain no knowledge about particular objects; a test checks this.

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
