# scene_generation

Text description in, editable 3D scene out, with a small local model (llama.cpp / GGUF) sized for an 8 GB Mac.

**Status:** the pipeline, geometry, checks, outputs and resume are tested with scripted, hand-written replies. **No
real model has been run through it yet**, so how good a 3-4B model's scenes are is unknown. The `.blend` export was run
with the `bpy` wheel on Linux (Cycles, CPU), not with the Blender app on macOS. See `LIMITATIONS.md` and
`HANDOVER.md`.

## Install

```bash
pip install numpy pyyaml "pydantic>=2" llama-cpp-python huggingface-hub manifold3d   # Python 3.12+
pip install pytest            # tests
pip install bpy               # optional, only without a Blender installation; needs the matching Python version
```

`manifold3d` is needed only for holes cut into shapes. Without Blender you still get PLY, OBJ, a preview PNG and the
bundle from which the `.blend` can be built later.

## Run (from the repository root)

```bash
python -m experiments.scene_generation.generate hardware      # memory and which model fits
python -m experiments.scene_generation.generate generate \
    --prompt "A wooden table with four chairs and a lamp, a window on the left wall" --output runs/room
python -m experiments.scene_generation.generate blender --run runs/room --glb     # needs Blender or bpy
```

`--output runs/room.blend` also works: the run goes to `runs/room/` and it fails at once if Blender is missing.

Model responses use a JSON-schema grammar, then are checked against the full Pydantic schema with retries. String and
array length bounds are left to Pydantic because expanding them into llama.cpp's native grammar can crash its sampler.

Without a model, to check the installation (replies are hand-written, the result says nothing about model quality):

```bash
python -m experiments.scene_generation.generate generate --backend scripted \
    --replies experiments/scene_generation/fixtures/c_device.json \
    --prompt-file experiments/scene_generation/fixtures/c_device.txt --output runs/demo
```

Run the same command again to resume (`--prompt` may be omitted). `--regenerate chair` or `--regenerate chair/seat`
discards stored results of one object or component and builds it again.

Exit codes: 0 all measured checks passed, 3 partial or failed (see `quality_report.json`), 1 error, 2 no prompt.

## Outputs (in the run directory)

| File | Content |
| --- | --- |
| `preview.png` | software render |
| `scene.ply`, `scene.obj` + `.mtl`, `objects/*.ply` | geometry (PLY with vertex colors) |
| `scene.blend`, `preview_blender.png`, `scene.glb` | with Blender (`.glb` via the `blender --glb` command) |
| `bundle/` | `bundle.json` + `meshes.npz`, the input of the Blender script |
| `scene.json` | plan, art direction, materials, layout, config |
| `quality_report.json` | measured checks, kept apart from the model's opinions |
| `artifacts/`, `logs/` | intermediate results for resume; every model call and geometry step |

"passed" means the measured checks hold. It does not mean the scene looks right: open the preview.

Tests: `python -m pytest components/geometry components/llm experiments/scene_generation`
