# Testing

```bash
python -m pytest components/geometry components/llm experiments/coder experiments/scene_generation
```

Last run (Linux, Python 3.13, with `bpy` 5.3.1 and `manifold3d`): 114 passed. Under Python without `bpy` and
`manifold3d`, before the two latest tests were added: 110 passed, 2 skipped.

Covered with a scripted backend or without a model: schemas and recipes, layout relations over several seeds, geometry
checks, retry with feedback, repair and repeated-failure stop, preservation of named objects, call limit, resume and
regeneration, output files, command line, Blender export, hardware detection and model choice.

The three scenarios in `fixtures/` (indoor room, river with cabin, strange device) run end to end. **Their replies are
hand-written**, not model output: they show what the engine can build from good answers.

Not tested: any real GGUF model, grammar-constrained generation during inference (the grammars compile), llama-server
with a real model, visual review with a real model, macOS, Metal, the Blender app, EEVEE.
