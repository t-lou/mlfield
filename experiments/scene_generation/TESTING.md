# Testing

```bash
python -m pytest components/geometry components/llm experiments/coder experiments/scene_generation
```

Last run (Linux, Python 3.13, with `bpy`): all of the above passed.

Covered with a scripted backend or without a model: part placement and orientation, figure mirroring and connection,
the ground / wall rule, layout relations and seat orientation, schemas and grammar input, retry with feedback,
preservation of named objects, call limit, resume and regeneration, output files, command line, Blender export,
hardware detection and model choice.

The scenes in `sample_replies.py` (stool and table, room, river with cabin, device, standing person) run end to end.
**Their replies are hand-written**, not model output: they show what the engine builds from good answers.

Not tested: any real GGUF model, grammar-constrained generation during inference (the grammars compile), llama-server
with a real model, visual review with a real model, macOS, Metal, the Blender app, EEVEE.

The lofted outline is checked for a closed, outward surface, straight painted edges and fitting positions.
`SCENES["hatchback"]` in `sample_replies.py` is a hand-written outline to look at without a model.
