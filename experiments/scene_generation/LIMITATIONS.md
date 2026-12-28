# Limitations

- **Model quality is unmeasured.** A 3-4B model may give poor proportions, miss parts or place them badly. The checks
  catch size errors, floating parts, violated relations and placeholder-like objects, not "this does not look like a X".
- **No self-critique without a vision model.** A wrong but valid description is built as it is.
- **The visual review is coarse.** A finding replaces the whole description of that object.
- **Attach rules are simple.** Parts sit on a face, at its corners, edges, in a row or a ring. No free angles (a
  leaning backrest, a slanted brace) and no holes; use `organic` objects for curves.
- **Figures look like mannequins.** Capsules and blobs: no faces, hands with fingers, or smooth skin.
- **Layout is rule based.** Relations outside the list are approximated; overlaps are reduced, not guaranteed absent.
  Indoor scenes are one room with a floor and three walls.
- **Previews are simple** (software rasterizer). `scene.ply` / `.obj` carry approximated colors; the procedural
  materials are best in the `.blend`. `.glb` does not keep Blender's procedural textures faithfully.
- **Thinking mode.** `llama-cpp-python` offers no switch for it; the JSON grammar forces a direct answer. With
  `llama-server` the client asks for thinking to be off.
- **Long prompts** (deep repair history, many parts) are not trimmed to `n_ctx`; such a call fails and is retried.
- **Speed on an 8 GB Mac is unknown.** A scene needs roughly 10 to 20+ model calls at best, more with retries.
- **Model download names** for Qwen3.5-4B in the catalog were not verified by a download, and its memory need is an
  estimate. A local file or `--model /path/file.gguf` avoids both.

## Shape fidelity

- `shell` gives a recognisable generic form (a hatchback), not the likeness of a particular product. The quality is
  that of the numbers the model gives; a 3B-7B model may give poor stations. Only hand-written answers were tried.
- One body, symmetric left to right. No separate openings: windows are see-through areas of the surface.
- Routes to real likeness, not implemented: an image-to-3D model as a further mesh source, retrieval of finished
  assets, or tracing the stations from a side view you supply.

## Model quality

The engine was developed without access to a real model: sample pictures come from hand-written answers. With
Qwen3.5-4B expect much plainer results. The repairs are based on its recorded answers of four runs.
