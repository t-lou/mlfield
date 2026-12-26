# Limitations

- **Model quality is unmeasured.** A 3-4B model may give poor proportions, miss parts or place them badly. The checks
  catch size errors, floating parts, violated relations and placeholder-like objects, not "this does not look like a X".
- **The critic sees no image.** It reads part names and numbers. Without a vision model, recognizability is reported as
  "not evaluated".
- **The visual review is coarse.** A finding on an object is applied to its largest component only.
- **Fixed geometry vocabulary.** No sculpting, no free-form surfaces beyond revolve, tube and prism, no UVs or image
  textures. Organic shapes and characters will be crude.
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
