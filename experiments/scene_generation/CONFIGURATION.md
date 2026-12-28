# Configuration

`scene_config.yaml` (written with defaults if missing), another file with `--path-config`, single values with
`--set section.key=value`. Flags win: `--model --backend --server-url --vision-url --replies --seed --quality
--plan-reviews --shell --environment --width --height --log-level`. Without `--output`, `output_dir` is used.

| Key | Default | Meaning |
| --- | --- | --- |
| `seed` | 0 | layout, geometry jitter, sampling seed |
| `quality` | 3 | number of parts the model is asked for per object: 1: 3-6, 2: 5-10, 3: 7-16 |
| `environment` | `auto` | only what the description names; `studio` (objects only), `ground`, `indoor` |
| `llm.backend` | `llama_cpp` | `llama_cpp`, `server`, `scripted` |
| `llm.model` | `auto` | `auto`, `qwen3.5-4b`, `qwen2.5-coder-3b`, `qwen2.5-0.5b` or a `.gguf` path |
| `llm.models_dir` | `models` | relative to the working directory; HF and llama.cpp caches are searched too |
| `llm.n_ctx`, `max_tokens` | 8192, 3000 | context and answer size |
| `llm.temperature`, `timeout` | 0.3, 600 s | per call; the timeout cannot interrupt prompt processing in `llama_cpp` |
| `llm.server_url`, `vision_url` | localhost:8080, null | only local addresses are accepted |
| `limits.*` | see file | objects, instances, faces, model calls, seconds |
| `rounds.*` | 2 / 0 / 1 | retries, plan reviews, visual reviews |
| `render.blender` | `auto` | `auto`, `off`, `require` |
| `render.width/height`, `shadows`, `object_previews` | 800x500, true, false | |
| `render.blender_engine`, `blender_samples` | `cycles`, 24 | or `eevee` |

`auto` prefers a model already on disk over a download, in catalog order among those that fit. If the preferred one
cannot be downloaded it falls back to a smaller one, so check the log for which model was loaded.

`$BLENDER_PATH` points to a Blender binary; otherwise `PATH`, `/Applications/Blender.app` and the `bpy` module are tried.

## llama-server (also needed for visual review)

```bash
llama-server -m Qwen3.5-4B-Q4_K_M.gguf --mmproj mmproj.gguf -c 8192 --port 8080 --jinja
python -m experiments.scene_generation.generate generate --backend server --vision-url http://127.0.0.1:8080 ...
```

One server can serve both roles, so only one model is in memory.
