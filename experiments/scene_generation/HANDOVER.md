# Handover (for a local agent with a model and Blender)

Do these in order and record what happens; do not mark something as working without running it.

1. Install (README) and run the tests.
2. `... generate hardware`. Put `Qwen3.5-4B-Q4_K_M.gguf` into `models/`, or check that the download repos in
   `components/llm/catalog.py` (`DESIGN_CATALOG`) exist and correct them.
3. Smallest real run: `generate --prompt "a wooden stool" --quality 1 --output runs/stool`. Read
   `logs/llm_calls.jsonl`: invalid answers, truncated answers (`finish: length`), time per call, peak memory.
4. Then the descriptions in `sample_replies.py`, quality 3. Compare `preview.png` with the text. Check in
   `logs/geometry.jsonl` whether bodies were planned as `figure` and whether their joints have plausible heights.
5. Blender on macOS: `generate blender --run runs/stool --glb`, open the `.blend`, try `--engine eevee`. Version
   differences belong in `components/geometry/blender_scene.py`.
6. Optional: `llama-server` with `--mmproj` and `--vision-url`; confirm that the reply refers to the actual image.

Where to improve if results are weak: `prompts.py` (keep it free of object knowledge), `schemas.py` (simpler
fields help small models), `blueprint.py` (new ways to attach parts).
