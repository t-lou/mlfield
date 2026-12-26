# coder

Local coding agent for small models (llama.cpp / GGUF). Requirements go in; a module that passes verified tests comes
out, and the verdict is taken from executed tests of the best code. Run from the repository root.

| File | Content |
| --- | --- |
| `agent.py` | the pipeline (`Coder.solve`) and CLI |
| `llm_programmer.py` | coder system prompt and checks on generated code; the backend, model catalog and hardware detection are in `components/llm/` |
| `sandbox.py` | isolated execution of generated code and tests |
| `spec.py` | tests from `a(1) -> 2` style examples in the requirements (no model needed) |

```bash
python -m experiments.coder.agent --req requirements.txt --workspace ws   # writes logs/result.json
python -m experiments.coder.agent --hardware [--n-ctx 8192]               # detected memory and the models that fit
```

Pipeline: an initial requirements review checks specificity, consistency, feasibility, and testability. An approved
formal refinement is saved to `ws/detailed_req` and is the only requirement used by later stages. A rejected
requirement stops before interface or code generation; the analysis, clarification suggestions, and an explicitly
unapproved draft are saved in `logs/requirement_review.json` and `detailed_req`. The remaining pipeline generates
spec-example tests, interface stubs, quality-gated model tests, an independent requirement-to-test review with
revisions on rejection, several candidate implementations, and repairs of failing tests starting from the best code.
The exact accepted tests are saved in the workspace and included in every implementation and repair prompt. A
separate reviewer backend can be supplied with `Coder(..., review_backend=...)`; by default the same local backend
performs both review roles to avoid loading another model. A prompt that cannot fit the complete requirement and
tests is reported as a failure instead of silently dropping test context. See `agent.py` for details.

Model choice: the budget is the usable GPU memory (all CUDA GPUs, free memory minus a reserve), about 65 % of the RAM
on Apple Silicon (75 % from 48 GB; a raised `iogpu.wired_limit_mb` is respected) or 60 % of the free RAM on CPU. The
catalog covers 4 GB up to 48 GB machines (Qwen2.5-Coder 1.5B to 32B, Qwen3-Coder-30B-A3B); the Mac factors are
approximations. Files already in the models folder are preferred over downloads.

Tests: `python -m pytest -q experiments/coder components/llm`.
