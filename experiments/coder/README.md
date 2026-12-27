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
python -m pytest ws/tests                                                  # rerun the generated tests
python -m experiments.coder.agent --hardware [--n-ctx 8192]               # detected memory and the models that fit
```

Pipeline: requirement analysis (saved to `ws/detailed_req`, used by all later stages), spec-example tests, interface
stubs, model tests, several candidate implementations, and repairs of failing tests starting from the best code.
The exact accepted tests are saved in the workspace and included in every implementation and repair prompt. A
separate reviewer backend can be supplied with `Coder(..., review_backend=...)`; by default the same local backend
performs both review roles to avoid loading another model. A prompt that cannot fit the complete requirement and
tests is reported as a failure instead of silently dropping test context. If no model-written suite is accepted,
code is still generated against smoke tests derived from the signature, and the result is `unverified`, never
`passed`. See `agent.py` for details.

Model choice: the budget is the usable GPU memory (all CUDA GPUs, free memory minus a reserve), about 65 % of the RAM
on Apple Silicon (75 % from 48 GB; a raised `iogpu.wired_limit_mb` is respected) or 60 % of the free RAM on CPU. The
catalog covers 4 GB up to 48 GB machines (Qwen2.5-Coder 1.5B to 32B, Qwen3-Coder-30B-A3B); the Mac factors are
approximations. Files already in the models folder are preferred over downloads.

The analysis (`analysis.py`). This step does not reject: open points are
filled with assumptions, which are printed at the end; correct the requirement and rerun if one is wrong. The
original text stays in the specification and has the last word. A requirement that says "script" or "command line"
gets a `main(argv) -> int` entry point (0 on success, 1 with a warning on failure); the result is run as
`python <workspace>/src/module.py <arguments>`.

Model tests are built one behaviour at a time (`testgen.py`): the model lists the behaviours, writes one test for each,
and every test is checked on its own (static rules, a run against the empty interface, the reviewer) with up to
`--test-attempts` tries. A behaviour without an approved test is named in the result, which is then `unverified`.
For requirements about today's date the tests get a `mentions_today` helper that accepts the usual date formats.

Tests: `python -m pytest -q experiments/coder components/llm`.
