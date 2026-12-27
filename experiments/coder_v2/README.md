# CoderV2

A coding agent for small local models (3B-4B GGUF, 7B optional) on an 8 GB Apple Silicon Mac. Python drives the
work; the model makes one small decision at a time, and only test or command results can make a run successful.
It lives beside the first version (`experiments/coder`) and does not use it.

## Install

From the repository root:

```bash
CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python   # Apple Silicon
pip install -r experiments/coder_v2/requirements.txt
python -m experiments.coder_v2 hardware                      # which models fit this machine
```

`--model auto` (default) picks from the catalog in `components/llm` and may download the model on first use.
`--model /path/model.gguf` uses your own file; the quantization is the one of that file (or of the catalog entry).

Running generated code needs an OS sandbox: `sandbox-exec` (part of macOS) or `bwrap` (Linux). Without one, nothing
is executed unless you pass `--allow-unsandboxed`.

## The three modes

```bash
# CREATE: write a program in a new directory
python -m experiments.coder_v2 create --req experiments/coder_v2/examples/create_requirement.md --target data/wc

# ANALYZE: run and inspect, never modify
python -m experiments.coder_v2 analyze --path experiments/coder_v2/examples/analyze_project

# DEBUG: reproduce and fix in a copy, then apply the change yourself
python -m experiments.coder_v2 debug --path experiments/coder_v2/examples/debug_project --issue "quantity is ignored"
python -m experiments.coder_v2 apply --task-id <id>
```

CREATE refuses a non-empty target. With `--allow-existing` it may rewrite files there (`rollback` restores them).
Projects larger than 3000 files or 200 MB are refused; point to the part you mean.

Useful options:

| option | meaning |
|---|---|
| `--check "python main.py in.txt"` (create) | your own acceptance command; independent evidence |
| `--criterion "..."` (create) | textual criterion; recorded, not checked automatically, so at best PARTIAL |
| `--command "python app.py x"` (analyze, debug) | how to run the program / show the problem |
| `--expect-output "..."` (debug) | text the fixed command must print |
| `--test-command "python -m pytest tests -q"` (debug) | project tests to use |
| `--config file.json` | budgets, model, commands, checks (see `config.example.json`) |
| `--max-actions`, `--max-model-calls`, `--max-patches`, `--max-seconds` | budgets |

Other commands: `status`, `resume`, `cancel`, `rollback` (all take `--task-id`), `tools`, `hardware`.
Each run is stored in `~/.coderv2/runs/<id>/`: `report.md`, `result.json`, `changes.diff`, `events.jsonl`
(every model call and tool call), `logs/` and `state.json`.

## What the status means

| status | exit | meaning |
|---|---|---|
| SUCCESS | 0 | create/debug: all checks pass, including evidence the model did not write. analyze: program executed and reported |
| PARTIAL | 1 | something works but is not proven; the report says what is missing |
| BLOCKED | 2 | a decision or information is missing |
| FAILED | 3 | checks fail or the agent got stuck |
| BUDGET_EXHAUSTED | 4 | a limit was reached; `resume` with a larger one |
| CANCELLED | 5 | stopped by you |

For CREATE, **SUCCESS needs independent evidence**: a `--check` command, an example in the requirement of the form
`f(args) -> value`, or existing tests. Without any, expect PARTIAL even if the program is fine. Adding one or two
examples to the requirement is the cheapest way to get a reliable result.

## Tests

```bash
python -m pytest -q experiments/coder_v2
```

The model is scripted, so no weights are needed. See `ARCHITECTURE.md` for the design, limitations and benchmarking.
