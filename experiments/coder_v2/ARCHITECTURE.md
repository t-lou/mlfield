# CoderV2 architecture

## Idea

The first version ran one fixed pipeline (requirement review, design, interface stubs, implementation, tests). Each
stage had its own rules, and a requirement that did not fit them failed. Here there are no stages that judge the
text of a requirement. The fixed parts are only the ones that hold for every task: permissions, budgets, task state,
running things and reading the result. Everything task-specific is decided by the model in small steps.

```
cli -> reporting.start -> modes (create | analyze | debug) -> agent.work: decide -> act -> verify
                                   |                              |
                               checks (evidence)             tools -> workspace / permissions
```

| module | responsibility |
|---|---|
| `modes.py` | per mode: collect first facts, register the checks, then hand over to the loop |
| `agent.py` | budgets, model calls, one action at a time, repetition detection, rollback of harmful changes |
| `tools.py` | 18 tools with schema, permission level and a `{ok, data, error, duration_ms}` envelope |
| `workspace.py` | path confinement, atomic writes, journal, patches, rollback |
| `permissions.py` | which commands may run, sandbox, timeouts, process groups, logs |
| `tasks.py` | persistent task tree with dependencies and checked transitions |
| `verification.py` | syntax, undefined names, files, commands, tests, requirement examples |
| `static.py` | finds names used but never defined; adds the import where only one is possible |
| `context.py` | priority-based prompt assembly within the context size |
| `reporting.py` | final status from evidence, report, apply, rollback, resume |
| `model.py` | model interface and the llama.cpp adapter |

## Choices for small models

* An action is JSON constrained by a grammar; file contents come from a second call as a code block or a
  SEARCH/REPLACE block, so the model never has to escape code inside JSON.
* The model sees verified observations, facts and hypotheses as separate sections, not a chat history.
* CREATE writes the planned files one by one, passing the signatures of the files already written.
* A change that makes the checks worse is rolled back at once.
* Forgotten imports are added to every file the model writes, when there is only one thing they can be.
* When a check fails and the evidence names a file, the controller asks for the fix of that file directly. The model
  chooses actions itself only if that did not work, and after repeated reading it is offered changing actions only.

## Evidence

| evidence | independent | decides the result |
|---|---|---|
| your `--check` / configured checks | yes | yes |
| `f(args) -> value` examples in the requirement | yes | yes |
| tests that existed before (protected from the model) | yes | yes |
| files exist, syntax, imports | no | yes (failure), never enough for SUCCESS |
| tests written by the model | no | no: advisory |

A model-written test that raises an error inside the program triggers a short fix attempt. Other failures only get
reported, because it is one model output against another; bending the code to it could break correct code.

## Safety

* CREATE writes only into the target; ANALYZE and DEBUG work on a copy. The project changes only with `apply`,
  which refuses files that changed since the run started.
* Version control data and credential files are neither copied nor readable. Symlinks and `..` cannot leave.
* The model may only start Python programs and tests inside the workspace; no shell, `-c`, pip or git writes.
  Commands you pass yourself are trusted and run as given (in the sandbox).
* Code runs with a clean environment, resource limits and a timeout that kills the whole process group; the
  sandbox blocks the network and writes outside the workspace.
* Logs are redacted for common secret patterns. This is a safety net, not a guarantee.

## Known limitations

* Not yet tried with real model weights: all tests use a scripted model. How often a 3B model picks good actions,
  writes a matching SEARCH block or produces a sensible plan is unmeasured.
* The macOS `sandbox-exec` profile and the Linux `bwrap` call have not been executed (neither tool was available
  where this was built). Check them first with `analyze` on the example project, without `--allow-unsandboxed`.
* Without a sandbox, the program being run can do whatever your user can.
* Only Python gets automatic checks. Other languages are verified by your `--check` commands.
* Textual acceptance criteria and analysis quality are not checked automatically.
* Projects that need installed packages, services or network access cannot be set up by the agent.
* Large projects: the context holds outlines of up to 40 files and short excerpts.
* One model, one action at a time; subtasks run sequentially.

## Benchmarking

Use a fixed set of tasks that each have an independent check, and compare models or settings:

```bash
for model in qwen2.5-coder-3b qwen2.5-coder-7b; do   # keys as listed by `hardware`, or .gguf paths
  python -m experiments.coder_v2 create --req experiments/coder_v2/examples/create_requirement.md \
      --target data/bench/$model --model $model --state-dir data/bench/runs
done
```

`result.json` of each run holds status, seconds, model calls, tool actions and patches. Token counts per call are in
`events.jsonl`. Repeat each task a few times: with temperature above zero one run says little. Add a task whenever a
real one fails, and keep the fix only if the rest of the set does not get worse; this is the guard against repairing
one example and breaking another.
