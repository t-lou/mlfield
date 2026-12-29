"""Run the mode, decide the final status from evidence, write report.md and result.json, apply results."""

import json
from pathlib import Path

from experiments.coder_v2 import tasks
from experiments.coder_v2.agent import (
    BLOCKED,
    BUDGET_EXHAUSTED,
    CANCELLED,
    FAILED,
    PARTIAL,
    SUCCESS,
    Agent,
    Stop,
    new_state,  # fmt: skip
)
from experiments.coder_v2.config import Config
from experiments.coder_v2.modes import MODES
from experiments.coder_v2.workspace import (
    Workspace,
    WorkspaceError,
    atomic_write,
    copy_project,
    digest,  # fmt: skip
    redact,
    snapshot_hashes,
)


def new_run_id(mode: str) -> str:
    import secrets
    import time

    return f"{mode}-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"


def start(
    config: Config,
    model,
    mode: str,
    inputs: dict,
    run_id: str | None = None,
    progress=print,
) -> dict:
    state_dir = Path(config.state_dir).expanduser()
    run_id = run_id or new_run_id(mode)
    run_dir = state_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    state = new_state(run_id, mode, inputs)
    if inputs.get("source"):
        source = Path(inputs["source"]).resolve()
        if not source.exists():
            raise FileNotFoundError(f"no such path: {source}")
        if source.is_file():
            inputs.setdefault("command", ["python", source.name])
            source = source.parent
        if run_dir.resolve().is_relative_to(source):
            raise ValueError("the state directory must not be inside the project")
        inputs["source"] = str(source)
        copy_project(source, run_dir / "work", config.excluded_dirs)
        state["source_hashes"] = snapshot_hashes(source, config.excluded_dirs)
    else:
        target = Path(inputs["target"]).resolve()
        if target.exists() and any(target.iterdir()) and not inputs.get("allow_existing"):
            raise ValueError(f"{target} is not empty; use an empty directory or --allow-existing")
        inputs["target"] = str(target)
    atomic_write(run_dir / "config.json", json.dumps(config.to_dict(), indent=1).encode())
    return run(config, model, run_dir, state, progress)


def load(state_dir: str, run_id: str) -> tuple[Path, dict]:
    base = Path(state_dir).expanduser().resolve()
    run_dir = (base / run_id).resolve()
    if run_dir.parent != base or not (run_dir / "state.json").is_file():
        raise FileNotFoundError(f"unknown task id {run_id} in {base}")
    return run_dir, json.loads((run_dir / "state.json").read_text())


def resume(config: Config, model, run_id: str, progress=print) -> dict:
    run_dir, state = load(config.state_dir, run_id)
    if state["status"] in (SUCCESS, CANCELLED):
        raise ValueError(f"the run is already finished with {state['status']}")
    (run_dir / "cancel").unlink(missing_ok=True)
    state.update(status=None, reason="", seen={}, reassessed=False)
    state["counters"]["invalid"] = 0
    return run(config, model, run_dir, state, progress)


def run(config: Config, model, run_dir: Path, state: dict, progress=print) -> dict:
    agent = Agent(config, model, run_dir, state, progress)
    agent.tasks.resume()
    agent.save()
    stop = None
    try:
        MODES[agent.mode](agent)
    except Stop as error:
        stop = error
    except KeyboardInterrupt:
        agent.save()
        progress(f"interrupted; continue with: resume --task-id {agent.run_id}")
        raise
    except (WorkspaceError, tasks.TaskError, OSError, ValueError) as error:
        stop = Stop(FAILED, f"{type(error).__name__}: {error}")
    status, reason = final_status(agent, stop)
    state.update(status=status, reason=reason)
    _close_tasks(agent, status, reason)
    agent.save()
    return write_report(agent)


def _source_unchanged(agent: Agent) -> bool:
    if not agent.source_root:
        return True
    return snapshot_hashes(agent.source_root, agent.config.excluded_dirs) == agent.state["source_hashes"]


def _analysis_status(agent: Agent, stop: Stop | None, reason: str) -> tuple[str, str]:
    state = agent.state
    if not _source_unchanged(agent):
        return FAILED, "the source project changed during the analysis"
    if not state["observations"]:
        return (stop.status, reason) if stop else (FAILED, "no evidence was collected")
    if stop:
        return (PARTIAL if state["findings"] else stop.status), reason
    executed = bool(state["commands"])
    if state["phase"] == "done" and state.get("summary") and executed:
        return SUCCESS, "evidence collected and reported"
    return (
        PARTIAL,
        "the program was not executed" if not executed else "no model report",
    )


def _debug_status(state: dict, stop: Stop | None, reason: str, required: list, ok: bool, changed) -> tuple[str, str]:
    if ok and changed and state.get("reproduced"):
        leftover = [f for r in required for f in r.get("failures", [])]
        if leftover:
            return (
                PARTIAL,
                "fixed, but tests that already failed before the change still fail",
            )
        return SUCCESS, "the reproduced problem is gone and the checks pass"
    if ok and not state.get("reproduced"):
        return (
            PARTIAL,
            "checks pass, but the problem was never reproduced, so it cannot be shown to be fixed",
        )
    if stop:
        return stop.status, reason
    return (PARTIAL if changed else FAILED), "the fix could not be verified"


def _creation_status(
    state: dict, stop: Stop | None, reason: str, required: list, ok: bool, independent: list, changed
) -> tuple[str, str]:
    if ok and not stop:
        unverifiable = state["inputs"].get("criteria", [])
        behaviour = [r for r in independent if r["id"] != "syntax"]
        if behaviour and not unverifiable:
            return (
                SUCCESS,
                f"all checks pass, including independent ones: {', '.join(r['id'] for r in behaviour)}",
            )
        if unverifiable:
            return (
                PARTIAL,
                "checks pass, but the textual acceptance criteria were not verified automatically",
            )
        return (
            PARTIAL,
            "unverified completion: only syntax, import and model-written checks (add --check)",
        )
    if stop and stop.status in (BUDGET_EXHAUSTED, BLOCKED):
        return stop.status, reason
    partial = changed and any(r["ok"] for r in required if r["id"] not in ("syntax",))
    return (PARTIAL if partial else FAILED), reason or "checks fail"


def final_status(agent: Agent, stop: Stop | None) -> tuple[str, str]:
    """Only evidence produces SUCCESS. The model's opinion does not enter."""
    state = agent.state
    if stop and stop.status == CANCELLED:
        return CANCELLED, stop.reason
    reason = stop.reason if stop else ""
    if agent.mode == "analyze":
        return _analysis_status(agent, stop, reason)

    required = [r for r in state["evidence"] if r["required"]]
    ok = bool(required) and all(r["ok"] for r in required)
    independent = [r for r in required if r["independent"] and r["ok"]]
    changed = agent.workspace.changed_files()
    if agent.mode == "debug":
        return _debug_status(state, stop, reason, required, ok, changed)
    return _creation_status(state, stop, reason, required, ok, independent, changed)


def _close_tasks(agent: Agent, status: str, reason: str) -> None:
    if not agent.tasks.tasks:
        return
    root = agent.tasks.get(agent.root_task)
    for task in agent.tasks.children(root.id):
        if task.status not in (tasks.COMPLETED, tasks.CANCELLED, tasks.FAILED):
            agent.tasks.update(
                task.id,
                tasks.CANCELLED if status in (SUCCESS, CANCELLED) else tasks.BLOCKED,
                reason,
            )
    if root.status != tasks.RUNNING:
        return
    if status == SUCCESS:
        for task in agent.tasks.children(root.id):
            if task.status == tasks.FAILED:  # repaired later by the fix loop
                agent.tasks.update(task.id, tasks.CANCELLED, "repaired in the parent task")
        evidence = agent.state["evidence"] or [{"id": "report", "ok": True}]
        agent.tasks.update(
            root.id,
            tasks.COMPLETED,
            reason,
            [e for e in evidence if e.get("required", True)],
        )
    else:
        final = {CANCELLED: tasks.CANCELLED, FAILED: tasks.FAILED}.get(status, tasks.BLOCKED)
        agent.tasks.update(root.id, final, f"{status}: {reason}")


def write_report(agent: Agent) -> dict:
    state = agent.state
    changed = agent.workspace.changed_files()
    diff = agent.workspace.diff()
    atomic_write(agent.run_dir / "changes.diff", redact(diff).encode())
    recovery = []
    if agent.source_root:
        recovery.append(f"The project at {agent.source_root} was not modified. Working copy: {agent.workspace.root}")
        if changed and agent.mode == "debug":
            recovery.append(f"Review {agent.run_dir / 'changes.diff'}, then: apply --task-id {agent.run_id}")
    elif changed:
        recovery.append(f"Undo everything this run wrote: rollback --task-id {agent.run_id}")
    evidence = [{k: v for k, v in r.items() if k in ("id", "ok", "independent", "required", "log")}
                for r in state["evidence"]]  # fmt: skip
    result = {
        "task_id": state["run_id"], "mode": agent.mode, "status": state["status"], "reason": state["reason"],
        "complexity": state["complexity"], "workspace": str(agent.workspace.root), "changed_files": changed,
        "commands": state["commands"], "verification": evidence, "findings": state["findings"],
        "assumptions": state["assumptions"], "uncertainties": state["uncertainties"],
        "counters": state["counters"], "seconds": round(state["seconds"], 1), "sandbox": agent.runner.sandbox,
        "recovery": recovery, "report": str(agent.run_dir / "report.md"),
    }  # fmt: skip
    atomic_write(agent.run_dir / "result.json", redact(json.dumps(result, indent=2)).encode())

    def block(title, lines):
        return f"## {title}\n" + ("\n".join(f"- {line}" for line in lines) or "- none") + "\n"

    confirmed = [f for f in state["findings"] if f["kind"] == "observation"]
    guesses = [
        f"(hypothesis) {f['title']}: {f['detail']}".rstrip(": ") for f in state["findings"] if f["kind"] == "hypothesis"
    ]
    failing = [r for r in state["evidence"] if not r["ok"]]
    counters = state["counters"]
    effort = (
        f"complexity {state['complexity']}, {counters['model_calls']} model calls, {counters['actions']} tool "
        f"actions, {counters['patches']} changes, {result['seconds']}s, sandbox: {result['sandbox']}"
    )
    text = "\n".join(
        [
            f"# CoderV2 report: {state['run_id']}\n",
            block("Original objective", [agent.tasks.get(agent.root_task).goal if agent.tasks.tasks
                                         else json.dumps(state["inputs"])[:500]]),
            block("Execution summary", [effort, *([state["summary"]] if state["summary"] else [])]),
            block("Files created or modified", changed),
            block("Commands executed", [f"`{' '.join(c['argv'])[:150]}` -> exit {c['exit_code']}" for c in
                                        state["commands"]]),
            block("Verification results", [
                f"{r['id']}: {'passed' if r['ok'] else 'FAILED'}"
                f"{' (independent)' if r['independent'] else ''}" for r in state["evidence"]
            ]),
            block("Confirmed findings", [f"[{f['evidence']}] {f['title']}: {f['detail']}" for f in confirmed]),
            block("Remaining uncertainties", [*state["uncertainties"], *guesses,
                                              *[f"assumed: {a}" for a in state["assumptions"]]]),
            block("Unresolved problems", [f"{r['id']}: {r['detail'][-500:]}" for r in failing]),
            block("Rollback and recovery", recovery),
            f"## Final status\n{state['status']}: {state['reason']}\n",
        ]
    )  # fmt: skip
    atomic_write(agent.run_dir / "report.md", redact(text).encode())
    return result


def apply_changes(config: Config, run_id: str) -> list[str]:
    """Copy a debug run's changes into the user's project; refuses files that changed since the run started."""
    run_dir, state = load(config.state_dir, run_id)
    source = state["inputs"].get("source")
    if state["mode"] != "debug" or not source:
        raise ValueError("only the changes of a debug run can be applied")
    work = Workspace(run_dir / "work", run_dir / "journal", config.excluded_dirs)
    changed = work.changed_files()
    target = Workspace(Path(source), run_dir / "applied", config.excluded_dirs)
    for name in changed:  # check everything before writing anything
        full = target.resolve(name)
        now = digest(full.read_bytes()) if full.is_file() else None
        if now != state["source_hashes"].get(name):
            raise WorkspaceError(f"{name} changed since the run started; nothing was applied")
    for name in changed:
        target.write(name, work.read(name), overwrite=True, by_model=False)
    return changed


def rollback_run(config: Config, run_id: str) -> list[str]:
    """Undo what a run wrote (a create target) or what ``apply`` copied into the project."""
    run_dir, state = load(config.state_dir, run_id)
    if state["inputs"].get("target"):
        root, journal = Path(state["inputs"]["target"]), run_dir / "journal"
    elif (run_dir / "applied").is_dir():
        root, journal = Path(state["inputs"]["source"]), run_dir / "applied"
    else:
        raise ValueError("this run did not change anything outside its working copy")
    return Workspace(root, journal, config.excluded_dirs).rollback("all")
