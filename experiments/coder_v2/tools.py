"""The tool interface and the tools. Every call returns the same envelope; a failed call is an observation."""

import ast
import fnmatch
import re
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass

from experiments.coder_v2 import schema, tasks
from experiments.coder_v2.permissions import PermissionDenied, check_model_command, clip
from experiments.coder_v2.schema import BOOL, INT, STR, STRS, obj
from experiments.coder_v2.workspace import WorkspaceError, digest, redact

READ_LIMIT = 6000  # characters of one read_file result
DIFF_LIMIT = 6000
SMALL_FILE_LINES = 200  # files up to this size may be rewritten completely


class ToolError(Exception):
    pass


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    output_schema: dict
    permission: str  # "read" | "write" | "execute" | "task"
    run: Callable
    timeout: float = 30.0

    def signature(self) -> str:
        required = self.input_schema.get("required", [])
        args = ", ".join(n if n in required else f"{n}?" for n in self.input_schema["properties"])
        return f"{self.name}({args}): {self.description}"


class Registry:
    def __init__(self):
        self.tools: dict[str, Tool] = {}

    def add(self, tool: Tool) -> None:
        if tool.name in self.tools:
            raise ValueError(f"duplicate tool {tool.name}")
        self.tools[tool.name] = tool

    def describe(self, names: list[str]) -> str:
        return "\n".join(f"- {self.tools[n].signature()}" for n in names)

    def call(self, context, name: str, args: dict, allowed: list[str] | None = None) -> dict:
        started = time.monotonic()
        data, error = None, None
        try:
            if name not in self.tools:
                raise ToolError(f"unknown tool {name}")
            if allowed is not None and name not in allowed:
                raise ToolError(f"tool {name} is not available in this mode")
            tool = self.tools[name]
            problems = schema.errors(args, tool.input_schema)
            if problems:
                raise ToolError("; ".join(problems))
            data = tool.run(context, args)
        except (
            ToolError,
            WorkspaceError,
            PermissionDenied,
            tasks.TaskError,
        ) as failure:
            error = str(failure)
        except (OSError, subprocess.SubprocessError, re.error, UnicodeError) as failure:
            error = f"{type(failure).__name__}: {failure}"
        return {
            "ok": error is None,
            "data": data,
            "error": error,
            "duration_ms": int((time.monotonic() - started) * 1000),
        }


# ------------------------------------------------------------------ files
def list_files(ctx, args):
    path, limit = args.get("path", "."), min(args.get("max_results", 100), 500)
    found = ctx.workspace.files(path)
    if not args.get("recursive", True):
        base = ctx.workspace.resolve(path)
        prefix = "" if base == ctx.workspace.root else ctx.workspace.relative(base) + "/"
        found = sorted(
            {prefix + f[len(prefix) :].split("/")[0] + ("/" if "/" in f[len(prefix) :] else "") for f in found}
        )
    return {"files": found[:limit], "truncated": max(0, len(found) - limit)}


def read_file(ctx, args):
    full = ctx.workspace.resolve(args["path"])
    lines = ctx.workspace.read(args["path"]).splitlines()
    start = max(args.get("start_line", 1), 1)
    end = min(args.get("end_line", start + 119), len(lines))
    shown, size = [], 0
    for number in range(start, end + 1):
        line = f"{number:4d}| {lines[number - 1]}"
        size += len(line) + 1
        if size > READ_LIMIT:
            break
        shown.append(line)
    ctx.read_hashes[ctx.workspace.relative(full)] = digest(full.read_bytes())
    return {
        "path": ctx.workspace.relative(full),
        "text": "\n".join(shown),
        "total_lines": len(lines),
        "end_line": start + len(shown) - 1,
    }


def search_code(ctx, args):
    pattern = re.compile(args["query"] if args.get("regex") else re.escape(args["query"]))
    limit, matches = min(args.get("max_results", 30), 100), []
    for name in ctx.workspace.files(args.get("path", ".")):
        if not fnmatch.fnmatch(name.rsplit("/", 1)[-1], args.get("file_pattern", "*")):
            continue
        for number, line in enumerate(ctx.workspace.read(name).splitlines(), 1):
            if pattern.search(line[:500]):
                matches.append({"path": name, "line": number, "excerpt": line.strip()[:200]})
                if len(matches) >= limit:
                    return {"matches": matches, "truncated": True}
    return {"matches": matches, "truncated": False}


def write_file(ctx, args):
    full = ctx.workspace.resolve(args["path"])
    name = ctx.workspace.relative(full)
    overwrite = args.get("overwrite", False)
    if full.is_file():
        small = len(ctx.workspace.read(args["path"]).splitlines()) <= SMALL_FILE_LINES
        if overwrite and not small:
            raise ToolError(f"{name} is too large to rewrite; use apply_patch")
    hashed = ctx.workspace.write(args["path"], args.get("content", ""), overwrite=overwrite)
    return {"path": name, "sha256": hashed}


def apply_patch(ctx, args):
    name = ctx.workspace.relative(ctx.workspace.resolve(args["path"]))
    diff = ctx.workspace.patch(
        args["path"],
        args.get("old_text", ""),
        args.get("new_text", ""),
        args.get("expected_occurrences", 1),
        ctx.read_hashes.get(name),
    )
    ctx.read_hashes.pop(name, None)
    return {"path": name, "diff": clip(diff, DIFF_LIMIT)}


def rollback_changes(ctx, args):
    if args.get("session_id") not in (None, ctx.run_id):
        raise ToolError("only the current session can be rolled back")
    return {"restored": ctx.workspace.rollback(args.get("scope", "last_patch"))}


# ------------------------------------------------------------------ execution
def run_command(ctx, args):
    argv = args["argv"]
    if argv not in ctx.authorized_commands():
        check_model_command(argv, ctx.workspace.root)
    timeout = min(args.get("timeout_seconds", ctx.config.budgets.command_timeout), 600)
    return ctx.run_command(argv, args.get("cwd", "."), timeout)


def run_tests(ctx, args):
    command_id = args.get("command_id", "unit_tests")
    result = ctx.run_tests(command_id, args.get("timeout_seconds"))
    if result is None:
        raise ToolError(f"no test command '{command_id}' is configured and no test files exist")
    return result


def read_log(ctx, args):
    name = args.get("path", "latest").rsplit("/", 1)[-1]
    logs = sorted(ctx.runner.logs.glob("*.log"))
    if name in ("latest", "latest.log") and logs:
        path = logs[-1]
    elif (ctx.runner.logs / name).is_file():
        path = ctx.runner.logs / name
    else:
        path = ctx.workspace.resolve(args["path"])  # a log file of the project
    if not path.is_file():
        raise ToolError(f"no such log: {args.get('path')}")
    lines = path.read_text(errors="replace").splitlines()
    tail = lines[-min(args.get("tail_lines", 100), 500) :]
    text = "\n".join(tail)
    errors = [ln for ln in lines[: len(lines) - len(tail)] if re.search(r"Traceback|Error|Exception|CRITICAL", ln)]
    if errors:  # keep error context that the tail would drop
        text = "[earlier error lines]\n" + "\n".join(errors[-10:]) + "\n[tail]\n" + text
    return {
        "path": path.name,
        "text": redact(clip(text, min(args.get("max_chars", 12000), 12000))),
    }


# ------------------------------------------------------------------ git
def _git(root, *argv) -> str:
    if not shutil.which("git"):
        raise ToolError("git is not installed")
    command = [
        "git",
        "--no-optional-locks",
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.hooksPath=/dev/null",
        *argv,
    ]
    done = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=20, check=False)
    if done.returncode:
        raise ToolError(done.stderr.strip().splitlines()[-1] if done.stderr.strip() else "git failed")
    return done.stdout


def git_status(ctx, args):
    """The repository of the *user's* project: what was already modified before the agent did anything."""
    root = ctx.source_root or ctx.workspace.root
    branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD").strip()
    modified, staged, untracked = [], [], []
    for line in _git(root, "status", "--porcelain", "--", args.get("path", ".")).splitlines():
        index, work, name = line[0], line[1], line[3:]
        if index == "?":
            untracked.append(name)
            continue
        if index != " ":
            staged.append(name)
        if work != " ":
            modified.append(name)
    return {
        "branch": branch,
        "modified": modified[:100],
        "staged": staged[:100],
        "untracked": untracked[:100],
        "note": "these changes existed before this session and belong to the user",
    }


def git_diff(ctx, args):
    """Changes made by this session (independent of git, so it also works for new projects)."""
    diff = ctx.workspace.diff(args.get("file"))
    return {"diff": clip(diff, DIFF_LIMIT), "files": ctx.workspace.changed_files()}


# ------------------------------------------------------------------ tasks
def create_task(ctx, args):
    task = ctx.tasks.create(
        args["goal"],
        ctx.mode,
        parent=args.get("parent_id") or ctx.root_task,
        acceptance_criteria=args.get("acceptance_criteria", []),
        dependencies=args.get("dependencies", []),
    )
    return {"task_id": task.id}


def update_task(ctx, args):
    task = ctx.tasks.get(args["task_id"])
    evidence = None
    if args["status"] == tasks.COMPLETED:
        raise ToolError("completion is decided by verification; use verify_task")
    ctx.tasks.update(task.id, args["status"], args.get("reason", ""), evidence)
    return {"task_id": task.id, "status": task.status}


def get_task_state(ctx, args):
    task = ctx.tasks.get(args.get("task_id") or ctx.root_task)
    state = {
        "id": task.id,
        "goal": task.goal,
        "status": task.status,
        "criteria": task.acceptance_criteria,
        "error": task.error,
    }
    if args.get("include_children", True):
        state["children"] = [
            {"id": c.id, "goal": c.goal[:80], "status": c.status} for c in ctx.tasks.children(task.id)[:20]
        ]
    return state


def verify_task(ctx, args):
    task = ctx.tasks.get(args.get("task_id") or ctx.root_task)
    results = ctx.verify(args.get("verification_ids"))
    passed = [r for r in results if r["ok"]]
    verdict = "verified" if results and len(passed) == len(results) else "partial" if passed else "failed"
    task.verification = results
    return {"task_id": task.id, "verdict": verdict, "results": results}


# ------------------------------------------------------------------ control actions (no side effects)
def update_hypothesis(ctx, args):
    ctx.add_hypothesis(args["text"])
    return {"recorded": True}


def _control(ctx, args):
    return dict(args)


_ANY = {"type": "object"}


def default_registry() -> Registry:
    registry = Registry()

    def add(name, description, inputs, permission, run, timeout=30.0):
        registry.add(Tool(name, description, inputs, _ANY, permission, run, timeout))

    add(
        "list_files",
        "list files",
        obj(path=STR, recursive=BOOL, max_results=INT),
        "read",
        list_files,
    )
    add(
        "read_file",
        "read lines of a file",
        obj(("path",), path=STR, start_line=INT, end_line=INT),
        "read",
        read_file,
    )
    add(
        "search_code",
        "search text in files",
        obj(
            ("query",),
            query=STR,
            path=STR,
            file_pattern=STR,
            max_results=INT,
            regex=BOOL,
        ),
        "read",
        search_code,
    )
    add(
        "write_file",
        "create a file, or replace a small one with overwrite=true (content is asked for next)",
        obj(("path",), path=STR, content=STR, overwrite=BOOL),
        "write",
        write_file,
    )
    add(
        "apply_patch",
        "change part of a file (the replacement is asked for next)",
        obj(("path",), path=STR, old_text=STR, new_text=STR, expected_occurrences=INT),
        "write",
        apply_patch,
    )
    add(
        "run_command",
        "run python or pytest; argv is a list",
        obj(("argv",), argv=STRS, cwd=STR, timeout_seconds=INT),
        "execute",
        run_command,
    )
    add(
        "read_log",
        "end of a command log ('latest') or log file",
        obj(("path",), path=STR, tail_lines=INT, max_chars=INT),
        "read",
        read_log,
    )
    add(
        "git_status",
        "changes that existed before this session",
        obj(path=STR),
        "read",
        git_status,
    )
    add(
        "git_diff",
        "changes made by this session",
        obj(path=STR, file=STR),
        "read",
        git_diff,
    )
    add(
        "run_tests",
        "run the tests",
        obj(command_id=STR, timeout_seconds=INT),
        "execute",
        run_tests,
        60.0,
    )
    add(
        "create_task",
        "add a subtask",
        obj(
            ("goal",),
            goal=STR,
            parent_id=STR,
            acceptance_criteria=STRS,
            dependencies=STRS,
        ),
        "task",
        create_task,
    )
    add(
        "update_task",
        "mark a subtask BLOCKED, FAILED or CANCELLED",
        obj(("task_id", "status"), task_id=STR, status=STR, reason=STR),
        "task",
        update_task,
    )
    add(
        "get_task_state",
        "progress of tasks",
        obj(task_id=STR, include_children=BOOL),
        "task",
        get_task_state,
    )
    add(
        "verify_task",
        "run the acceptance checks",
        obj(task_id=STR, verification_ids=STRS),
        "execute",
        verify_task,
    )
    add(
        "rollback_changes",
        "undo this session's last change (scope 'last_patch' or 'all')",
        obj(session_id=STR, scope={"type": "string", "enum": ["last_patch", "all"]}),
        "write",
        rollback_changes,
    )
    add(
        "update_hypothesis",
        "write down what you now think the cause is",
        obj(("text",), text=STR),
        "task",
        update_hypothesis,
    )
    add(
        "finish",
        "you think the work is done (it is checked)",
        obj(summary=STR),
        "task",
        _control,
    )
    add(
        "declare_blocked",
        "you cannot continue; say why",
        obj(("reason",), reason=STR),
        "task",
        _control,
    )
    return registry


_COMMON = [
    "list_files",
    "read_file",
    "search_code",
    "update_hypothesis",
    "finish",
    "declare_blocked",
]
_TASKS = ["create_task", "update_task", "get_task_state"]
MODE_TOOLS = {
    "create": [*_COMMON, "write_file", "apply_patch", "run_command", "run_tests", "git_diff", "verify_task"],
    "analyze": [*_COMMON, "run_command", "read_log", "git_status"],
    "debug": [*_COMMON, "apply_patch", "write_file", "run_command", "run_tests", "git_diff", "rollback_changes",
              "verify_task"],
}  # fmt: skip


def available(mode: str, complexity: str, subtasks: bool) -> list[str]:
    """Few tools are easier to choose from: task tools only when the task is not simple."""
    return MODE_TOOLS[mode] + (_TASKS if complexity != "SIMPLE" and subtasks else [])


def python_outline(source: str) -> str:
    """Top-level names of a module with line numbers, to choose what to read."""
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return f"syntax error in line {error.lineno}: {error.msg}"
    kinds = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
    return ", ".join(f"{n.name}:{n.lineno}" for n in tree.body if isinstance(n, kinds))
