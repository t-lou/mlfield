"""``python -m experiments.coder_v2 <command>``."""

import argparse
import json
import shlex
import sys
from pathlib import Path

from experiments.coder_v2 import reporting
from experiments.coder_v2.config import Config
from experiments.coder_v2.tools import MODE_TOOLS, default_registry
from experiments.coder_v2.workspace import WorkspaceError

EXIT = {
    "SUCCESS": 0,
    "PARTIAL": 1,
    "BLOCKED": 2,
    "FAILED": 3,
    "BUDGET_EXHAUSTED": 4,
    "CANCELLED": 5,
}
USAGE_ERROR = 64


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, help="JSON configuration file")
    common.add_argument("--state-dir", help="where runs are stored (default ~/.coderv2/runs)")

    running = argparse.ArgumentParser(add_help=False, parents=[common])
    running.add_argument("--model", help="'auto', a catalog key or a .gguf file")
    running.add_argument("--n-ctx", type=int)
    running.add_argument("--threads", type=int)
    running.add_argument("--gpu-layers", type=int)
    running.add_argument("--temperature", type=float)
    running.add_argument("--max-actions", type=int)
    running.add_argument("--max-model-calls", type=int)
    running.add_argument("--max-patches", type=int)
    running.add_argument("--max-seconds", type=float)
    running.add_argument(
        "--allow-unsandboxed",
        action="store_true",
        help="run code without an OS sandbox",
    )

    parser = argparse.ArgumentParser(prog="coderv2", description="Small-model coding agent")
    commands = parser.add_subparsers(dest="command", required=True)

    create = commands.add_parser("create", parents=[running], help="write a new program")
    create.add_argument("--req", type=Path, required=True)
    create.add_argument("--target", type=Path, required=True)
    create.add_argument("--language", default="python")
    create.add_argument("--constraint", action="append", default=[])
    create.add_argument("--criterion", action="append", default=[], help="textual acceptance criterion")
    create.add_argument(
        "--check",
        action="append",
        default=[],
        help="acceptance command that must exit with 0",
    )
    create.add_argument("--allow-existing", action="store_true", help="work in a non-empty target")

    analyze = commands.add_parser("analyze", parents=[running], help="inspect and run a program (read-only)")
    analyze.add_argument("--path", type=Path, required=True)
    analyze.add_argument("--command", dest="run", help='e.g. "python main.py input.txt"')
    analyze.add_argument("--command-id", help="a command from the configuration")
    analyze.add_argument("--expected", help="expected behaviour")
    analyze.add_argument("--log", action="append", default=[], help="log file inside the project")
    analyze.add_argument("--objective", action="append", default=[])

    debug = commands.add_parser("debug", parents=[running], help="reproduce and fix a problem in a copy")
    debug.add_argument("--path", type=Path, required=True)
    debug.add_argument("--issue", required=True, help="description, or a file containing it")
    debug.add_argument("--command", dest="run", help="command that shows the problem")
    debug.add_argument("--expect-output", help="text the fixed command prints")
    debug.add_argument("--expected")
    debug.add_argument("--test-command")

    resume = commands.add_parser("resume", parents=[running], help="continue an interrupted or stopped run")
    for name, text in (("status", "show a run"), ("cancel", "stop a run"), ("apply", "copy a fix into the project"),
                       ("rollback", "undo what a run wrote")):  # fmt: skip
        sub = commands.add_parser(name, parents=[common], help=text)
        sub.add_argument("--task-id", required=True)
    resume.add_argument("--task-id", required=True)
    commands.add_parser("tools", help="list the tools")
    hardware = commands.add_parser("hardware", help="detected memory and the models that fit")
    hardware.add_argument("--n-ctx", type=int, default=8192)
    return parser


def load_config(args) -> Config:
    path = args.config
    if args.command == "resume" and path is None:  # the settings the run was started with
        saved = Path(args.state_dir or Config().state_dir).expanduser() / args.task_id / "config.json"
        path = saved if saved.is_file() else None
    config = Config.load(path)
    if args.state_dir:
        config.state_dir = args.state_dir
    for flag, name in (("model", "model"), ("n_ctx", "n_ctx"), ("threads", "threads"), ("gpu_layers", "gpu_layers"),
                       ("temperature", "temperature")):  # fmt: skip
        if getattr(args, flag, None) is not None:
            setattr(config.model, name, getattr(args, flag))
    for flag, name in (("max_actions", "max_tool_actions"), ("max_model_calls", "max_model_calls"),
                       ("max_patches", "max_patches"), ("max_seconds", "max_seconds")):  # fmt: skip
        if getattr(args, flag, None) is not None:
            setattr(config.budgets, name, getattr(args, flag))
    if getattr(args, "allow_unsandboxed", False):
        config.allow_unsandboxed = True
    config.checks += [{"argv": shlex.split(c)} for c in getattr(args, "check", [])]
    return config


def inputs_of(args) -> dict:
    if args.command == "create":
        return {
            "requirement": args.req.read_text(),
            "target": str(args.target),
            "language": args.language,
            "constraints": args.constraint,
            "criteria": args.criterion,
            "allow_existing": args.allow_existing,
        }
    inputs = {"source": str(args.path), "expected": args.expected}
    if args.run:
        inputs["command"] = shlex.split(args.run)
    if args.command == "analyze":
        return {
            **inputs,
            "command_id": args.command_id,
            "logs": args.log,
            "objectives": args.objective,
        }
    issue = Path(args.issue)
    is_file = len(args.issue) < 200 and "\n" not in args.issue and issue.is_file()
    inputs["issue"] = (issue.read_text() if is_file else args.issue).strip()
    inputs["expect_output"] = args.expect_output
    if args.test_command:
        inputs["test_command"] = shlex.split(args.test_command)
    return inputs


def _show(result: dict) -> None:
    print(f"\n[{result['status']}] {result['reason']}")
    for item in result["findings"]:
        if item["severity"] != "info":
            print(f"  {item['kind']}: {item['title']}")
    for name in result["changed_files"]:
        print(f"  changed: {name}")
    for line in result["recovery"]:
        print(f"  {line}")
    print(f"  task id: {result['task_id']}\n  report:  {result['report']}")


def _list_tools(args, config) -> int:
    registry = default_registry()
    for name, tool in registry.tools.items():
        modes = ",".join(m for m, names in MODE_TOOLS.items() if name in names) or "task tools"
        print(f"{tool.signature()}  [{tool.permission}; {modes}]")
    return 0


def _print_hardware(args, config) -> int:
    from components.llm.catalog import hardware_report
    from components.llm.hardware import detect_hardware

    print(hardware_report(detect_hardware(), args.n_ctx))
    return 0


def _print_status(args, config) -> int:
    run_dir, state = reporting.load(config.state_dir, args.task_id)
    print(f"{state['run_id']}: {state['status'] or 'running or interrupted'} {state['reason']}".rstrip())
    for task in state["tasks"]:
        print(f"  {task['id']} {task['status']:9} {task['goal'].splitlines()[0][:80]}")
    print(f"  counters: {json.dumps(state['counters'])}")
    return 0


def _cancel(args, config) -> int:
    run_dir, state = reporting.load(config.state_dir, args.task_id)
    if state["status"]:
        for task in state["tasks"]:
            if task["status"] != "COMPLETED":
                task["status"] = "CANCELLED"
        state["status"], state["reason"] = "CANCELLED", "cancelled by the user"
        (run_dir / "state.json").write_text(json.dumps(state, indent=1))
    else:
        (run_dir / "cancel").write_text("")
    print(f"cancelled {args.task_id}")
    return 0


def _apply(args, config) -> int:
    for name in reporting.apply_changes(config, args.task_id):
        print(f"applied: {name}")
    return 0


def _rollback(args, config) -> int:
    for name in reporting.rollback_run(config, args.task_id):
        print(f"restored: {name}")
    return 0


# commands that need no configuration, and commands on a configured state directory
_PLAIN_COMMANDS = {"tools": _list_tools, "hardware": _print_hardware}
_RUN_COMMANDS = {"status": _print_status, "cancel": _cancel, "apply": _apply, "rollback": _rollback}


def main(argv: list[str] | None = None, model_factory=None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command in _PLAIN_COMMANDS:
            return _PLAIN_COMMANDS[args.command](args, None)

        config = load_config(args)
        if args.command in _RUN_COMMANDS:
            return _RUN_COMMANDS[args.command](args, config)

        if model_factory is None:
            from experiments.coder_v2.model import LlamaModel

            model_factory = LlamaModel
        inputs = None if args.command == "resume" else inputs_of(args)
        model = model_factory(config.model)
        if inputs is None:
            result = reporting.resume(config, model, args.task_id)
        else:
            result = reporting.start(config, model, args.command, inputs)
        _show(result)
        return EXIT[result["status"]]
    except KeyboardInterrupt:
        return 130
    except (FileNotFoundError, ValueError, ImportError, WorkspaceError) as error:
        print(f"error: {error}", file=sys.stderr)
        return USAGE_ERROR
