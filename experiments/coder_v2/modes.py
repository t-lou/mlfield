"""CREATE, ANALYZE and DEBUG as re-entrant phase sequences: each phase can run again after an interruption."""

import ast
import re

from experiments.coder_v2 import static, tasks, verification
from experiments.coder_v2.agent import BLOCKED, CANCELLED, FAILED, Agent, Stop, work
from experiments.coder_v2.context import Section
from experiments.coder_v2.permissions import PermissionDenied
from experiments.coder_v2.schema import STR, STRS, obj
from experiments.coder_v2.tools import python_outline
from experiments.coder_v2.verification import result
from experiments.coder_v2.workspace import WorkspaceError

LEVELS = ["SIMPLE", "MODERATE", "COMPLEX"]
MAX_FILES = 8
INVESTIGATION_ACTIONS = 8
ADVICE_ACTIONS = 5
REPAIR_ATTEMPTS = 3
WHOLE_FILE_LINES = 200


def assess(files: int, objectives: int, dependencies: bool, has_tests: bool, unknowns: int) -> str:
    """A first estimate from countable facts; it is raised later when the run proves it wrong."""
    points = (files > 1) + (files > 4) + (objectives > 3) + (objectives > 7) + dependencies + (unknowns > 2)
    points += not has_tests and files > 2
    return LEVELS[min(points // 2, 2)]


def _raise_level(agent: Agent, level: str) -> None:
    agent.state["complexity"] = max(agent.state["complexity"], level, key=LEVELS.index)


def _objectives(text: str) -> int:
    bullets = len(re.findall(r"(?m)^\s*(?:[-*]|\d+[.)])\s+", text))
    return max(bullets, len(re.findall(r"[.;\n](?:\s|$)", text)))


def _root(agent: Agent, goal: str, criteria: list[str], description: str = "") -> None:
    if not agent.tasks.tasks:
        task = agent.tasks.create(
            goal[:2000],
            agent.mode,
            acceptance_criteria=criteria,
            description=description,
        )
        agent.tasks.update(task.id, tasks.RUNNING)
    else:
        root = agent.tasks.get(agent.root_task)
        if root.status in (tasks.READY, tasks.BLOCKED, tasks.FAILED):
            agent.tasks.update(root.id, tasks.READY)
            agent.tasks.update(root.id, tasks.RUNNING)


def _add_check(
    agent: Agent,
    check_id: str,
    kind: str,
    independent: bool,
    required: bool = True,
    **spec,
) -> None:
    if not any(c["id"] == check_id for c in agent.state["checks"]):
        agent.state["checks"].append(
            {
                "id": check_id,
                "kind": kind,
                "independent": independent,
                "required": required,
                "spec": spec,
            }
        )


def _configured_checks(agent: Agent) -> None:
    for number, spec in enumerate(agent.config.checks, 1):
        _add_check(agent, f"acceptance_{number}", "command", True, **spec)


# ================================================================== CREATE
PLAN_SHAPE = obj(
    ("files",),
    summary=STR,
    complexity={"type": "string", "enum": LEVELS},
    files={"type": "array", "items": obj(("path",), path=STR, purpose=STR)},
    assumptions=STRS,
    open_questions=STRS,
)


def create(agent: Agent) -> None:
    state, inputs = agent.state, agent.state["inputs"]
    requirement = inputs["requirement"].strip()
    language = inputs.get("language") or "python"
    constraints = "\n".join(f"- {c}" for c in inputs.get("constraints", []))
    if len(re.findall(r"\w{2,}", requirement)) < 4:
        raise Stop(BLOCKED, "the requirement does not say what to build")
    _root(
        agent,
        requirement,
        inputs.get("criteria", []),
        f"Language: {language}\n{constraints}".strip(),
    )

    if state["phase"] == "start":
        _plan(agent, requirement, language)
        state["phase"] = "implement"
        agent.save()
    if state["phase"] == "implement":
        _implement(agent)
        state["phase"] = "tests"
        agent.save()
    if state["phase"] == "tests":
        _checks_for_creation(agent, requirement, language)
        state["phase"] = "fix"
        agent.save()
    agent.verify()
    repair(agent)
    if not agent.verified():
        state["note"] = "Some checks fail. Read the failing output, then fix the code."
        work(agent, agent.verified)
    _consider_advice(agent)


def repair_target(agent: Agent) -> tuple[str | None, str]:
    """The file to fix according to the failing checks, and their output: the innermost project file of a traceback,
    or else what the failing tests import."""
    failing = [r for r in agent.state["evidence"] if r["required"] and not r["ok"]]
    output = "\n".join(r["detail"][-1500:] for r in failing)
    places = [path for path, _ in locate(agent, output)]
    candidates = [p for p in reversed(places) if not verification.is_test_file(p)]
    tests = [p for p in places if verification.is_test_file(p)]
    tests += [
        p for c in agent.state["checks"] if c["id"] in {r["id"] for r in failing} for p in c["spec"].get("paths", [])
    ]
    candidates += [m for t in tests if t in agent.workspace.files() and verification.is_test_file(t)
                   for m in _imported_modules(agent, t)]  # fmt: skip
    candidates += [f["path"] for f in reversed(agent.state["planned_files"])]
    for path in candidates:
        if path in agent.workspace.files() and path not in agent.workspace.protected:
            return path, output
    return None, output


def repair(agent: Agent) -> None:
    """A few direct attempts: here is the file, here is the error, write the fix. A small model does this far more
    reliably than choosing by itself to stop reading and start changing."""
    for _ in range(REPAIR_ATTEMPTS):
        if agent.verified():
            break
        path, output = repair_target(agent)
        if path is None or not output:
            break
        agent.state["note"] = f"These checks fail. Fix the cause in {path}:\n{output[-2000:]}"
        # a short new file is rewritten whole; a user's file only gets a targeted patch
        whole = agent.mode == "create" and len(agent.workspace.read(path).splitlines()) <= WHOLE_FILE_LINES
        before, score = agent.workspace.state_hash(), agent.score()
        if not agent.act("write_file" if whole else "apply_patch", {"path": path})["ok"]:
            break  # no usable fix this way: let the model look around
        agent.verify_change(path, before, score)
    agent.state["note"] = ""


def _consider_advice(agent: Agent) -> None:
    """Failing model-written tests never decide the result. An exception raised inside the program points at a real
    defect and gets a short, bounded attempt at a fix. A mere disagreement about a value is one model output against
    another, so the code is left alone and the user is told."""
    advisory = [r for r in agent.state["evidence"] if not r["required"] and not r["ok"]]
    if not advisory:
        return
    failing = [r["id"] for r in advisory]
    doubt = f"model-written checks fail ({', '.join(failing)}): the code or the test is wrong, please look"
    # an error raised inside the program, not in the test file itself
    output = "\n".join(r["detail"] for r in advisory)
    crashed = any(not verification.is_test_file(path) for path, _ in locate(agent, output))
    if not crashed:
        agent.state["uncertainties"].append(doubt)
        return
    workspace, budgets = agent.workspace, agent.config.budgets
    before = {name: workspace.read(name) for name in workspace.changed_files()}
    agent.state["note"] = (
        "The required checks pass. A test written by a model fails; it may itself be wrong. Change the code only "
        "if the task supports what the test expects, otherwise use finish."
    )
    allowed_actions = budgets.max_tool_actions
    budgets.max_tool_actions = min(allowed_actions, agent.counters["actions"] + ADVICE_ACTIONS)
    try:
        work(agent, lambda: all(r["ok"] for r in agent.state["evidence"]))
    except Stop as stop:
        if stop.status == CANCELLED:
            raise
    finally:
        budgets.max_tool_actions = allowed_actions
    agent.verify()
    if not agent.verified() or any(not r["ok"] for r in agent.state["evidence"]):
        for name, content in before.items():
            if workspace.read(name) != content:
                workspace.write(name, content, overwrite=True, by_model=False)
        agent.verify()
        agent.state["uncertainties"].append(doubt)
    agent.state["note"] = ""


def _plan(agent: Agent, requirement: str, language: str) -> None:
    existing = agent.workspace.files()
    plan = agent.ask_json(
        "plan",
        [*agent.base_sections()],
        f"Plan the {language} project for this task. List the files to write (at most {MAX_FILES}, as few as "
        "possible, relative paths, the entry point last), one sentence on the purpose of each. Choose sensible "
        "behaviour for anything left open and list it under assumptions. Do not list test files.\n"
        'Format: {"summary": "...", "complexity": "SIMPLE", "files": [{"path": "main.py", "purpose": "..."}], '
        '"assumptions": [], "open_questions": []}',
        PLAN_SHAPE,
    )
    plan = plan or {"files": []}
    files = []
    for item in plan["files"]:
        try:
            path = agent.workspace.relative(agent.workspace.resolve(item["path"]))
        except WorkspaceError:
            continue
        if path != "." and not verification.is_test_file(path) and path not in [f["path"] for f in files]:
            files.append({"path": path, "purpose": item.get("purpose", "")})
    if not files:
        files = [{"path": "main.py", "purpose": "the whole program"}]
        agent.state["uncertainties"].append("the model gave no usable file plan; a single main.py was assumed")
    if len(files) > MAX_FILES:
        agent.state["uncertainties"].append(f"the plan was reduced to {MAX_FILES} files")
        files = files[:MAX_FILES]
    agent.state["planned_files"] = files
    agent.state["assumptions"] = [a[:300] for a in plan.get("assumptions", [])][:8]
    agent.state["uncertainties"] += [f"open question: {q[:300]}" for q in plan.get("open_questions", [])][:5]
    agent.state["complexity"] = assess(len(files), _objectives(requirement), False, bool(existing),
                                       len(plan.get("open_questions", [])))  # fmt: skip
    _raise_level(agent, plan.get("complexity", "SIMPLE"))
    agent.state["facts"].append("Planned files: " + "; ".join(f"{f['path']}: {f['purpose']}" for f in files))

    if len(files) > 1:  # decompose: one subtask per file, in order
        previous = None
        for item in files[: agent.config.budgets.max_subtasks]:
            previous = agent.tasks.create(
                f"Write {item['path']}: {item['purpose']}"[:300], "create", parent=agent.root_task,
                relevant_files=[item["path"]], dependencies=[previous] if previous else [],
            ).id  # fmt: skip


def _interfaces(agent: Agent, skip: str) -> str:
    """Signatures of the files written so far, so that the next file calls them correctly."""
    parts = []
    for name in agent.state["written"]:
        if name == skip:
            continue
        source = agent.workspace.read(name)
        if name.endswith(".py"):
            try:
                tree = ast.parse(source)
            except SyntaxError:
                continue
            kinds = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
            lines = source.splitlines()
            heads = [lines[n.lineno - 1].strip() for n in ast.walk(tree) if isinstance(n, kinds)]
            parts.append(f"# {name}\n" + "\n".join(heads))
        else:
            parts.append(f"# {name}\n{source[:600]}")
    return "\n\n".join(parts)


def _generate_file(agent: Agent, path: str, purpose: str):
    """The complete content of a planned file, or a false value if the model produced none."""
    existing = []
    if path in agent.workspace.files():  # --allow-existing: change the user's file, do not invent it anew
        existing = [Section(f"Current content of {path} (keep what the task does not change)",
                            agent.workspace.read(path), 1)]  # fmt: skip
    for attempt in range(agent.config.budgets.max_identical_failures):
        code = agent.ask_block(
            f"content of {path}",
            [
                *agent.base_sections(),
                Section("Already written", _interfaces(agent, path), 2),
                *existing,
            ],
            f"Write the complete file `{path}` ({purpose}). Complete working code, no placeholders, no "
            "demo code at import time. Put it in one code block.",
            temperature=0.2 + 0.3 * attempt,
        )
        if code:
            break
    return code


def _write_planned(agent: Agent, path: str, code: str, subtask) -> None:
    envelope = agent.act(
        "write_file",
        {"path": path, "content": code, "overwrite": True},
        by_model=False,
    )
    agent.state["written"].append(path)
    if subtask:
        ok = envelope["ok"] and verification.syntax(agent.workspace)["ok"]
        if ok:
            agent.tasks.update(
                subtask.id,
                tasks.COMPLETED,
                evidence=[result("syntax", True, "parses")],
            )
        else:
            agent.tasks.update(subtask.id, tasks.FAILED, "the file does not parse")
    agent.save()


def _implement(agent: Agent) -> None:
    state = agent.state
    for item in state["planned_files"]:
        path = item["path"]
        if path in state["written"]:
            continue
        subtask = next(
            (t for t in agent.tasks.children(agent.root_task) if path in t.relevant_files),
            None,
        )
        if subtask and subtask.status != tasks.RUNNING:
            agent.tasks.update(subtask.id, tasks.RUNNING)
        state["note"] = f"Writing {path}: {item['purpose']}"
        code = _generate_file(agent, path, item["purpose"])
        if not code:
            agent.state["uncertainties"].append(f"{path} could not be generated")
            if subtask:
                agent.tasks.update(subtask.id, tasks.FAILED, "no complete content")
            state["written"].append(path)  # the files check will fail and the fix loop can try again
            continue
        _write_planned(agent, path, code, subtask)
    state["note"] = ""


def _import_checks(agent: Agent, modules: list[str]) -> None:
    for path in modules:  # "can the project execute": every module imports
        name = path[:-3].replace("/", ".").removeprefix("src.")
        if all(part.isidentifier() for part in name.split(".")):
            _add_check(agent, f"import_{name}", "command", False,
                       argv=["python", "-c", f"import importlib; importlib.import_module({name!r})"])  # fmt: skip


def _example_checks(agent: Agent, examples, modules: list[str]) -> None:
    """Tests from the input/output examples of the requirement."""
    workspace = agent.workspace
    defined = {}
    for path in modules:
        for part in python_outline(workspace.read(path)).split(", "):
            defined.setdefault(part.split(":")[0], path[:-3].replace("/", "."))
    fallback = modules[-1][:-3].replace("/", ".")
    name = "tests/test_examples.py"
    if name not in workspace.files():
        workspace.write(name, verification.example_tests(
            examples, {f: defined.get(f, fallback) for f, _, _ in examples}), by_model=False)  # fmt: skip
    workspace.protected.add(name)
    _add_check(agent, "examples", "tests", True, paths=[name])


def _checks_for_creation(agent: Agent, requirement: str, language: str) -> None:
    state, workspace = agent.state, agent.workspace
    planned = [f["path"] for f in state["planned_files"]]
    _add_check(agent, "files", "files", False, paths=planned)
    _add_check(agent, "syntax", "syntax", False)
    _add_check(agent, "names", "names", False, paths=planned)
    modules = [p for p in planned if p.endswith(".py") and p in workspace.files()]
    _configured_checks(agent)
    if language.lower() != "python" or not modules:
        if not agent.config.checks:
            state["uncertainties"].append(f"no automatic behaviour check for {language}; pass --check to add one")
        return
    _import_checks(agent, modules)

    existing = [f for f in verification.test_files(workspace) if f not in workspace.protected]
    if existing:
        workspace.protected |= set(existing)
        _add_check(agent, "existing_tests", "tests", True, paths=existing)

    examples = verification.requirement_examples(requirement)
    if examples:
        _example_checks(agent, examples, modules)
    if not existing and not examples and not agent.config.checks:
        _generated_tests(agent, modules)


def _generated_tests(agent: Agent, modules: list[str]) -> None:
    """Tests written by the model are useful to find crashes, but they are not independent evidence."""
    sources = "\n\n".join(f"# {m}\n{agent.workspace.read(m)}" for m in modules)
    code = agent.ask_block(
        "tests",
        [*agent.base_sections(), Section("Code under test", sources, 1)],
        "Write at most 4 short pytest tests of behaviour that the task states. Import from the modules above, use "
        "tmp_path for files. Every test must pass for any correct implementation on every run: assert properties, "
        "not one particular wording, random choice, date or time. Include all imports. One code block.",
        1200,
    )
    code, _ = static.add_imports(code, static.local_definitions({m: agent.workspace.read(m) for m in modules}))
    try:
        tree = ast.parse(code)
    except SyntaxError:
        tree = None
    if not tree or not any(isinstance(n, ast.FunctionDef) and n.name.startswith("test_") for n in tree.body):
        agent.state["uncertainties"].append("no usable tests could be generated; behaviour is unverified")
        return
    name = "tests/test_generated.py"
    agent.workspace.write(name, code, overwrite=True, by_model=False)
    agent.workspace.protected.add(name)
    _add_check(agent, "generated_tests", "tests", False, required=False, paths=[name])  # the test may be wrong


# ================================================================== ANALYZE and DEBUG helpers
_FRAME = re.compile(r'File "([^"]+)", line (\d+)(?:, in (\S+))?')
_PYTEST_FRAME = re.compile(r"(?m)^([\w./-]+\.py):(\d+): ")
_EXCEPTION = re.compile(r"(?m)^(?:E\s+)?([A-Za-z_][\w.]*(?:Error|Exception|Interrupt|Exit)\b.*)$")


def locate(agent: Agent, output: str) -> list[tuple[str, int]]:
    """(file, line) of the project files named in a traceback, innermost last."""
    places = []
    for match in [*_FRAME.finditer(output), *_PYTEST_FRAME.finditer(output)]:
        try:
            full = agent.workspace.resolve(match.group(1))
        except WorkspaceError:
            continue
        if full.is_file():
            place = (agent.workspace.relative(full), int(match.group(2)))
            if place in places:
                places.remove(place)
            places.append(place)
    return places


def exception_line(output: str) -> str:
    found = _EXCEPTION.findall(output)
    return found[-1].strip()[:300] if found else ""


def entry_points(agent: Agent) -> list[str]:
    scored = []
    for name in agent.workspace.files():
        if name.endswith(".py") and not verification.is_test_file(name):
            source = agent.workspace.read(name)
            score = ("__name__" in source and "__main__" in source) * 2 + name.endswith(("main.py", "__main__.py"))
            score += name.endswith(("app.py", "cli.py", "run.py"))
            if score:
                scored.append((-score, name.count("/"), name))
    return [name for *_, name in sorted(scored)]


def _imported_modules(agent: Agent, name: str) -> list[str]:
    try:
        tree = ast.parse(agent.workspace.read(name))
    except SyntaxError:
        return []
    modules = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module]
    modules += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    files = set(agent.workspace.files())
    paths = [prefix + m.replace(".", "/") + ".py" for m in modules for prefix in ("", "src/")]
    return [p for p in paths if p in files]


def _read_around(agent: Agent, places: list[tuple[str, int]]) -> None:
    """Show the model the code named by a traceback: one snippet per file, and for a failing assertion, which names
    only the test, the code that the test imports."""
    last = dict(places)  # the innermost line of each file
    for path, line in list(last.items())[-3:]:
        agent.act(
            "read_file",
            {"path": path, "start_line": max(line - 12, 1), "end_line": line + 8},
            by_model=False,
        )
    if last and all(verification.is_test_file(path) for path in last):
        tested = dict.fromkeys(m for path in last for m in _imported_modules(agent, path))
        for path in list(tested)[:3]:
            agent.act("read_file", {"path": path, "end_line": 80}, by_model=False)


def _finding(
    agent: Agent,
    title: str,
    detail: str,
    kind: str,
    evidence: str = "",
    severity: str = "error",
) -> None:
    entry = {
        "title": title[:200],
        "detail": detail[:800],
        "kind": kind,
        "evidence": evidence,
        "severity": severity,
    }
    if entry not in agent.state["findings"]:
        agent.state["findings"].append(entry)


def _project_facts(agent: Agent) -> None:
    files = agent.workspace.files()
    python = [f for f in files if f.endswith(".py")]
    entries = entry_points(agent)
    external = set()
    for name in python:
        try:
            tree = ast.parse(agent.workspace.read(name))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                external |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                external.add(node.module.split(".")[0])
    local = {f.removeprefix("src/").split("/")[0].removesuffix(".py") for f in python}
    import sys

    external = sorted(external - local - set(sys.stdlib_module_names))
    agent.state["facts"] += [
        f"{len(files)} files, {len(python)} Python files; entry points: {', '.join(entries[:4]) or 'none found'}",
        f"third-party imports: {', '.join(external) or 'none'}",
    ]
    tests = verification.test_files(agent.workspace)
    agent.state["complexity"] = assess(len(python), _objectives(agent.tasks.get(agent.root_task).goal),
                                       bool(external), bool(tests), 0)  # fmt: skip


def _execute(agent: Agent, argv: list[str], label: str) -> dict | None:
    agent.counters["actions"] += 1
    try:
        done = agent.run_command(argv)
    except PermissionDenied as error:
        agent.state["uncertainties"].append(f"not executed: {error}")
        agent.observe(f"{label}: not executed: {error}")
        return None
    output = done["stderr"] + "\n" + done["stdout"]
    agent.observe(f"{label} `{' '.join(argv)}` exit {done['exit_code']}{' TIMED OUT' if done['timed_out'] else ''}\n"
                  f"{output[-2000:]}", "run")  # fmt: skip
    return done


# ================================================================== ANALYZE
REPORT_SHAPE = obj(
    ("summary", "findings"),
    summary=STR,
    findings={"type": "array", "items": obj(("title",), title=STR, detail=STR,
                                            kind={"type": "string", "enum": ["observation", "hypothesis"]},
                                            evidence=STR)},
)  # fmt: skip


def analyze(agent: Agent) -> None:
    state, inputs = agent.state, agent.state["inputs"]
    goal = "Analyze this program and report errors, warnings and potential problems."
    criteria = inputs.get("objectives") or ["Findings are backed by evidence"]
    _root(
        agent,
        goal,
        criteria,
        f"Expected behaviour: {inputs['expected']}" if inputs.get("expected") else "",
    )

    if state["phase"] == "start":
        _project_facts(agent)
        _static_findings(agent)
        _run_findings(agent)
        for log in inputs.get("logs", []):
            agent.act("read_log", {"path": log, "tail_lines": 80}, by_model=False)
        state["phase"] = "investigate"
        agent.save()
    if state["phase"] == "investigate":
        start = agent.counters["actions"]
        limit = min(INVESTIGATION_ACTIONS, agent.config.budgets.max_tool_actions)
        state["note"] = "Investigate with a few actions, then use finish."
        finished = False

        def done() -> bool:
            nonlocal finished
            finished = True
            return True

        # a bounded look around; the report is written even when the model never says it is done
        allowed_actions = agent.config.budgets.max_tool_actions
        agent.config.budgets.max_tool_actions = min(allowed_actions, start + limit)
        try:
            work(agent, done)
        except Stop as stop:
            if stop.status not in ("BUDGET_EXHAUSTED", FAILED, BLOCKED) or agent.counters["model_calls"] >= \
                    agent.config.budgets.max_model_calls:  # fmt: skip
                raise
            state["uncertainties"].append(f"investigation ended early: {stop.reason}")
        finally:
            agent.config.budgets.max_tool_actions = allowed_actions
        state["phase"] = "report"
        state["note"] = ""
        agent.save()
    _model_report(agent)


def _static_findings(agent: Agent) -> None:
    check = verification.syntax(agent.workspace)
    if not check["ok"]:
        key = agent.observe(f"syntax check: {check['detail']}", "verify")
        _finding(agent, "Syntax error", check["detail"], "observation", key)


def _run_findings(agent: Agent) -> None:
    inputs = agent.state["inputs"]
    argv = inputs.get("command")
    if not argv:
        argv = agent.config.commands.get(inputs.get("command_id") or "smoke_test")
    if not argv:
        entries = entry_points(agent)
        argv = ["python", entries[0]] if entries else None
    if not argv:
        agent.state["uncertainties"].append("no command to execute: the program was only read")
        return
    done = _execute(agent, argv, "program run")
    if done is None:
        return
    key = agent.state["observations"][-1]["id"]
    output = done["stderr"] + "\n" + done["stdout"]
    command = " ".join(argv)
    if done["timed_out"]:
        _finding(agent, "The program did not finish in time", command, "observation", key)
    elif done["exit_code"]:
        places = locate(agent, output)
        where = f" at {places[-1][0]}:{places[-1][1]}" if places else ""
        _finding(agent, f"{exception_line(output) or 'exit code ' + str(done['exit_code'])}{where}",
                 f"`{command}` exited with {done['exit_code']}", "observation", key)  # fmt: skip
        _read_around(agent, places)
    else:
        _finding(
            agent,
            "The program ran and exited with code 0",
            command,
            "observation",
            key,
            "info",
        )
    for line in dict.fromkeys(re.findall(r"(?m)^.*(?:Warning|WARNING)\b.*$", output)):
        _finding(agent, "Warning printed", line.strip(), "observation", key, "warning")


def _model_report(agent: Agent) -> None:
    report = agent.ask_json(
        "analysis report",
        agent.base_sections(),
        "Write the analysis. For every finding give a short title, a detail, and kind: 'observation' only if an "
        "observation above shows it (then put its id, e.g. E3, in evidence), otherwise 'hypothesis'. Do not repeat "
        "the run result. An empty list is fine.\n"
        'Format: {"summary": "...", "findings": [{"title": "...", "detail": "...", "kind": "hypothesis", '
        '"evidence": ""}]}',
        REPORT_SHAPE,
        900,
    )
    if report is None:
        agent.state["uncertainties"].append("the model wrote no valid report; only direct observations are listed")
        agent.state["phase"] = "done"
        return
    known = {o["id"] for o in agent.state["observations"]}
    for item in report["findings"][:10]:
        kind = item.get("kind", "hypothesis")
        key = item.get("evidence", "").strip("[] ")
        if kind == "observation" and key not in known:
            kind = "hypothesis"  # a claim without evidence is not confirmed
        _finding(
            agent,
            item["title"],
            item.get("detail", ""),
            kind,
            key if key in known else "",
            "note",
        )
    agent.state["summary"] = report["summary"][:1500]
    agent.state["phase"] = "done"


# ================================================================== DEBUG
def debug(agent: Agent) -> None:
    state, inputs = agent.state, agent.state["inputs"]
    criteria = ["The reported problem no longer occurs", "Existing tests still pass"]
    if inputs.get("expected"):
        criteria.append(f"Expected behaviour: {inputs['expected']}")
    _root(agent, f"Fix this problem: {inputs['issue']}", criteria)

    if state["phase"] == "start":
        _project_facts(agent)
        if agent.source_root:
            status = agent.registry.call(agent, "git_status", {})
            if status["ok"]:
                own = status["data"]["modified"] + status["data"]["staged"] + status["data"]["untracked"]
                state["facts"].append(f"user changes present before this session: {', '.join(own[:10]) or 'none'}")
        _reproduce(agent)
        state["phase"] = "fix"
        agent.save()

    def fixed() -> bool:
        return agent.verified() and bool(agent.workspace.changed_files())

    def acceptable() -> bool:  # without a failing reproduction, "no change needed" is a legitimate end
        return fixed() or (not state["reproduced"] and (agent.verified() or not state["checks"]))

    agent.verify()
    if not fixed() and state["reproduced"]:
        repair(agent)
    if not fixed():
        state["note"] = ("Find the cause, fix it with a small change, and the checks run automatically."
                         if state["reproduced"] else "The problem could not be reproduced. Inspect the code.")  # fmt: skip
        work(agent, acceptable)


def _run_reproduction(agent: Agent, argv: list[str], outputs: list[str]) -> None:
    """Run the command that shows the problem and keep it as a check."""
    state, inputs = agent.state, agent.state["inputs"]
    done = _execute(agent, argv, "reproduction")
    if done is not None:
        spec = {"argv": argv}
        if inputs.get("expect_output"):
            spec["stdout_contains"] = inputs["expect_output"]
        _add_check(agent, "reproduction", "command", True, **spec)
        outcome = verification.command("reproduction", spec, done)
        state["reproduced"] = not outcome["ok"]
        outputs.append(done["stderr"] + "\n" + done["stdout"])


def _record_baseline(agent: Agent, baseline: list[dict], has_command: bool, outputs: list[str]) -> None:
    """What already fails before any change."""
    state = agent.state
    for outcome, check in zip(baseline, state["checks"], strict=True):
        if check["kind"] == "tests":
            names = [f.split(" - ")[0] for f in outcome.get("failures", [])]
            # with a separate reproduction, tests that failed before need not pass; new failures always block
            check["spec"].update(
                baseline=names,
                tolerate_baseline=any(c["id"] == "reproduction" for c in state["checks"]),
            )
            if names:
                state["facts"].append(f"tests failing before any change: {', '.join(names[:8])}")
        if not outcome["ok"]:
            state["reproduced"] = state["reproduced"] or not has_command
            outputs.append(outcome["detail"])


def _note_reproduction(state: dict) -> None:
    if not state["checks"]:
        state["uncertainties"].append("no reproduction command and no tests: a fix cannot be verified")
    elif not state["reproduced"]:
        state["uncertainties"].append("the problem was not reproduced by the available checks")
    else:
        state["facts"].append("the problem was reproduced before any change")


def _reproduce(agent: Agent) -> None:
    state, inputs = agent.state, agent.state["inputs"]
    argv = inputs.get("command")
    test_argv = inputs.get("test_command") or agent.config.commands.get("unit_tests")
    tests = verification.test_files(agent.workspace)
    agent.workspace.protected |= set(tests)
    state["reproduced"] = False
    outputs = []
    if argv:
        _run_reproduction(agent, argv, outputs)
    _configured_checks(agent)
    if test_argv:
        _add_check(agent, "unit_tests", "command", True, argv=test_argv)
    elif tests:
        _add_check(agent, "tests", "tests", True, paths=tests)
    baseline = agent.verify()
    _record_baseline(agent, baseline, bool(argv), outputs)
    _note_reproduction(state)
    output = "\n".join(outputs)
    if exception_line(output):
        state["facts"].append(f"error seen: {exception_line(output)}")
    places = locate(agent, output)
    if places:
        _read_around(agent, places)
    else:
        for name in entry_points(agent)[:2]:
            agent.act("read_file", {"path": name, "end_line": 80}, by_model=False)


MODES = {"create": create, "analyze": analyze, "debug": debug}
