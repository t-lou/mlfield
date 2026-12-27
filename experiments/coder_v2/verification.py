"""Evidence. A check result says whether it passed and whether it is independent of the model."""

import ast
import re

from experiments.coder_v2.workspace import is_test_file

_NUMBER = {name: re.compile(rf"(\d+) {name}") for name in ("passed", "failed", "error")}
PYTEST = ["python", "-m", "pytest", "-q", "-rfE", "--tb=short", "-p", "no:cacheprovider", "--rootdir=.",
          "--confcutdir=."]  # fmt: skip

from experiments.coder_v2 import static


def result(check_id: str, ok: bool, detail: str, independent: bool = False, **more) -> dict:
    return {
        "id": check_id,
        "ok": ok,
        "independent": independent,
        "detail": detail,
        **more,
    }


def test_summary(run: dict) -> dict:
    text = run["stdout"] + "\n" + run["stderr"]
    last = next((ln for ln in reversed(run["stdout"].splitlines()) if " in " in ln), "")
    counts = {name: int(m.group(1)) if (m := pattern.search(last)) else 0 for name, pattern in _NUMBER.items()}
    failures = re.findall(r"(?m)^(?:FAILED|ERROR) (.+)$", text)
    return {
        "exit_code": run["exit_code"],
        "passed": counts["passed"],
        "failed": counts["failed"] + counts["error"],
        "failures": failures[:10],
        "output": text[-3000:],
        "log": run["log"],
        "timed_out": run["timed_out"],
    }


def syntax(workspace) -> dict:
    problems = []
    for name in workspace.files():
        if name.endswith(".py"):
            try:
                ast.parse(workspace.read(name), name)
            except SyntaxError as error:
                problems.append(f"{name}:{error.lineno}: {error.msg}")
    return result("syntax", not problems, "; ".join(problems) or "all Python files parse")


def names(workspace, paths: list[str]) -> dict:
    problems = [
        f"File \"{path}\", line {line}: name '{name}' is used but never defined or imported"
        for path in paths
        if path.endswith(".py") and path in workspace.files()
        for name, line in static.undefined_names(workspace.read(path)).items()
    ]
    return result("names", not problems, "\n".join(problems) or "no undefined names")


def required_files(workspace, paths: list[str]) -> dict:
    missing = [p for p in paths if not (workspace.root / p).is_file() or not workspace.read(p).strip()]
    return result(
        "files",
        not missing,
        f"missing or empty: {', '.join(missing)}" if missing else "all files exist",
    )


def command(check_id: str, spec: dict, run: dict) -> dict:
    problems = []
    expected = spec.get("expect_exit", 0)
    if run["timed_out"]:
        problems.append("timed out")
    elif run["exit_code"] != expected:
        problems.append(f"exit code {run['exit_code']}, expected {expected}")
    needle = spec.get("stdout_contains")
    if needle and needle not in run["stdout"]:
        problems.append(f"stdout does not contain {needle!r}")
    output = (run["stdout"] + "\n" + run["stderr"]).strip()[-2000:]
    detail = "; ".join(problems) + ("\n" + output if problems else "") or "passed"
    return result(check_id, not problems, detail, independent=True, log=run["log"])


def test_files(workspace) -> list[str]:
    return [f for f in workspace.files() if is_test_file(f) and not f.endswith("conftest.py")]


_CALL = re.compile(r"(?<![.\w])([A-Za-z_]\w*)\(")
_ARROW = re.compile(r"[ \t`]*(?:->|→|==|returns)[ \t`]*([^\n]+)")


def _closing(text: str, start: int) -> int | None:
    """Position of the parenthesis that closes the one before ``start``, on the same line."""
    depth, quote = 1, ""
    for position in range(start, len(text)):
        char = text[position]
        if char == "\n":
            return None
        if quote:
            quote = "" if char == quote else quote
        elif char in "\"'":
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
            if not depth:
                return position
    return None


def _literal_prefix(text: str) -> str | None:
    """The longest leading part that is a Python literal: "3, because ..." -> "3"."""
    text = text.strip()
    for end in range(min(len(text), 200), 0, -1):
        if end < len(text) and (text[end - 1].isalnum() and text[end].isalnum()):
            continue  # do not cut a word or number
        part = text[:end].rstrip(" `.,;:")
        try:
            value = ast.literal_eval(part)
        except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
            continue
        rest = text[end:].lstrip()
        if not isinstance(value, tuple) or part.startswith("("):
            return part if rest[:1] not in ("+", "-", "*", "/") else None
    return None


def requirement_examples(text: str) -> list[tuple[str, str, str]]:
    """``f(1, 'a') -> 3`` in the requirements: an expected value that does not come from the model."""
    found = []
    for match in _CALL.finditer(text):
        end = _closing(text, match.end())
        arrow = end is not None and _ARROW.match(text, end + 1)
        if not arrow:
            continue
        call_text = text[match.start() : end + 1]
        try:
            call = ast.parse(call_text, mode="eval").body
            for node in [*call.args, *(k.value for k in call.keywords)]:
                ast.literal_eval(node)
        except (SyntaxError, ValueError, TypeError, AttributeError):
            continue
        expected = _literal_prefix(arrow.group(1))
        if expected is not None:
            found.append((match.group(1), call_text, expected))
    return found


def example_tests(examples: list[tuple[str, str, str]], modules: dict[str, str]) -> str:
    """A pytest file for the examples; ``modules`` maps a function name to the module that should define it."""
    lines = [
        '"""Examples from the requirements. Written by the controller, not by the model."""',
        "",
    ]
    for number, (name, call, expected) in enumerate(examples, 1):
        module = modules.get(name, "main")
        lines += [
            "",
            f"def test_example_{number}():",
            f"    from {module} import {name}",
            "",
            f"    assert {call} == {expected}",
            "",
        ]
    return "\n".join(lines)
