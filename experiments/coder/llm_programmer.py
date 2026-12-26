"""The coder's view of the local model (``components/llm``) and the text checks of the pipeline in ``agent.py``.

``ModelConfig.model_name`` is ``"auto"``, a key of ``MODEL_CATALOG`` or a path to a ``.gguf`` file.

See what the machine can run before loading anything (from the repository root):
    python -m experiments.coder.agent --hardware [--n-ctx 8192]
"""

import ast
from collections import Counter
from pathlib import Path

from components.llm.backend import LlamaCppBackend as _SharedBackend
from components.llm.backend import ModelConfig
from components.llm.catalog import CODER_CATALOG as MODEL_CATALOG
from components.llm.catalog import hardware_report
from components.llm.hardware import detect_hardware
from components.llm.text import extract_code

SYSTEM_PROMPT = (
    "You are a careful Python programmer. Answer with exactly one ```python code block and no text before or after it."
)

__all__ = [
    "MODEL_CATALOG",
    "SYSTEM_PROMPT",
    "LlamaCppBackend",
    "ModelConfig",
    "defined_names",
    "detect_hardware",
    "extract_code",
    "find_test_issues",
    "hardware_report",
    "imported_names",
    "salvage_python",
]


class LlamaCppBackend(_SharedBackend):
    """The shared backend with the coder's catalog and system prompt."""

    def __init__(self, model_config: ModelConfig):
        super().__init__(
            model_config,
            catalog=MODEL_CATALOG,
            system_prompt=SYSTEM_PROMPT,
            # models downloaded while the coder was run from its own folder stay usable
            extra_model_dirs=(Path(__file__).parent / "models",),
        )


def salvage_python(code: str) -> str:
    """Drop trailing lines until the code parses (answer cut off by max_tokens)."""
    lines = code.splitlines()
    while lines:
        src = "\n".join(lines) + "\n"
        try:
            ast.parse(src)
            return src
        except SyntaxError:
            lines.pop()
    return ""


MAX_TESTS = 12


def find_test_issues(code: str, max_tests: int = MAX_TESTS) -> list[str]:
    """Deterministic quality gate for a generated pytest file. Empty list = acceptable."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax error: {e.msg} (line {e.lineno})"]
    issues = []
    tests = [
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) and n.name.startswith("test")
    ]
    if not tests:
        issues.append("no test functions")
    if len(tests) > max_tests:
        issues.append(f"{len(tests)} test functions, write at most {max_tests}")
    names = Counter(t.name for t in tests)
    issues += [f"test function '{n}' is defined {c} times" for n, c in names.items() if c > 1]
    if not imported_names(code):
        issues.append("no `from module import ...` of the tested names")

    bad_monkeypatch_context = any(
        isinstance(node, ast.With | ast.AsyncWith)
        and any(
            isinstance(item.context_expr, ast.Call)
            and isinstance(item.context_expr.func, ast.Attribute)
            and item.context_expr.func.attr == "MonkeyPatch"
            and isinstance(item.context_expr.func.value, ast.Name)
            and item.context_expr.func.value.id == "pytest"
            for item in node.items
        )
        for node in ast.walk(tree)
    )
    if bad_monkeypatch_context:
        issues.append("pytest.MonkeyPatch() is not a context manager; use pytest.MonkeyPatch.context() or the fixture")

    api_names = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "module"
        for alias in node.names
        if alias.name != "*"
    }
    no_api_call = [
        test.name
        for test in tests
        if not any(
            isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in api_names
            for node in ast.walk(test)
        )
    ]
    if no_api_call:
        issues.append(f"tests that do not call an imported module API: {', '.join(no_api_call)}")

    def has_check(fn) -> bool:
        return any(
            isinstance(n, ast.Assert) or (isinstance(n, ast.Attribute) and n.attr in ("raises", "warns"))
            for n in ast.walk(fn)
        )

    no_assert = [t.name for t in tests if not has_check(t)]
    if no_assert:
        issues.append(f"tests without any assert: {', '.join(no_assert)}")
    lines = [ln.strip() for ln in code.splitlines() if len(ln.strip()) > 15]
    if lines:
        line, count = Counter(lines).most_common(1)[0]
        if count >= 4:
            issues.append(f"the line '{line[:50]}' is repeated {count} times - do not repeat yourself")
    return issues


def imported_names(tests_src: str, module: str = "module") -> set[str]:
    """Names the tests import with `from module import ...`."""
    try:
        tree = ast.parse(tests_src)
    except SyntaxError:
        return set()
    return {
        a.name
        for n in ast.walk(tree)
        if isinstance(n, ast.ImportFrom) and n.module == module
        for a in n.names
        if a.name != "*"
    }


def defined_names(code: str) -> set[str] | None:
    """Top-level names a module defines, or None if it does not parse."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    names: set[str] = set()
    for n in tree.body:
        if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.add(n.name)
        elif isinstance(n, ast.Assign | ast.AnnAssign):
            for t in n.targets if isinstance(n, ast.Assign) else [n.target]:
                names.update(x.id for x in ast.walk(t) if isinstance(x, ast.Name))
        elif isinstance(n, ast.Import | ast.ImportFrom):
            names.update((a.asname or a.name).split(".")[0] for a in n.names)
    return names
