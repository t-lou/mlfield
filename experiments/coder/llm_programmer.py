"""The coder's view of the local model (``components/llm``) and the text checks of the pipeline in ``agent.py``.

``ModelConfig.model_name`` is ``"auto"``, a key of ``MODEL_CATALOG`` or a path to a ``.gguf`` file.

See what the machine can run before loading anything (from the repository root):
    python -m experiments.coder.agent --hardware [--n-ctx 8192]
"""

import ast
import re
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


def stubs_only(code: str) -> str:
    """Imports, signatures and docstrings of ``code``. Small models answer "list the stubs" with a whole
    implementation, and the tests and candidates would then copy its behaviour, mistakes included."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""

    def stub(node):
        if isinstance(node, ast.ClassDef):
            node.body = [stub(n) for n in node.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)] or [
                ast.Expr(ast.Constant(...))
            ]
        else:
            doc = ast.get_docstring(node)
            node.body = [*([ast.Expr(ast.Constant(doc))] if doc else []), ast.Expr(ast.Constant(...))]
        return node

    kept = []
    for node in tree.body:
        if isinstance(node, ast.Import | ast.ImportFrom):
            kept.append(node)
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            kept.append(stub(node))
    if all(isinstance(node, ast.Import | ast.ImportFrom) for node in kept):
        return ""
    return ast.unparse(ast.Module(body=kept, type_ignores=[])) + "\n"


def add_missing_import(tests: str, api_names: set[str]) -> str:
    """Small models often drop ``from module import ...`` from a rewritten test file, or paste their own copy of the
    function there instead. Both have one right answer, so fix it here rather than spend another model call."""
    try:
        tree = ast.parse(tests)
    except SyntaxError:
        return tests
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)} & api_names
    missing = sorted(used - imported_names(tests))
    if not missing:
        return tests
    lines = tests.splitlines()
    copies = [n for n in tree.body if isinstance(n, ast.FunctionDef | ast.ClassDef) and n.name in api_names]
    for node in reversed(copies):
        del lines[min([node.lineno, *(d.lineno for d in node.decorator_list)]) - 1 : node.end_lineno]
    return "\n".join([f"from module import {', '.join(missing)}", *lines]) + "\n"


MAX_TESTS = 12


def _structure_issues(code: str, tests: list, max_tests: int) -> list[str]:
    issues = []
    if not tests:
        issues.append("no test functions")
    if len(tests) > max_tests:
        issues.append(f"{len(tests)} test functions, write at most {max_tests}")
    names = Counter(t.name for t in tests)
    issues += [f"test function '{n}' is defined {c} times" for n, c in names.items() if c > 1]
    if not imported_names(code):
        issues.append("no `from module import ...` of the tested names")
    return issues


def _patching_issues(tree: ast.AST) -> list[str]:
    issues = []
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

    patches_builtin_clock = any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "setattr"
        and len(node.args) >= 2
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id in ("datetime", "date")
        and isinstance(node.args[1], ast.Constant)
        for node in ast.walk(tree)
    )
    # the same mistake written as a string: setattr("datetime.datetime.now", ...)
    patches_builtin_clock = patches_builtin_clock or any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in ("setattr", "patch")
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and str(node.args[0].value).startswith(("datetime.datetime.", "datetime.date."))
        for node in ast.walk(tree)
    )
    if patches_builtin_clock:
        issues.append(
            "attributes of the built-in datetime/date types cannot be patched; do not patch the clock, "
            "compute the expected date with datetime.now() in the test"
        )
    return issues


def _date_format_issues(tree: ast.AST) -> list[str]:
    issues = []
    formatting = {
        id(arg)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in ("strftime", "strptime")
        for arg in node.args
    }
    if any(
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in formatting
        and re.search(r"%[dmYBbA]", node.value)
        for node in ast.walk(tree)
    ):
        issues.append("a date format such as '%d' is compared as text; it only means a date inside strftime()")
    return issues


def _test_body_issues(tree: ast.AST, tests: list) -> list[str]:
    """Tests that call nothing of the module, or check nothing."""
    issues = []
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
    return issues


def _repetition_issues(code: str, tests: list) -> list[str]:
    issues = []
    # counted per test: tests of one function naturally share their first line (`result = f(...)`)
    source = code.splitlines()
    for test in tests:
        body = source[test.lineno - 1 : test.end_lineno]
        lines = [ln.strip() for ln in body if len(ln.strip()) > 15]
        if lines:
            line, count = Counter(lines).most_common(1)[0]
            if count >= 4:
                issues.append(f"{test.name}: the line '{line[:50]}' is repeated {count} times - do not repeat yourself")
    return issues


def find_test_issues(code: str, max_tests: int = MAX_TESTS) -> list[str]:
    """Deterministic quality gate for a generated pytest file. Empty list = acceptable."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax error: {e.msg} (line {e.lineno})"]
    tests = [
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) and n.name.startswith("test")
    ]
    return [
        *_structure_issues(code, tests, max_tests),
        *_patching_issues(tree),
        *_date_format_issues(tree),
        *_test_body_issues(tree, tests),
        *_repetition_issues(code, tests),
    ]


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
