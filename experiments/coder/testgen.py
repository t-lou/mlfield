"""Building blocks of the test stage: one behaviour, one test, each checked before it is used.

A small model that writes a whole test file in one answer makes one mistake somewhere, and rejecting the file loses
the good tests with the bad one. Here the model writes one test at a time. The imports are ours, each test function
is checked on its own, and the accepted ones are put together into one file.
"""

import ast
import re

from experiments.coder.analysis import is_script, reads_files
from experiments.coder.sandbox import run_pytest

MAX_CHECKS = 6
HELPERS_FILE = "helpers.py"

# A date can be written in many ways, and small models test for exactly one of them. This accepts the usual forms.
DATE_HELPER = '''"""Helpers of the generated tests."""

import re
from datetime import datetime
from zoneinfo import ZoneInfo


def mentions_today(text: str, tz: str | None = None) -> bool:
    """True if ``text`` contains today's date (in time zone ``tz``) in one of the usual written forms."""
    now = datetime.now(ZoneInfo(tz)) if tz else datetime.now()
    day = now.day
    ordinal = f"{day}{'th' if 10 <= day % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(day % 10, 'th')}"
    forms = [now.strftime(f) for f in ("%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y", "%m/%d/%Y")]
    for month in (now.strftime("%B"), now.strftime("%b")):
        for number in (str(day), ordinal):
            forms += [f"{number} of {month}", f"{number} {month}", f"{month} {number}", f"{month} the {number}"]
    return any(re.search(rf"(?<![0-9]){re.escape(form)}(?![0-9a-z])", text, re.IGNORECASE) for form in forms)
'''


def date_zone(req: str) -> tuple[bool, str | None]:
    """(the requirement is about today's date, its time zone if it names one)."""
    if not re.search(r"\b(?:date|today)\b", req, re.IGNORECASE):
        return False, None
    zone = re.search(r"\b(CET|CEST|UTC|GMT|(?:Europe|America|Asia|Africa|Australia|Pacific)/[A-Za-z_]+)\b", req)
    name = zone.group(1) if zone else None
    return True, "CET" if name == "CEST" else name


def guidance(req: str, source: str) -> str:
    """Concrete recipes for the properties that small models get wrong."""
    hints = []
    dated, zone = date_zone(req)
    if dated:
        call = f"mentions_today(result, {zone!r})" if zone else "mentions_today(result)"
        hints.append(f"To test the date write `assert {call}` (already imported). Never write a date yourself.")
    if re.search(r"\b(?:random\w*|variations?|vary|varies)\b", req, re.IGNORECASE):
        hints.append(
            "To test variation call the function 30 times with the same input and collect the results in a set: "
            "`assert len(results) > 1`."
        )
    if reads_files(source):
        hints.append(
            "Add `tmp_path` as a test argument and write the input file there with `path.write_text(...)`, starting "
            "from the example input of the requirements. For the failure cases use a missing path or a damaged copy."
        )
    if is_script(source):
        hints.append(
            "Call `code = main([str(path)])` directly (no subprocess) and read the printed text with the `capsys` "
            "argument: `out = capsys.readouterr()`; warnings may be in out.out or out.err. Expect `code == 0` for success "
            "and `code == 1` for a failure."
        )
    hints.append(
        "Assert properties of the result (what it contains, its type, how calls differ), not one complete sentence, "
        "unless the requirement gives the exact output. Do not patch or mock anything."
    )
    return "".join(f"- {hint}\n" for hint in hints)


def parse_checks(answer: str, req: str) -> list[str]:
    """The behaviours to test: the model's list, else the acceptance criteria, else one generic entry."""
    try:
        value = ast.literal_eval(answer.strip())
    except (SyntaxError, ValueError):
        value = None
    checks = [c.strip() for c in value if isinstance(c, str) and c.strip()] if isinstance(value, list) else []
    if not checks:
        checks = re.findall(r"(?im)^[-*\d. ]*AC-?\d+\s*:\s*(.+)$", req)
    return list(dict.fromkeys(checks))[:MAX_CHECKS] or ["the public functions behave as the requirements state"]


def header(req: str, api_names: set[str]) -> str:
    lines = [
        "import random",
        "import re",
        "from datetime import date, datetime, timedelta",
        "from pathlib import Path",
        "from zoneinfo import ZoneInfo",
        "",
        "import pytest",
    ]
    if date_zone(req)[0]:
        lines.append("from helpers import mentions_today")
    if api_names:
        lines.append(f"from module import {', '.join(sorted(api_names))}")
    return "\n".join(lines) + "\n"


def _segment(lines: list[str], node) -> str:
    start = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])
    return "\n".join(lines[start - 1 : node.end_lineno])


def public_names(interface: str) -> set[str]:
    """Functions and classes of the interface (not the modules it imports)."""
    try:
        tree = ast.parse(interface)
    except SyntaxError:
        return set()
    kinds = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
    return {node.name for node in tree.body if isinstance(node, kinds) and not node.name.startswith("_")}


def split_tests(code: str, api_names: set[str]) -> tuple[list[str], dict[str, str], dict[str, str]]:
    """(imports, support code by name, test functions by name) of an answer. The model's imports of ``module`` and
    its copies of the functions under test are dropped."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return [], {}, {}
    lines = code.splitlines()
    imports, support, tests = [], {}, {}
    for node in tree.body:
        if isinstance(node, ast.Import | ast.ImportFrom):
            ours = ("module", "helpers") if api_names else ("helpers",)  # without an interface, keep the model's
            if not (isinstance(node, ast.ImportFrom) and node.module in ours):
                imports.append(ast.unparse(node))
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            if node.name in api_names or node.name == "mentions_today":
                continue
            (tests if node.name.startswith("test") else support)[node.name] = _segment(lines, node)
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            support[ast.unparse(node).split("=")[0].strip()] = _segment(lines, node)
    return imports, support, tests


def assemble(head: str, imports: list[str], support: dict[str, str], tests: dict[str, str]) -> str:
    extra = [line for line in dict.fromkeys(imports) if line not in head.splitlines()]
    top = head + "".join(f"{line}\n" for line in extra)
    return top + "".join(f"\n\n{block}\n" for block in [*support.values(), *tests.values()])


def execution_issues(stub: str, test_file: str, helpers: dict[str, str], timeout: float) -> list[str]:
    """Run one test against the empty interface. It has to run and it has to fail: a test that breaks by itself
    would reject every implementation, and one that passes on an empty function tests nothing."""
    outcome = run_pytest(stub, {**helpers, "test_one.py": test_file}, timeout=timeout)
    if outcome.timed_out:
        return ["the test does not finish"]
    if outcome.errors:
        lines = [ln for ln in "\n".join(outcome.errors).splitlines() if re.search(r"Error|fixture|Mismatch", ln)]
        return [f"the test cannot run: {(lines or outcome.errors)[-1].strip()[:200]}"]
    for message in outcome.failed.values():
        broken = re.search(r"(NameError[^\n]*|[^\n]*immutable type[^\n]*)", message)
        if broken:
            return [f"the test itself is broken: {broken.group(1)[:200]}"]
    if outcome.passed and not outcome.failed and "-> None" not in stub:
        return ["the test passes although the function does nothing, so it tests nothing"]
    return []
