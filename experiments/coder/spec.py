"""Tests that come straight from the requirements: the only oracle that does not depend on a small model's guesses.

Requirements often contain examples (``slugify("Hello World") -> "hello-world"``, ``>>> add(1, 2)`` followed by ``3``,
``divide(1, 0) raises ZeroDivisionError``). ``extract_examples`` finds them with a strict grammar (a call of a plain
function with literal arguments and a literal result) and ``examples_to_tests`` turns them into a pytest file. Whatever
does not parse is left to the model; nothing is guessed.
"""

import ast
import re
from dataclasses import dataclass

MAX_EXAMPLES = 20
_CALL = r"(?P<call>[A-Za-z_]\w*\((?:[^()\n]|\([^()\n]*\))*\))"
_ARROW = re.compile(_CALL + r"\s*(?:->|=>|→|==|\breturns?\b|\bgives?\b|\byields?\b|\bis\b)\s*(?P<exp>[^\n]+)")
_RAISES = re.compile(_CALL + r"\s*(?:\braises?\b|\bthrows?\b)\s*`?(?P<exc>[A-Z]\w*(?:Error|Exception))`?")
_DOCTEST = re.compile(r">>>\s*" + _CALL + r"[ \t]*\n(?P<exp>[^\n>][^\n]*)")


@dataclass(frozen=True)
class Example:
    call: str  # normalized source of the call
    function: str
    expected: str | None = None  # source of a literal
    raises: str | None = None  # exception class name


def _literal_call(source: str) -> tuple[str, str] | None:
    """(normalized call, function name) if ``source`` is ``name(literal, ..., key=literal)``."""
    try:
        node = ast.parse(source.strip(), mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        return None
    try:
        for arg in [*node.args, *(k.value for k in node.keywords)]:
            ast.literal_eval(arg)
    except (ValueError, SyntaxError, TypeError):
        return None
    return ast.unparse(node), node.func.id


def _literal(text: str) -> str | None:
    text = text.strip().rstrip(".;,").strip().strip("`").strip()
    for candidate in (text, text.rstrip(".")):
        try:
            value = ast.literal_eval(candidate)
        except (ValueError, SyntaxError):
            continue
        return repr(value)
    return None


def extract_examples(requirements: str) -> list[Example]:
    found: dict[tuple, Example] = {}
    for match in _RAISES.finditer(requirements):
        call = _literal_call(match["call"])
        if call:
            found.setdefault((call[0], "raises", match["exc"]), Example(call[0], call[1], raises=match["exc"]))
    for pattern in (_ARROW, _DOCTEST):
        for match in pattern.finditer(requirements):
            call, expected = _literal_call(match["call"]), _literal(match["exp"])
            if call and expected is not None:
                found.setdefault((call[0], expected), Example(call[0], call[1], expected=expected))
    return list(found.values())[:MAX_EXAMPLES]


def examples_to_tests(examples: list[Example]) -> str:
    """A pytest file with one test per example (imports every function from ``module``); '' without examples."""
    if not examples:
        return ""
    lines = ["import pytest", f"from module import {', '.join(sorted({e.function for e in examples}))}", "", ""]
    for i, example in enumerate(examples, 1):
        lines.append(f"def test_example_{i}_{example.function}():")
        if example.raises:
            lines.append(f"    with pytest.raises({example.raises}):\n        {example.call}")
        else:
            expected = example.expected
            if isinstance(ast.literal_eval(expected), float):
                expected = f"pytest.approx({expected})"
            lines.append(f"    assert {example.call} == {expected}")
        lines += ["", ""]
    return "\n".join(lines).rstrip() + "\n"
