"""Names that a generated file uses but never defines. Small models often forget an import; where only one import can
be meant, the controller adds it, and the rest is reported with its line so that the model can fix it."""

import ast
import builtins
import importlib
import sys

# well-known names that are used bare and come from one standard module
WELL_KNOWN = {
    name: module
    for module, names in {
        "collections": "Counter OrderedDict defaultdict deque namedtuple",
        "dataclasses": "asdict dataclass field",
        "datetime": "datetime timedelta timezone",
        "enum": "Enum IntEnum",
        "functools": "lru_cache partial reduce wraps",
        "itertools": "combinations permutations product zip_longest",
        "pathlib": "Path",
        "typing": "Any Callable Dict Iterable List Optional Set Tuple Union",
        "zoneinfo": "ZoneInfo",
    }.items()
    for name in names.split()
}
_IMPLICIT = {*dir(builtins), "__file__", "__name__", "__doc__", "__package__", "__spec__", "__builtins__",
             "__module__", "__qualname__", "__class__", "__annotations__", "__path__", "__cached__"}  # fmt: skip


def _names_bound_by(node: ast.AST):
    """The names a node other than a plain name binds; None for ``import *``, after which nothing can be told."""
    if isinstance(node, ast.Import | ast.ImportFrom):
        if any(a.name == "*" for a in node.names):
            return None
        return {(a.asname or a.name).split(".")[0] for a in node.names}
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return {node.name}
    if isinstance(node, ast.arg):
        return {node.arg}
    if isinstance(node, ast.ExceptHandler | ast.MatchAs | ast.MatchStar) and node.name:
        return {node.name}
    if isinstance(node, ast.MatchMapping) and node.rest:
        return {node.rest}
    if isinstance(node, ast.Global | ast.Nonlocal):
        return set(node.names)
    if type(node).__name__ in ("TypeVar", "ParamSpec", "TypeVarTuple"):
        return {node.name}
    return set()


def undefined_names(source: str) -> dict[str, int]:
    """name -> first line of use. Scopes are ignored (a name bound anywhere counts), so there are no false alarms."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return {}
    bound, used = set(), {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                used[node.id] = min(node.lineno, used.get(node.id, node.lineno))
            else:
                bound.add(node.id)
            continue
        names = _names_bound_by(node)
        if names is None:
            return {}
        bound |= names
    return {name: line for name, line in sorted(used.items(), key=lambda i: i[1]) if name not in bound | _IMPLICIT}


def _exports(module: str, name: str) -> bool:
    if module.split(".")[0] not in sys.stdlib_module_names or module in (
        "antigravity",
        "this",
    ):
        return False  # third-party code is never imported into the agent
    try:
        return hasattr(importlib.import_module(module), name)
    except (ImportError, ValueError):
        return False


def _import_for(name: str, tree: ast.Module, local: dict[str, str]) -> str | None:
    if name in local:  # defined by exactly one file of the project
        return f"from {local[name]} import {name}"
    for node in tree.body:  # "from datetime import datetime" and then a bare timedelta
        if isinstance(node, ast.ImportFrom) and node.module and not node.level and _exports(node.module, name):
            return f"from {node.module} import {name}"
    if name in WELL_KNOWN:
        return f"from {WELL_KNOWN[name]} import {name}"
    attribute = any(
        isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == name for n in ast.walk(tree)
    )
    if attribute and name in sys.stdlib_module_names and name not in ("antigravity", "this"):
        return f"import {name}"
    return None


def add_imports(source: str, local: dict[str, str] | None = None) -> tuple[str, list[str]]:
    """``local`` maps a name to the project module that defines it."""
    missing = undefined_names(source)
    if not missing:
        return source, []
    tree = ast.parse(source)
    added = list(dict.fromkeys(filter(None, (_import_for(n, tree, local or {}) for n in missing))))
    if not added:
        return source, []
    after = 0  # behind the docstring and the imports at the top
    for number, node in enumerate(tree.body):
        docstring = number == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        if not (docstring or isinstance(node, ast.Import | ast.ImportFrom)):
            break
        after = node.end_lineno
    lines = source.splitlines(keepends=True)
    if after and not lines[after - 1].endswith("\n"):
        lines[after - 1] += "\n"
    lines[after:after] = [f"{statement}\n" for statement in added]
    return "".join(lines), added


def local_definitions(files: dict[str, str]) -> dict[str, str]:
    """name -> module, for the top-level functions and classes that exactly one file defines."""
    found: dict[str, set[str]] = {}
    for path, source in files.items():
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError):
            continue
        module = path.removesuffix(".py").removeprefix("src/").replace("/", ".")
        for node in tree.body:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                found.setdefault(node.name, set()).add(module)
    return {name: modules.pop() for name, modules in found.items() if len(modules) == 1}
