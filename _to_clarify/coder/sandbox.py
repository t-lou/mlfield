"""Run generated pytest files against a generated module in isolation, and read the result from the JUnit report.

Why not ``pytest tests/`` in the workspace and trust the exit code:

* the workspace usually lies inside a bigger repository: its ``pytest.ini`` / ``pyproject.toml`` (``addopts``,
  coverage thresholds, ``-W error``), its ``conftest.py`` files, ``PYTEST_ADDOPTS`` and every installed plugin
  (random ordering, timeouts, coverage) would decide whether generated tests "fail". Here pytest gets its own
  ``pytest.ini`` in a fresh temporary directory, no plugin auto-loading and no ``PYTEST_ADDOPTS``;
* a run is judged by what was executed (JUnit XML: how many tests passed, failed, errored), not by the exit code
  alone, and an infinite loop or ``input()`` in generated code ends with a timeout instead of a hung session;
* every candidate module runs in its own directory, so several candidates can be compared against the same tests.
"""

import contextlib
import os
import signal
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

MAX_OUTPUT_CHARS = 20000
_INI = "[pytest]\ntestpaths = tests\naddopts = -p no:cacheprovider -q --tb=short\n"


@dataclass
class TestOutcome:
    __test__ = False  # not a pytest class

    passed: set[str] = field(default_factory=set)  # "file.py::test_name[param]"
    failed: dict[str, str] = field(default_factory=dict)  # test id -> assertion message / traceback excerpt
    errors: list[str] = field(default_factory=list)  # collection errors, import errors, crashes
    skipped: int = 0
    timed_out: bool = False
    returncode: int = 0
    output: str = ""

    @property
    def collected(self) -> int:
        return len(self.passed) + len(self.failed)

    @property
    def all_passed(self) -> bool:
        """Something ran, everything that ran passed, nothing errored or timed out."""
        return self.collected > 0 and not self.failed and not self.errors and not self.timed_out

    @property
    def summary(self) -> str:
        if self.timed_out:
            return "timed out"
        bits = [f"{len(self.passed)} passed", f"{len(self.failed)} failed"]
        if self.errors:
            bits.append(f"{len(self.errors)} errors")
        return ", ".join(bits)


def _parse_junit(path: Path) -> TestOutcome:
    outcome = TestOutcome()
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError):
        return outcome
    for case in root.iter("testcase"):
        parts = [x for x in (case.get("classname") or "").split(".") if x]
        parts = parts[1:] if parts[:1] == ["tests"] else parts  # junit names the module "tests.test_a[.Class]"
        test_id = f"{parts[0]}.py::{'.'.join([*parts[1:], case.get('name') or ''])}" if parts else case.get("name", "")
        failure = case.find("failure")
        error = case.find("error")
        if failure is not None:
            outcome.failed[test_id] = (failure.get("message") or "") + "\n" + (failure.text or "")
        elif error is not None:
            outcome.errors.append(f"{test_id}: {(error.get('message') or '')}\n{error.text or ''}".strip())
        elif case.find("skipped") is not None:
            outcome.skipped += 1
        else:
            outcome.passed.add(test_id)
    return outcome


def run_pytest(module_code: str, tests: dict[str, str], timeout: float = 30.0) -> TestOutcome:
    """Run ``tests`` (file name -> source) against ``module_code`` (importable as ``module``) in a fresh directory."""
    with tempfile.TemporaryDirectory(prefix="coder_run_") as tmp:
        root = Path(tmp)
        (root / "module.py").write_text(module_code)
        (root / "tests").mkdir()
        for name, source in tests.items():
            (root / "tests" / name).write_text(source)
        (root / "pytest.ini").write_text(_INI)
        env = {k: v for k, v in os.environ.items() if k not in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS")}
        env.update(
            PYTHONDONTWRITEBYTECODE="1",  # module.py is rewritten between runs, possibly within the same second
            PYTHONPATH=str(root),
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        )
        command = [sys.executable, "-m", "pytest", "-c", "pytest.ini", "--rootdir", ".", "--junitxml", "report.xml"]
        process = subprocess.Popen(  # noqa: S603
            command,
            cwd=root,
            env=env,
            stdin=subprocess.DEVNULL,  # generated code that calls input() fails instead of waiting for a keyboard
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        timed_out = False
        try:
            output, _ = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            output, _ = process.communicate()
        outcome = _parse_junit(root / "report.xml")
        outcome.timed_out = timed_out
        outcome.returncode = process.returncode
        outcome.output = (output or "")[-MAX_OUTPUT_CHARS:]
        if not outcome.collected and not outcome.errors and not timed_out:
            # collection failed before any test (syntax error, import error): the output says why
            outcome.errors.append(outcome.output[-2000:] or f"pytest exited with {process.returncode}, nothing ran")
        return outcome
