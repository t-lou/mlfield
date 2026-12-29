"""Which commands may run, and how they are confined."""

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

try:
    import resource
except ImportError:  # Windows
    resource = None

OUTPUT_LIMIT = 20_000  # characters of stdout / stderr kept in a result (the log file keeps everything)
_PYTHON_NAMES = ("python", "python3")
_MODEL_MODULES = ("pytest", "unittest", "py_compile")
_SECRET_HOMES = (".ssh", ".aws", ".gnupg", ".config", ".netrc")


class PermissionDenied(Exception):
    pass


def interpreter(argv: list[str]) -> list[str]:
    """``python`` and ``pytest`` mean the ones of the running agent."""
    if argv and argv[0] in _PYTHON_NAMES:
        return [sys.executable, *argv[1:]]
    if argv and argv[0] == "pytest":
        return [sys.executable, "-m", "pytest", *argv[1:]]
    return list(argv)


def _check_python_arguments(rest: list[str], root: Path) -> None:
    """The interpreter may only run a file or a module of the project, or an allowed module."""
    if not rest:
        raise PermissionDenied("an interactive interpreter is not allowed")
    if rest[0] == "-m":
        name = rest[1] if len(rest) > 1 else ""
        local = (root / f"{name.replace('.', '/')}.py").is_file() or (root / name.replace(".", "/")).is_dir()
        if name not in _MODEL_MODULES and not local:
            raise PermissionDenied(f"python -m {name} is not allowed")
    elif rest[0].startswith("-"):
        raise PermissionDenied(f"python option {rest[0]} is not allowed; run a file of the project")
    elif not (root / rest[0]).is_file():
        raise PermissionDenied(f"{rest[0]} is not a file of the project")


def check_model_command(argv: list[str], root: Path) -> None:
    """Rules for commands the *model* proposes. Commands typed by the user are authorized by the user."""
    if not argv or not all(isinstance(a, str) for a in argv):
        raise PermissionDenied("argv must be a non-empty list of strings")
    if argv[0] not in (*_PYTHON_NAMES, "pytest", sys.executable):
        raise PermissionDenied(f"'{argv[0]}' is not allowed; only python and pytest can be run")
    rest = argv[1:]
    if argv[0] != "pytest":
        _check_python_arguments(rest, root)
    for argument in rest:
        value = argument.split("=", 1)[-1]
        outside = os.path.isabs(value) and not Path(value).resolve().is_relative_to(root.resolve())
        if outside or ".." in Path(value).parts:
            raise PermissionDenied(f"argument points outside the workspace: {argument}")


class Runner:
    """Runs argument arrays (never a shell) with a timeout, resource limits, a clean environment and, where the
    system offers it, an OS sandbox without network access that can only write to the workspace and a temp dir."""

    def __init__(self, root: Path, logs: Path, allow_unsandboxed: bool = False):
        self.root = root.resolve()
        self.logs = logs
        self.allow_unsandboxed = allow_unsandboxed
        self._sandbox: str | None = None

    @property
    def sandbox(self) -> str:
        """'sandbox-exec' (macOS), 'bwrap' (Linux) or 'none'; probed once because it may be unusable."""
        if self._sandbox is None:
            self._sandbox = "none"
            for name in ("sandbox-exec", "bwrap"):
                if shutil.which(name):
                    with tempfile.TemporaryDirectory() as temp:
                        probe = self._wrap(name, [sys.executable, "-c", "pass"], self.root, Path(temp))
                        if subprocess.run(probe, capture_output=True, timeout=20, check=False).returncode == 0:
                            self._sandbox = name
                            break
        return self._sandbox

    def _wrap(self, kind: str, argv: list[str], cwd: Path, temp: Path) -> list[str]:
        temp = temp.resolve()
        if kind == "sandbox-exec":
            home = Path.home().resolve()
            hidden = " ".join(f'(subpath "{home / name}")' for name in _SECRET_HOMES)
            profile = (
                "(version 1)(allow default)(deny network*)(deny file-write*)"
                f'(allow file-write* (subpath "{self.root}") (subpath "{temp}") (literal "/dev/null"))'
                f"(deny file-read* {hidden})"
            )
            return ["sandbox-exec", "-p", profile, *argv]
        if kind == "bwrap":
            hide = [a for n in _SECRET_HOMES if (Path.home() / n).is_dir() for a in ("--tmpfs", str(Path.home() / n))]
            return [
                "bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", *hide,
                "--bind", str(temp), str(temp), "--bind", str(self.root), str(self.root),
                "--unshare-net", "--unshare-pid", "--die-with-parent", "--chdir", str(cwd), *argv,
            ]  # fmt: skip
        return argv

    def run(
        self,
        argv: list[str],
        cwd: str = ".",
        timeout: float = 30.0,
        label: str = "command",
    ) -> dict:
        folder = (self.root / cwd).resolve()
        if folder != self.root and self.root not in folder.parents:
            raise PermissionDenied(f"working directory is outside the workspace: {cwd}")
        if self.sandbox == "none" and not self.allow_unsandboxed:
            raise PermissionDenied(
                "no OS sandbox is available (macOS: sandbox-exec, Linux: install bubblewrap). "
                "Pass --allow-unsandboxed to run code anyway."
            )
        self.logs.mkdir(parents=True, exist_ok=True)
        number = len(list(self.logs.glob("*.log"))) + 1
        log = self.logs / f"{number:03d}-{label}.log"
        with tempfile.TemporaryDirectory() as temp:
            environment = {
                "PATH": os.pathsep.join([str(Path(sys.executable).parent), "/usr/bin", "/bin"]),
                "HOME": temp,
                "TMPDIR": temp,
                "LANG": "C.UTF-8",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPATH": os.pathsep.join([str(self.root), str(self.root / "src")]),
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            }

            def limits():  # in the child
                resource.setrlimit(resource.RLIMIT_CPU, (int(timeout) + 5, int(timeout) + 10))
                resource.setrlimit(resource.RLIMIT_FSIZE, (50_000_000, 50_000_000))
                resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

            command = self._wrap(self.sandbox, interpreter(argv), folder, Path(temp))
            timed_out = False
            out_path, err_path = Path(temp) / "stdout", Path(temp) / "stderr"
            with out_path.open("wb") as out, err_path.open("wb") as err:
                started = time.monotonic()
                try:
                    process = subprocess.Popen(
                        command,
                        cwd=folder,
                        env=environment,
                        stdin=subprocess.DEVNULL,
                        stdout=out,
                        stderr=err,
                        start_new_session=True,
                        preexec_fn=limits if resource else None,  # one thread, rlimits
                    )
                except OSError as error:
                    raise PermissionDenied(f"cannot start {argv[0]}: {error}") from error
                try:
                    code = process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    timed_out, code = True, -9
                finally:
                    try:  # the whole group: children of the command must not survive it
                        os.killpg(process.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError, AttributeError):
                        process.kill()
                    process.wait()
            stdout = out_path.read_bytes().decode("utf-8", errors="replace")
            stderr = err_path.read_bytes().decode("utf-8", errors="replace")
        log.write_text(
            f"$ {' '.join(argv)}\nexit {code}  timeout {timed_out}\n--- stdout\n{stdout}\n--- stderr\n{stderr}"
        )
        return {
            "argv": list(argv),
            "exit_code": code,
            "stdout": clip(stdout, OUTPUT_LIMIT),
            "stderr": clip(stderr, OUTPUT_LIMIT),
            "timed_out": timed_out,
            "seconds": round(time.monotonic() - started, 2),
            "log": log.name,
            "sandbox": self.sandbox,
        }


def clip(text: str, limit: int) -> str:
    """Keep the start and, more of it, the end: errors are at the end."""
    if len(text) <= limit:
        return text
    head = limit // 3
    return f"{text[:head]}\n... [{len(text) - limit} characters omitted] ...\n{text[-(limit - head) :]}"
