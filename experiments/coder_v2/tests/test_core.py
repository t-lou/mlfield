"""Safety and bookkeeping, without a model."""

import os
import sys

import pytest
from experiments.coder_v2 import tasks
from experiments.coder_v2.permissions import (
    PermissionDenied,
    Runner,
    check_model_command,
)
from experiments.coder_v2.workspace import Workspace, WorkspaceError, redact


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "root").mkdir()
    (tmp_path / "root" / "a.py").write_text("x = 1\n")
    (tmp_path / "root" / ".env").write_text("TOKEN=1\n")
    (tmp_path / "outside.txt").write_text("private\n")
    return Workspace(tmp_path / "root", tmp_path / "journal")


@pytest.mark.parametrize(
    "path",
    ["../outside.txt", "/etc/passwd", "a/../../outside.txt", ".env", ".git/config"],
)
def test_path_traversal_and_secrets_are_refused(ws, path):
    with pytest.raises(WorkspaceError):
        ws.read(path)
    with pytest.raises(WorkspaceError):
        ws.write(path, "x", overwrite=True)


def test_symlink_escape_is_refused(ws, tmp_path):
    os.symlink(tmp_path / "outside.txt", ws.root / "link.txt")
    with pytest.raises(WorkspaceError):
        ws.read("link.txt")


def test_unauthorized_modifications_are_refused(ws):
    with pytest.raises(WorkspaceError):
        ws.write("a.py", "y")  # exists, overwrite not requested
    ws.protected.add("a.py")
    with pytest.raises(WorkspaceError):
        ws.write("a.py", "y", overwrite=True)


def test_stale_and_ambiguous_patches_are_refused(ws):
    with pytest.raises(WorkspaceError):
        ws.patch("a.py", "x = 2", "x = 3", 1, None)
    with pytest.raises(WorkspaceError):
        ws.patch("a.py", "x = 1", "x = 3", 2, None)
    with pytest.raises(WorkspaceError):
        ws.patch("a.py", "x = 1", "x = 3", 1, "0" * 64)


def test_rollback_keeps_changes_made_by_others(ws):
    ws.write("a.py", "x = 2\n", overwrite=True)
    (ws.root / "a.py").write_text("x = 99  # edited by the user\n")
    with pytest.raises(WorkspaceError):
        ws.rollback("all")
    assert "99" in (ws.root / "a.py").read_text()


@pytest.mark.parametrize("argv", [
    ["rm", "-rf", "."], ["git", "push"], ["pip", "install", "x"], ["python", "-c", "print(1)"], ["bash", "x.sh"],
    ["python", "-m", "pip", "install", "x"], ["python", "../x.py"], ["python", "/etc/x.py"],
    ["python", "-m", "pytest", "--rootdir=/"],
])  # fmt: skip
def test_dangerous_commands_are_rejected(ws, argv):
    with pytest.raises(PermissionDenied):
        check_model_command(argv, ws.root)


def test_local_program_is_allowed(ws):
    check_model_command(["python", "a.py"], ws.root)
    check_model_command([sys.executable, "-m", "pytest", "-q"], ws.root)


def test_timeout_kills_the_whole_process_group(ws, tmp_path):
    (ws.root / "slow.py").write_text(
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(3); open(\"late\", \"w\")'])\n"
        "time.sleep(30)\n"
    )
    runner = Runner(ws.root, tmp_path / "logs", allow_unsandboxed=True)
    done = runner.run(["python", "slow.py"], ".", 1.0, "t")
    assert done["timed_out"] and done["seconds"] < 10
    import time

    time.sleep(3)
    assert not (ws.root / "late").exists()


def test_secrets_of_the_environment_are_not_passed_on(ws, tmp_path, monkeypatch):
    monkeypatch.setenv("MY_API_KEY", "sk-abcdefghijklmnopqrstuvwxyz")
    (ws.root / "env.py").write_text("import os\nprint(os.environ.get('MY_API_KEY'))\n")
    done = Runner(ws.root, tmp_path / "logs", allow_unsandboxed=True).run(["python", "env.py"], ".", 20, "e")
    assert done["stdout"].strip() == "None"
    assert "sk-abc" not in redact("api_key = sk-abcdefghijklmnopqrstuvwxyz")


def test_without_a_sandbox_execution_needs_consent(ws, tmp_path):
    runner = Runner(ws.root, tmp_path / "logs", allow_unsandboxed=False)
    if runner.sandbox != "none":
        pytest.skip("this machine has a sandbox")
    with pytest.raises(PermissionDenied):
        runner.run(["python", "a.py"], ".", 5, "n")


def test_task_dependencies_and_limits():
    manager = tasks.TaskManager([], max_depth=3, max_subtasks=3)
    root = manager.create("root", "create")
    manager.update(root.id, tasks.RUNNING)
    first = manager.create("first", "create", parent=root.id)
    second = manager.create("second", "create", parent=root.id, dependencies=[first.id])
    assert manager.get(second.id).status == tasks.PENDING
    with pytest.raises(tasks.TaskError):
        manager.add_dependency(first.id, second.id)  # cycle
    with pytest.raises(tasks.TaskError):
        manager.create("first", "create", parent=root.id)  # duplicate
    with pytest.raises(tasks.TaskError):
        manager.update(first.id, tasks.COMPLETED)  # not running, no evidence
    manager.update(first.id, tasks.RUNNING)
    manager.update(first.id, tasks.COMPLETED, evidence=[{"id": "x", "ok": True}])
    assert manager.get(second.id).status == tasks.READY
    with pytest.raises(tasks.TaskError):
        manager.update(root.id, tasks.COMPLETED, evidence=[{"id": "x", "ok": True}])  # a child is open
    nested = manager.create("nested", "create", parent=second.id)
    with pytest.raises(tasks.TaskError):
        manager.create("too deep", "create", parent=nested.id)
