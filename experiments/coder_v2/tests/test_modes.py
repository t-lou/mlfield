"""The three modes end to end with a scripted model on disposable projects."""

import contextlib
import json
from pathlib import Path

import pytest
from experiments.coder_v2 import reporting
from experiments.coder_v2.tests.fake import FakeModel, action, block, fix
from experiments.coder_v2.workspace import WorkspaceError

CALC = "def add(a, b):\n    return a + b\n"
BROKEN = "def mean(values):\n    return sum(values) / len(values)\n\n\nprint(mean([]))\n"
TEST_MEAN = "from stats import mean\n\n\ndef test_empty():\n    assert mean([]) == 0\n"
STATS = "def mean(values):\n    return sum(values) / len(values)\n"
STATS_FIX = fix(
    "    return sum(values) / len(values)",
    "    return sum(values) / len(values) if values else 0",
)


def test_create_single_file_with_independent_evidence(start, tmp_path):
    model = FakeModel(plan=["calc.py"], files={"calc.py": CALC})
    result = start(
        model,
        "create",
        requirement="Write add(a, b). Example: add(2, 3) -> 5",
        target=str(tmp_path / "out"),
    )
    assert result["status"] == "SUCCESS", result
    assert (tmp_path / "out" / "calc.py").read_text().startswith("def add")
    assert {r["id"] for r in result["verification"]} >= {"files", "syntax", "examples"}
    report = Path(result["report"]).read_text()
    assert "Final status" in report and "Rollback" in report
    assert json.loads((Path(result["report"]).parent / "result.json").read_text())["status"] == "SUCCESS"


def test_create_multiple_files_uses_subtasks_in_order(start, tmp_path, config):
    files = {
        "maths.py": CALC,
        "main.py": "from maths import add\n\nif __name__ == '__main__':\n    print(add(2, 3))\n",
    }
    config.checks = [{"argv": ["python", "main.py"], "stdout_contains": "5"}]
    model = FakeModel(plan=["maths.py", "main.py"], files=files)
    result = start(
        model,
        "create",
        requirement="Print the sum of two and three using a module",
        target=str(tmp_path / "o"),
    )
    assert result["status"] == "SUCCESS", result
    assert result["complexity"] != "SIMPLE" or len(result["changed_files"]) == 2
    _, state = reporting.load(config.state_dir, result["task_id"])
    subtasks = [t for t in state["tasks"] if t["parent"]]
    assert [t["status"] for t in subtasks] == ["COMPLETED", "COMPLETED"]
    assert subtasks[1]["dependencies"] == [subtasks[0]["id"]]
    assert "def add(a, b):" in next(p for p in model.prompts if "complete file `main.py`" in p)  # interfaces passed on


def test_create_fixes_failing_code(start, tmp_path):
    model = FakeModel(
        plan=["calc.py"],
        files={"calc.py": "def add(a, b):\n    return a - b\n"},
        contents=[block("def add(a, b):\n    return a + b\n")],
    )
    result = start(
        model,
        "create",
        requirement="Write add(a, b). Example: add(2, 3) -> 5",
        target=str(tmp_path / "o"),
    )
    assert result["status"] == "SUCCESS", result
    assert result["counters"]["patches"] == 1


def test_false_success_is_prevented(start, tmp_path):
    model = FakeModel(plan=["calc.py"], files={"calc.py": "def add(a, b):\n    return 0\n"},
                      actions=[action("finish", summary="all tests pass!")] * 5)  # fmt: skip
    result = start(
        model,
        "create",
        requirement="Write add(a, b). Example: add(2, 3) -> 5",
        target=str(tmp_path / "o"),
    )
    assert result["status"] in ("FAILED", "PARTIAL"), result
    assert any(r["id"] == "examples" and not r["ok"] for r in result["verification"])


def test_model_written_tests_alone_give_only_partial(start, tmp_path):
    tests = "from calc import add\n\n\ndef test_add():\n    assert add(1, 1) == 2\n"
    model = FakeModel(plan=["calc.py"], files={"calc.py": CALC}, tests=tests)
    result = start(
        model,
        "create",
        requirement="Write a function that adds two numbers",
        target=str(tmp_path / "o"),
    )
    assert result["status"] == "PARTIAL" and "unverified" in result["reason"]


def test_a_wrong_model_written_test_does_not_fail_the_run(start, tmp_path):
    wrong = "from calc import add\n\n\ndef test_add():\n    assert add(1, 1) == 3\n"
    model = FakeModel(plan=["calc.py"], files={"calc.py": CALC}, tests=wrong,
                      actions=[action("apply_patch", path="calc.py")],
                      contents=[block(fix("return a + b", "return 3"), "")])  # fmt: skip
    result = start(
        model,
        "create",
        requirement="Write a function that adds two numbers",
        target=str(tmp_path / "o"),
    )
    assert result["status"] == "PARTIAL", result
    assert (tmp_path / "o" / "calc.py").read_text() == CALC  # the code was not bent to the wrong test
    assert any("test is wrong" in u for u in result["uncertainties"])
    assert any(r["id"] == "generated_tests" and not r["ok"] for r in result["verification"])


def test_a_crash_found_by_a_model_written_test_is_fixed(start, tmp_path):
    crashing = "def mean(values):\n    return sum(values) / len(values)\n"
    tests = "from calc import mean\n\n\ndef test_empty():\n    assert mean([]) == 0\n"
    model = FakeModel(plan=["calc.py"], files={"calc.py": crashing}, tests=tests,
                      actions=[action("apply_patch", path="calc.py")], contents=[block(STATS_FIX, "")])  # fmt: skip
    result = start(
        model,
        "create",
        requirement="Write mean(values), zero for no values",
        target=str(tmp_path / "o"),
    )
    assert result["status"] == "PARTIAL" and "if values else 0" in (tmp_path / "o" / "calc.py").read_text()
    assert all(r["ok"] for r in result["verification"])


def test_empty_requirement_is_blocked(start, tmp_path):
    result = start(FakeModel(), "create", requirement="do it", target=str(tmp_path / "o"))
    assert result["status"] == "BLOCKED"


def test_existing_files_are_shown_to_the_model_and_can_be_restored(start, tmp_path, config):
    target = tmp_path / "o"
    target.mkdir()
    (target / "calc.py").write_text("# mine\n" + CALC)
    model = FakeModel(plan=["calc.py"], files={"calc.py": CALC})
    result = start(model, "create", requirement="Write add(a, b). Example: add(2, 3) -> 5", target=str(target),
                   allow_existing=True)  # fmt: skip
    assert any("# mine" in p for p in model.prompts if "complete file" in p)
    reporting.rollback_run(config, result["task_id"])
    assert (target / "calc.py").read_text().startswith("# mine")


def test_a_huge_directory_is_not_copied(start, make_project, monkeypatch):
    from experiments.coder_v2 import workspace

    monkeypatch.setattr(workspace, "MAX_PROJECT_FILES", 2)
    root = make_project({"a.py": "", "b.py": "", "c.py": ""})
    with pytest.raises(WorkspaceError, match="too large"):
        start(FakeModel(), "analyze", source=str(root))


def test_analyze_successful_program(start, make_project):
    root = make_project({"main.py": "print('hello')\n"})
    result = start(FakeModel(), "analyze", source=str(root))
    assert result["status"] == "SUCCESS", result
    assert result["commands"][0]["exit_code"] == 0 and result["changed_files"] == []


def test_analyze_program_that_raises(start, make_project):
    root = make_project({"main.py": BROKEN})
    report = {"summary": "divides by zero", "findings": [
        {"title": "empty input not handled", "kind": "observation", "evidence": "E999"},
        {"title": "no guard", "kind": "hypothesis"},
    ]}  # fmt: skip
    model = FakeModel(report=report, actions=[action("write_file", path="main.py", content="x")])
    result = start(model, "analyze", source=str(root))
    findings = {f["title"]: f for f in result["findings"]}
    crash = next(f for title, f in findings.items() if title.startswith("ZeroDivisionError"))
    assert "main.py:2" in crash["title"] and crash["kind"] == "observation" and crash["evidence"]
    assert findings["empty input not handled"]["kind"] == "hypothesis"  # unknown evidence is not a confirmation
    assert (root / "main.py").read_text() == BROKEN and result["changed_files"] == []


def test_debug_reproducible_failure_and_apply(start, make_project, config):
    root = make_project({"stats.py": STATS, "test_stats.py": TEST_MEAN})
    model = FakeModel(
        actions=[action("apply_patch", path="stats.py")],
        contents=[block(STATS_FIX, "")],
    )
    result = start(model, "debug", source=str(root), issue="mean([]) crashes")
    assert result["status"] == "SUCCESS", result
    assert result["changed_files"] == ["stats.py"]
    assert (root / "stats.py").read_text() == STATS  # only the copy changed
    assert "if values else 0" in (Path(result["report"]).parent / "changes.diff").read_text()
    assert reporting.apply_changes(config, result["task_id"]) == ["stats.py"]
    assert "if values else 0" in (root / "stats.py").read_text()
    assert reporting.rollback_run(config, result["task_id"]) == ["stats.py"]
    assert (root / "stats.py").read_text() == STATS


def test_preexisting_git_changes_are_preserved(start, make_project, config):
    root = make_project({"stats.py": STATS, "test_stats.py": TEST_MEAN, "notes.txt": "a\n"}, git=True)
    (root / "notes.txt").write_text("my uncommitted work\n")
    (root / "stats.py").write_text(STATS + "# my comment\n")
    model = FakeModel(
        actions=[action("apply_patch", path="stats.py")],
        contents=[block(STATS_FIX, "")],
    )
    result = start(model, "debug", source=str(root), issue="mean([]) crashes")
    assert result["status"] == "SUCCESS", result
    reporting.apply_changes(config, result["task_id"])
    assert (root / "notes.txt").read_text() == "my uncommitted work\n"
    assert "# my comment" in (root / "stats.py").read_text()


def test_apply_refuses_when_the_user_changed_the_file(start, make_project, config):
    root = make_project({"stats.py": STATS, "test_stats.py": TEST_MEAN})
    model = FakeModel(
        actions=[action("apply_patch", path="stats.py")],
        contents=[block(STATS_FIX, "")],
    )
    result = start(model, "debug", source=str(root), issue="mean([]) crashes")
    (root / "stats.py").write_text("# rewritten\n")
    with pytest.raises(WorkspaceError, match="changed since"):
        reporting.apply_changes(config, result["task_id"])
    assert (root / "stats.py").read_text() == "# rewritten\n"


def test_patch_that_makes_it_worse_is_rolled_back(start, make_project):
    tests = TEST_MEAN + "\n\ndef test_two():\n    assert mean([2, 4]) == 3\n"
    root = make_project({"stats.py": STATS, "test_stats.py": tests})
    model = FakeModel(
        actions=[
            action("apply_patch", path="stats.py"),
            action("apply_patch", path="stats.py"),
        ],
        contents=[
            block(fix("sum(values) / len(values)", "0"), "").replace("0\n>>>", "None\n>>>"),
            block(STATS_FIX, ""),
        ],
    )
    result = start(model, "debug", source=str(root), issue="mean([]) crashes")
    assert result["status"] == "SUCCESS", result
    diff = (Path(result["report"]).parent / "changes.diff").read_text()
    assert "None" not in diff
    events = (Path(result["report"]).parent / "events.jsonl").read_text()
    assert "rollback" in events or result["counters"]["patches"] == 2


def test_protected_tests_cannot_be_weakened(start, make_project):
    root = make_project({"stats.py": STATS, "test_stats.py": TEST_MEAN})
    model = FakeModel(actions=[action("write_file", path="test_stats.py", content="def test_ok():\n    pass\n",
                                      overwrite=True)] * 6)  # fmt: skip
    result = start(model, "debug", source=str(root), issue="mean([]) crashes")
    assert result["status"] == "FAILED" and result["changed_files"] == []


def test_not_reproduced_is_never_success(start, make_project):
    root = make_project({"main.py": "print(1)\n"})
    result = start(
        FakeModel(),
        "debug",
        source=str(root),
        issue="it sometimes hangs",
        command=["python", "main.py"],
    )
    assert result["status"] == "PARTIAL" and "never reproduced" in result["reason"]


def test_repeated_failures_stop_the_run(start, make_project):
    root = make_project({"stats.py": STATS, "test_stats.py": TEST_MEAN})
    model = FakeModel(actions=[action("read_file", path="missing.py")] * 30)
    result = start(model, "debug", source=str(root), issue="mean([]) crashes")
    assert result["status"] == "FAILED", result
    assert result["counters"]["actions"] < 10


def test_budget_exhaustion(start, make_project, config):
    config.budgets.max_tool_actions = 4
    root = make_project(
        {
            "stats.py": STATS,
            "test_stats.py": TEST_MEAN,
            "a.py": "",
            "b.py": "",
            "c.py": "",
        }
    )
    model = FakeModel(actions=[action("read_file", path=p) for p in ("a.py", "b.py", "c.py", "stats.py")] * 3)
    result = start(model, "debug", source=str(root), issue="mean([]) crashes")
    assert result["status"] == "BUDGET_EXHAUSTED", result


def test_malformed_tool_calls_are_rejected(start, make_project):
    root = make_project({"stats.py": STATS, "test_stats.py": TEST_MEAN})
    model = FakeModel(actions=["rm -rf /", '{"tool": "shell", "args": {}}', action("apply_patch", path="stats.py")],
                      contents=["no idea", block(STATS_FIX, "")])  # fmt: skip
    result = start(model, "debug", source=str(root), issue="mean([]) crashes")
    assert result["status"] == "SUCCESS", result
    assert any("rejected" in p for p in model.prompts)


def test_recovery_after_interruption(start, make_project, config):
    root = make_project({"stats.py": STATS, "test_stats.py": TEST_MEAN})

    def interrupt(call):
        raise KeyboardInterrupt

    with contextlib.suppress(KeyboardInterrupt):
        start(
            FakeModel(on_call=interrupt),
            "debug",
            source=str(root),
            issue="mean([]) crashes",
        )
    run_id = next(Path(config.state_dir).iterdir()).name
    _, state = reporting.load(config.state_dir, run_id)
    assert state["status"] is None and state["phase"] == "fix"
    model = FakeModel(
        actions=[action("apply_patch", path="stats.py")],
        contents=[block(STATS_FIX, "")],
    )
    result = reporting.resume(config, model, run_id, progress=lambda *_: None)
    assert result["status"] == "SUCCESS", result


def test_cancel_file_stops_the_run(start, make_project, config):
    root = make_project({"stats.py": STATS, "test_stats.py": TEST_MEAN})

    def cancel(call):
        (next(Path(config.state_dir).iterdir()) / "cancel").write_text("")

    model = FakeModel(on_call=cancel, actions=[action("read_file", path="stats.py")])
    assert start(model, "debug", source=str(root), issue="mean([]) crashes")["status"] == "CANCELLED"


def test_cli_create_status_and_exit_codes(tmp_path, capsys):
    from experiments.coder_v2.cli import main

    (tmp_path / "req.md").write_text("Write add(a, b). Example: add(2, 3) -> 5")
    state = str(tmp_path / "runs")
    args = ["create", "--req", str(tmp_path / "req.md"), "--target", str(tmp_path / "out"), "--state-dir", state,
            "--allow-unsandboxed"]  # fmt: skip
    model = FakeModel(plan=["calc.py"], files={"calc.py": CALC})
    assert main(args, model_factory=lambda settings: model) == 0
    run_id = next(Path(state).iterdir()).name
    assert main(["status", "--task-id", run_id, "--state-dir", state]) == 0
    assert "SUCCESS" in capsys.readouterr().out
    assert main(["status", "--task-id", "../x", "--state-dir", state]) == 64
    assert main(args, model_factory=lambda settings: model) == 64  # target is not empty
    assert main(["rollback", "--task-id", run_id, "--state-dir", state]) == 0
    assert not (tmp_path / "out" / "calc.py").exists()
    assert main(["tools"]) == 0
