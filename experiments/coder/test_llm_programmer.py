"""Tests of the coder's text checks and CLI; the model selection tests are in ``components/llm``."""

from components.llm.hardware import Hardware
from experiments.coder import llm_programmer as lp


def hw(backend, gb):
    return Hardware(backend, gb)


def test_defined_and_imported_names():
    assert lp.defined_names("import os.path\nX: int = 1\na, b = 1, 2\nclass C: ...\nasync def g(): ...") >= {
        "os",
        "X",
        "a",
        "b",
        "C",
        "g",
    }
    assert lp.defined_names("def (") is None
    assert lp.imported_names("from module import a, b as c\nfrom other import z\nfrom module import *") == {"a", "b"}


GOOD_TESTS = "```python\nfrom module import greet\n\n\ndef test_greet():\n    assert greet('Max') == 'Hi Max'\n```"


def degenerate_tests(n=30):
    body = "\n".join(
        f"    # Test that the greeting is different each time\n    g{i} = greet(name, {i})\n    assert g != g{i}, 'x'"
        for i in range(n)
    )
    return f"from module import greet\n\n\ndef test_greet(name):\n    g = greet(name, 0)\n{body}\n"


def test_find_test_issues():
    assert lp.find_test_issues(GOOD_TESTS.split("```")[1].removeprefix("python\n")) == []
    assert any("repeated" in i for i in lp.find_test_issues(degenerate_tests()))
    assert any("syntax error" in i for i in lp.find_test_issues("def test_x(:\n"))
    assert any("no test functions" in i for i in lp.find_test_issues("from module import f\n"))
    assert any(
        "without any assert" in i for i in lp.find_test_issues("from module import f\n\n\ndef test_a():\n    f()\n")
    )
    assert any("no `from module" in i for i in lp.find_test_issues("def test_a():\n    assert True\n"))
    many = "from module import f\n" + "".join(f"\n\ndef test_{i}():\n    assert f({i}) == {i}\n" for i in range(20))
    assert any("at most" in i for i in lp.find_test_issues(many))
    assert (
        lp.find_test_issues(
            "from module import f\n\n\ndef test_r():\n    with pytest.raises(ValueError):\n        f(0)\n"
        )
        == []
    )


def test_find_test_issues_rejects_invalid_monkeypatch_context_manager():
    invalid = (
        "import pytest\nfrom module import f\n\n\n"
        "def test_f():\n"
        "    with pytest.MonkeyPatch() as patch:\n"
        "        patch.setattr(f, 'value', 1)\n"
        "        assert f() == 1\n"
    )
    assert any("not a context manager" in issue for issue in lp.find_test_issues(invalid))


def test_find_test_issues_accepts_calls_through_an_import_alias():
    source = "from module import f as fn\n\n\ndef test_f():\n    assert fn() == 1\n"
    assert not any("do not call an imported module API" in issue for issue in lp.find_test_issues(source))


def test_salvage_python_drops_cut_off_tail():
    assert lp.salvage_python("a = 1\ndef f():\n    return 1\nb = 'unterminated") == "a = 1\ndef f():\n    return 1\n"
    assert lp.salvage_python("def (") == ""


def test_agent_hardware_flag_prints_the_report(monkeypatch, capsys):
    from experiments.coder import agent

    monkeypatch.setattr(agent, "detect_hardware", lambda: hw("metal", 5.2))
    assert agent.main(["--hardware", "--n-ctx", "8192"]) == 0
    out = capsys.readouterr().out
    assert "Backend: metal" in out and "context 8192 tokens" in out and "<- recommended" in out
