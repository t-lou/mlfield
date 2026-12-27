"""Missing imports and the direct repair of a failing file."""

from experiments.coder_v2 import static
from experiments.coder_v2.tests.fake import FakeModel, action, block

# a real reply of a 3B model: timedelta is not imported, and the test file forgets random
HI = """import random
from datetime import datetime, timezone

def say_hi(name: str) -> str:
    now = datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=1)))
    return random.choice(["Hi {n}, {d}", "Hello {n}, {d}"]).format(n=name, d=now.date())

print(say_hi("Max"))
"""
HI_TEST = """from main import say_hi

def test_all_greetings_at_once():
    assert "Hi Max" in say_hi("Max")
    assert "Hello Max" in say_hi("Max")

def test_random():
    assert say_hi("Max").startswith(random.choice(["x"]))
"""
REQUIREMENT = "Write say_hi(name: str) -> str returning a casual greeting with the date"


def test_missing_imports_are_added_where_unambiguous():
    source, added = static.add_imports(HI)
    assert added == ["from datetime import timedelta"] and not static.undefined_names(source)
    source, added = static.add_imports('"""Doc."""\nprint(math.pi, Path("."), helper())\n', {"helper": "tools"})
    assert set(added) == {
        "import math",
        "from pathlib import Path",
        "from tools import helper",
    }
    assert source.startswith('"""Doc."""\n') and not static.undefined_names(source)
    assert static.add_imports("print(mystery())\n") == ("print(mystery())\n", [])


def test_correct_code_has_no_undefined_names():
    source = (
        "import os\nclass A:\n    x: int = 0\n    def f(self, *a, **k):\n        global g\n        g = [i for i in a]\n"
        "        try:\n            pass\n        except OSError as e:\n            print(e, os, k, g, __file__)\n"
        "match 1:\n    case {'a': 1, **rest}:\n        print(rest)\n    case other:\n        print(other, A)\n"
    )
    assert static.undefined_names(source) == {}


def test_the_reported_run_now_ends_without_a_crash(start, tmp_path):
    model = FakeModel(plan=["main.py"], files={"main.py": HI}, tests=HI_TEST,
                      actions=[action("read_file", path="main.py")] * 20)  # fmt: skip
    result = start(model, "create", requirement=REQUIREMENT, target=str(tmp_path / "o"))
    assert result["status"] == "PARTIAL" and "unverified" in result["reason"], result
    assert "from datetime import timedelta" in (tmp_path / "o" / "main.py").read_text()
    assert "import random" in (tmp_path / "o" / "tests" / "test_generated.py").read_text()
    assert all(r["ok"] for r in result["verification"] if r["id"] != "generated_tests")
    assert not any("Choose the ONE next action" in p for p in model.prompts)  # no circles of reading


def test_an_error_is_repaired_without_asking_which_action_to_take(start, tmp_path):
    broken = "def add(a, b):\n    return a + b + offset\n"
    model = FakeModel(plan=["calc.py"], files={"calc.py": broken},
                      contents=[block("def add(a, b):\n    return a + b\n")],
                      actions=[action("read_file", path="calc.py")] * 20)  # fmt: skip
    result = start(
        model,
        "create",
        requirement="Write add(a, b). Example: add(2, 3) -> 5",
        target=str(tmp_path / "o"),
    )
    assert result["status"] == "SUCCESS", result
    assert not any("Choose the ONE next action" in p for p in model.prompts)
    repair_prompt = next(p for p in model.prompts if "complete new content of `calc.py`" in p)
    assert "offset" in repair_prompt and "Fix the cause in calc.py" in repair_prompt


def test_after_repeated_reading_only_changing_actions_are_offered(start, tmp_path):
    broken = "def add(a, b):\n    return 0\n"
    model = FakeModel(plan=["calc.py"], files={"calc.py": broken},
                      actions=[action("read_file", path="calc.py")] * 20)  # fmt: skip
    start(
        model,
        "create",
        requirement="Write add(a, b). Example: add(2, 3) -> 5",
        target=str(tmp_path / "o"),
    )
    choices = [p for p in model.prompts if "Choose the ONE next action" in p]
    assert any("- read_file(" not in p for p in choices)
