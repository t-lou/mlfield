"""Pipeline tests with a scripted fake model: no llama_cpp, no network."""

import json
import tempfile

from experiments.coder import agent, sandbox, spec
from experiments.coder.agent import Coder, CoderConfig, fit_prompt, sources_of_tests

REQ = """Write slugify(text) and word_count(text).
- slugify("Hello World") -> "hello-world"
- word_count("a b c") returns 3
slugify lowercases and joins the words with "-"; word_count counts whitespace separated words.
"""
INTERFACE = "```python\ndef slugify(text: str) -> str: ...\ndef word_count(text: str) -> int: ...\n```"
GOOD_CODE = (
    "```python\ndef slugify(text):\n    return '-'.join(text.lower().split())\n\n\n"
    "def word_count(text):\n    return len(text.split())\n```"
)
WRONG_CODE = (  # joins with '_' and counts characters: fails the examples
    "```python\ndef slugify(text):\n    return '_'.join(text.lower().split())\n\n\n"
    "def word_count(text):\n    return len(text)\n```"
)
MODEL_TESTS = (
    "```python\nfrom module import slugify, word_count\n\n\n"
    "def test_slug_extra_spaces():\n    assert slugify('  A   b ') == 'a-b'\n\n\n"
    "def test_count_empty():\n    assert word_count('') == 0\n```"
)
DETAILED_REQ = (
    "# Purpose and scope\n"
    "Provide a Python module for converting text into a slug and counting words.\n\n"
    "## Public API\n"
    "- `slugify(text: str) -> str`\n"
    "- `word_count(text: str) -> int`\n\n"
    "## Acceptance criteria\n"
    "- AC-1: Given `Hello World`, when slugified, then return `hello-world`.\n"
    "- AC-2: Given `a b c`, when counted, then return `3`.\n\n"
    "## Examples\n"
    '- `slugify("Hello World") -> "hello-world"`\n'
    '- `word_count("a b c") -> 3`\n'
)
REQUIREMENT_REVIEW = (
    "```python\n"
    + repr(
        {
            "approved": True,
            "analysis": "The requirement is feasible and its examples are testable.",
            "issues": [],
            "suggestions": [],
        }
    )
    + "\n```"
)
REQUIREMENT_REFINEMENT = "```markdown\n" + DETAILED_REQ + "\n```"


def requirement_review(approved, analysis, issues, suggestions):
    return (
        "```python\n"
        + repr(
            {
                "approved": approved,
                "analysis": analysis,
                "issues": issues,
                "suggestions": suggestions,
            }
        )
        + "\n```"
    )


class Script:
    """Fake backend: ``rules`` maps a marker of the prompt's last words to the answers given in turn."""

    def __init__(self, interface=INTERFACE, tests=MODEL_TESTS, codes=(GOOD_CODE,), repairs=()):
        self.queues = {
            "requirement_review": [REQUIREMENT_REVIEW],
            "requirement_refinement": [REQUIREMENT_REFINEMENT],
            "API": [interface],
            "tests": [tests],
            "review": ["```python\n{'approved': True, 'issues': []}\n```"],
            "code": list(codes),
            "fix": list(repairs),
        }
        self.prompts, self.kw, self.last_finish_reason, self.repeat = [], [], "stop", {}

    def generate(self, prompt, **kw):
        self.prompts.append(prompt)
        self.kw.append(kw)
        if "You are a senior requirements analyst" in prompt:
            kind = "requirement_review"
        elif "Rewrite this approved requirement" in prompt:
            kind = "requirement_refinement"
        elif "List the public API" in prompt:
            kind = "API"
        elif "Write a SHORT pytest" in prompt:
            kind = "tests"
        elif "You are an independent test reviewer" in prompt:
            kind = "review"
        elif "These tests fail" in prompt:
            kind = "fix"
        else:
            kind = "code"
        queue = self.queues[kind]
        if len(queue) > 1:
            self.repeat[kind] = queue.pop(0)  # the last answer of a queue is repeated for further calls
            return self.repeat[kind]
        return queue[0] if queue else self.repeat.get(kind, "")

    def prompts_of(self, marker):
        return [p for p in self.prompts if marker in p]


def solve(tmp_path, backend, **config):
    return Coder(tmp_path / "ws", backend, CoderConfig(**config)).solve(REQ)


# ---------------- spec examples ----------------
def test_examples_become_tests_that_run_without_any_model():
    examples = spec.extract_examples(REQ)
    assert [(e.call, e.expected) for e in examples] == [
        ("slugify('Hello World')", "'hello-world'"),
        ("word_count('a b c')", "3"),
    ]
    outcome = sandbox.run_pytest(
        "def slugify(t):\n    return '-'.join(t.lower().split())\ndef word_count(t):\n    return len(t.split())\n",
        {"test_spec.py": spec.examples_to_tests(examples)},
    )
    assert outcome.all_passed and len(outcome.passed) == 2
    assert spec.extract_examples("no examples here, f(x) -> y") == [] and spec.examples_to_tests([]) == ""


# ---------------- sandbox ----------------
def test_sandbox_isolation_timeouts_and_stdin():
    ok = "from module import f\n\n\ndef test_f():\n    assert f() == 1\n"
    assert sandbox.run_pytest("def f():\n    return 1\n", {"test_a.py": ok}).all_passed
    hung = sandbox.run_pytest("while True:\n    pass\n", {"test_a.py": ok}, timeout=2)
    assert hung.timed_out and not hung.all_passed
    asks = sandbox.run_pytest("x = input()\n", {"test_a.py": "import module\n\n\ndef test_a():\n    pass\n"})
    assert not asks.all_passed and asks.errors  # fails at import instead of waiting for a keyboard
    broken = sandbox.run_pytest("def (\n", {"test_a.py": ok})
    assert broken.errors and not broken.all_passed
    nothing = sandbox.run_pytest("x = 1\n", {"test_a.py": "def helper():\n    pass\n"})
    assert not nothing.all_passed  # a run without tests is not a pass


def test_sandbox_ignores_ambient_pytest_configuration(tmp_path, monkeypatch):
    """Regression: the parent repository's options and PYTEST_ADDOPTS decided whether generated tests 'failed'."""
    monkeypatch.setenv("PYTEST_ADDOPTS", "--definitely-not-an-option")
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = --also-not-an-option\n")  # an ancestor of the run
    (tmp_path / "conftest.py").write_text("raise RuntimeError('parent conftest must not be loaded')\n")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    tests = {"test_a.py": "from module import f\n\n\ndef test_f():\n    assert f() == 1\n"}
    outcome = sandbox.run_pytest("def f():\n    return 1\n", tests)
    assert outcome.all_passed and outcome.returncode == 0


def test_each_run_sees_only_its_own_module():
    tests = {"test_a.py": "from module import f\n\n\ndef test_f():\n    assert f() == 1\n"}
    assert sandbox.run_pytest("def f():\n    return 1\n", tests).all_passed
    assert not sandbox.run_pytest("def f():\n    return 2\n", tests).all_passed  # no stale bytecode, no shared state


# ---------------- pipeline ----------------
def test_good_candidate_passes_and_everything_is_written(tmp_path):
    backend = Script()
    result = solve(tmp_path, backend)
    assert result.status == "passed" and result.ok and result.passed == result.total == 4
    assert result.rounds == 0 and result.llm_calls == 6  # review, refinement, interface, tests, review, candidate
    ws = tmp_path / "ws"
    assert "def slugify" in (ws / "src" / "module.py").read_text()
    assert (ws / "detailed_req").read_text() == DETAILED_REQ
    assert json.loads((ws / "logs" / "requirement_review.json").read_text())["approved"] is True
    assert (ws / "tests" / "test_spec.py").exists() and (ws / "tests" / "test_model.py").exists()
    assert json.loads((ws / "logs" / "result.json").read_text())["status"] == "passed"
    assert len((ws / "logs" / "llm_calls.jsonl").read_text().splitlines()) == 6
    assert json.loads((ws / "logs" / "test_review.json").read_text()) == [
        {"attempt": 1, "approved": True, "issues": []}
    ]
    assert MODEL_TESTS.removeprefix("```python\n").removesuffix("```") in backend.prompts_of("Accepted tests")[0]
    # the requirement text comes first in every prompt: the same prefix is reused from the model's cache
    downstream = [
        p
        for p in backend.prompts
        if "You are a senior requirements analyst" not in p and "Rewrite this approved requirement" not in p
    ]
    assert all(p.startswith("Requirements:\n" + DETAILED_REQ) for p in downstream)


def test_best_of_several_candidates_is_selected_without_repair(tmp_path):
    result = solve(tmp_path, Script(codes=(WRONG_CODE, GOOD_CODE)), n_candidates=2)
    assert result.status == "passed" and result.rounds == 0 and result.llm_calls == 7


def test_refined_requirement_is_saved_and_used_for_all_downstream_prompts(tmp_path):
    detailed = (
        "# Purpose and scope\nNormalize text and count whitespace-separated words.\n\n"
        "## Public API\n`slugify(text: str) -> str`; `word_count(text: str) -> int`.\n\n"
        "## Acceptance criteria\n"
        "- AC-1: Given `Hello World`, when slugified, then return `hello-world`.\n"
        "- AC-2: Given `a b c`, when counted, then return `3`.\n"
    )
    backend = Script()
    backend.queues["requirement_review"] = [requirement_review(True, "The scope and outputs are testable.", [], [])]
    backend.queues["requirement_refinement"] = ["```markdown\n" + detailed + "\n```"]

    result = Coder(tmp_path / "ws", backend, CoderConfig()).solve(REQ)

    assert result.ok
    assert (tmp_path / "ws" / "req" / "requirements.txt").read_text() == REQ
    assert (tmp_path / "ws" / "detailed_req").read_text() == detailed
    assert "slugify('Hello World') == 'hello-world'" in (tmp_path / "ws" / "tests" / "test_spec.py").read_text()
    downstream = [
        p
        for p in backend.prompts
        if "You are a senior requirements analyst" not in p and "Rewrite this approved requirement" not in p
    ]
    assert downstream and all(p.startswith("Requirements:\n" + detailed) for p in downstream)


def test_unclear_requirement_is_rejected_with_analysis_and_suggestions(tmp_path):
    invented_draft = "Assume UTC and require DDth of Month formatting."
    original = "Return a greeting with a date, somehow."
    backend = Script()
    backend.queues["requirement_review"] = [
        requirement_review(
            False,
            "The date and greeting behavior cannot be tested consistently as written.",
            ["The timezone and accepted date formats are unspecified."],
            ["Choose a timezone and define which date formats are permitted."],
        )
    ]

    result = Coder(tmp_path / "ws", backend).solve(original)

    assert result.status == "failed" and result.llm_calls == 1
    assert "The date and greeting behavior cannot be tested consistently" in result.message
    assert "Choose a timezone" in result.message
    blocked_draft = (tmp_path / "ws" / "detailed_req").read_text()
    assert blocked_draft.startswith("DRAFT - NOT APPROVED\n\n# Detailed Requirement Draft - NOT APPROVED")
    assert original in blocked_draft and "Clarifications required" in blocked_draft
    assert invented_draft not in blocked_draft and "Do not implement" in blocked_draft
    assert not backend.prompts_of("List the public API")
    assert not backend.prompts_of("Write a SHORT pytest")
    assert not (tmp_path / "ws" / "src" / "module.py").exists()


def test_missing_public_api_is_rejected_even_if_model_approves(tmp_path):
    backend = Script()

    result = Coder(tmp_path / "ws", backend).solve("The function should greet the supplied name.")

    assert result.status == "failed"
    assert "public API name or signature is missing" in result.message
    assert "Provide the required function/class name" in result.message
    assert not backend.prompts_of("List the public API")


def test_updated_specific_requirement_overrides_stale_reviewer_findings(tmp_path):
    req = (
        "Given a name, `say_hi(name: str) -> str` returns a casual greeting with the current date in CET. "
        'For example, output may be like "Hi Max, today is 3rd of May, have a nice day" or '
        '"Hello Max, today is 2026-05-03". Select a greeting randomly each time.'
    )
    refined = (
        "# Purpose and scope\nReturn a casual greeting for the supplied name with the current CET date.\n\n"
        "## Public API\n`say_hi(name: str) -> str`\n\n"
        "## Behavioral rules\nSelect a greeting randomly; tests may control the random source.\n\n"
        "## Illustrative examples\n"
        '"Hi Max, today is 3rd of May, have a nice day" or "Hello Max, today is 2026-05-03".\n\n'
        "## Acceptance criteria\n"
        "- AC-1: Given a name, when `say_hi` is called, then include the name and current CET date.\n"
        "- AC-2: Given controlled randomness, when `say_hi` is called, then use the selected greeting.\n"
    )
    backend = Script()
    backend.queues["requirement_review"] = [
        requirement_review(
            False,
            "The function signature, examples, timezone, date format, random behavior, and input handling "
            "are missing or unclear.",
            [
                "Missing function signature",
                "Ambiguous examples",
                "Lack of clarity on how to handle timezones",
                "The exact date format is not specified.",
                "The random source is not specified or controlled.",
                "The function does not specify how it handles an empty name.",
                "The public API name is missing from the source or refinement.",
            ],
            [
                "Provide a clear function signature",
                "Clarify the examples with specific dates",
                "Specify the timezone",
                "Specify the exact date format",
                "Specify and control the random source",
                "Handle an empty name",
                "Provide the function name",
            ],
        )
    ]
    backend.queues["requirement_refinement"] = ["```markdown\n" + refined + "\n```"]

    coder = Coder(tmp_path / "ws", backend)
    detailed = coder._review_requirement(req)

    review = json.loads((tmp_path / "ws" / "logs" / "requirement_review.json").read_text())
    assert detailed == refined.rstrip() + "\n"
    assert review["approved"] is True and review["issues"] == [] and review["suggestions"] == []
    assert "say_hi(name: str) -> str" in detailed and "CET" in detailed
    assert len(backend.prompts_of("Rewrite this approved requirement")) == 1


def test_refinement_restores_source_facts_and_acceptance_criteria_omitted_by_model(tmp_path):
    req = (
        "For a name, return a casual and friendly greeting with time in CET and vary it randomly. "
        'An example is "Hello Max, 2026-05-03". Use `say_hi(name: str) -> str`.'
    )
    generated = "```markdown\n# Specification\n## Exact Public API\n\nProvide a greeting for the supplied name.\n```"
    backend = Script()
    backend.queues["requirement_refinement"] = [generated]

    detailed = Coder(tmp_path / "ws", backend)._refine_requirement(req)

    assert "`say_hi(name: str) -> str`" in detailed
    assert "## Exact Public API\n`say_hi(name: str) -> str`" in detailed
    assert "`CET`" in detailed
    assert '"Hello Max, 2026-05-03"' in detailed
    assert all(phrase in detailed.casefold() for phrase in ("given a name", "when `say_hi` is called", "then"))


def test_refinement_gwt_fallback_does_not_invent_unspecified_behavior(tmp_path):
    req = "For a name, return a greeting. Use `greet(name: str) -> str`."
    backend = Script()
    backend.queues["requirement_refinement"] = ["```markdown\n# Specification\nA greeting function.\n```"]

    detailed = Coder(tmp_path / "ws", backend)._refine_requirement(req)

    criterion = next(line for line in detailed.splitlines() if "AC-1" in line)
    assert "includes the name" in criterion
    assert not any(term in criterion for term in ("date", "CET", "casual", "friendly", "random"))


def test_repair_gets_full_verified_suite_and_the_last_patch_is_verified(tmp_path):
    """Regression: the old script patched after its last failure and then reported 'failed' without running it."""
    backend = Script(codes=(WRONG_CODE,), repairs=(WRONG_CODE, GOOD_CODE))
    result = solve(tmp_path, backend, n_candidates=1, max_rounds=2, patience=5)
    assert result.status == "passed" and result.rounds == 2
    repair = backend.prompts_of("These tests fail")[0]
    assert "test_example_1_slugify" in repair and "assert 'hello_world' == 'hello-world'" in repair
    assert "test_slug_extra_spaces" in repair and "return len(text)" in repair  # failing test + current code
    assert "test_count_empty" in repair  # the complete suite stays in context alongside failure details
    assert backend.kw[-1]["temperature"] > backend.kw[-2]["temperature"]  # more diversity on later rounds


def test_worse_repair_is_rolled_back_and_patience_ends_the_loop(tmp_path):
    broken = "```python\ndef slugify(text):\n    return text\n```"
    backend = Script(codes=(WRONG_CODE,), repairs=(broken,))
    result = solve(tmp_path, backend, n_candidates=1, max_rounds=5, patience=2)
    assert result.rounds == 2 and "no improvement" in result.message and result.status == "partial"
    assert "return '_'.join" in (tmp_path / "ws" / "src" / "module.py").read_text()  # the best code, not the last


def test_wrong_model_test_is_reported_as_contested_not_as_a_pass(tmp_path):
    wrong = "```python\nfrom module import slugify\n\n\ndef test_wrong_expectation():\n    assert slugify('A b') == 'a_b'\n```"
    result = solve(tmp_path, Script(tests=wrong), n_candidates=1, max_rounds=1, patience=1)
    assert result.status == "passed_grounded" and not result.ok  # all examples pass, only a model test is in doubt
    assert result.contested == ["test_model.py::test_wrong_expectation"]


def test_names_missing_from_the_module_are_repaired_before_anything_runs(tmp_path):
    script = "```python\nprint('hello')\n```"
    backend = Script(codes=(script, GOOD_CODE))
    result = solve(tmp_path, backend, n_candidates=1)
    assert result.ok and len(backend.prompts_of("does not define: slugify, word_count")) == 1


def test_tests_importing_names_outside_the_interface_are_rewritten(tmp_path):
    bad = "```python\nfrom module import slugify, shout\n\n\ndef test_a():\n    assert shout('a') == 'A'\n```"
    backend = Script(tests=bad)
    backend.queues["tests"] = [bad, MODEL_TESTS]
    result = solve(tmp_path, backend)
    assert result.ok and "not in the public API: shout" in backend.prompts_of("Write a SHORT pytest")[1]


def test_reviewer_rejects_incomplete_suite_then_accepts_revised_suite(tmp_path):
    revised = MODEL_TESTS.replace("def test_count_empty():\n    assert word_count('') == 0\n", "")
    backend = Script(tests=MODEL_TESTS)
    backend.queues["tests"] = [MODEL_TESTS, revised]
    backend.queues["review"] = [
        "```python\n{'approved': False, 'issues': ['missing a required word_count case']}\n```",
        "```python\n{'approved': True, 'issues': []}\n```",
    ]
    result = solve(tmp_path, backend)
    assert result.ok
    test_prompts = backend.prompts_of("Write a SHORT pytest")
    assert "missing a required word_count case" in test_prompts[1]
    assert "test_count_empty" not in (tmp_path / "ws" / "tests" / "test_model.py").read_text()
    assert json.loads((tmp_path / "ws" / "logs" / "test_review.json").read_text()) == [
        {"attempt": 1, "approved": False, "issues": ["missing a required word_count case"]},
        {"attempt": 2, "approved": True, "issues": []},
    ]


def test_exact_dynamic_output_test_is_rejected_before_review(tmp_path):
    req = (
        'greet(name) returns a greeting with the current date. An example is "like" '
        '"Hi Max, today is 3rd of May", or "Hello Max, today is 2026-05-03". '
        "Vary the greeting each time it is called."
    )
    interface = "```python\ndef greet(name: str) -> str: ...\n```"
    unstable = (
        "```python\nfrom module import greet\nimport pytest\n\n"
        "@pytest.mark.parametrize('name, expected', [('Max', 'Hi Max, today is 3rd of May')])\n"
        "def test_greet(name, expected, monkeypatch):\n"
        "    with monkeypatch.context() as patch:\n"
        "        patch.setattr(datetime, 'now', lambda: None)\n"
        "        assert greet(name) == expected\n```"
    )
    stable = "```python\nfrom module import greet\n\n\ndef test_greet_includes_name():\n    assert 'Max' in greet('Max')\n```"
    code = "```python\ndef greet(name):\n    return f'Hello {name}, today is 2026-12-26'\n```"
    backend = Script(interface=interface, tests=unstable, codes=(code,))
    backend.queues["requirement_review"] = [requirement_review(True, "The greeting requirement is testable.", [], [])]
    backend.queues["requirement_refinement"] = [
        "```markdown\n# Specification\nAPI: `greet(name: str) -> str`.\n"
        'Examples are like "Hi Max, today is 3rd of May" or '
        '"Hello Max, today is 2026-05-03".\n'
        "AC-1: Given a name, when greet is called, then include it and the current date.\n"
        "AC-2: Given randomness, when greet is called, then vary the greeting randomly.\n```"
    ]
    backend.queues["tests"] = [unstable, stable]

    result = Coder(tmp_path / "ws", backend, CoderConfig(n_candidates=1)).solve(req)

    assert result.ok
    prompts = backend.prompts_of("Write a SHORT pytest")
    assert len(prompts) == 2
    assert "asserts an illustrative example as an exact output" in prompts[1]
    assert json.loads((tmp_path / "ws" / "logs" / "test_review.json").read_text())[0]["approved"] is False


def test_dynamic_tests_reject_fixed_dates_and_incomplete_greeting_choices():
    req = "greet(name) returns a greeting with the current date and varies randomly each time."
    tests = (
        "from datetime import datetime\nfrom module import greet\n\n"
        "def test_fixed_date():\n"
        "    date = datetime(2023, 5, 1)\n"
        "    assert greet('Max').startswith(date.strftime('%dth of %B, %Y'))\n\n"
        "def test_greeting_choices():\n"
        "    assert greet('Max') in ['Hi', 'Hello']\n"
    )
    issues = agent._dynamic_output_issues(req, tests)

    assert any("fixed date" in issue for issue in issues)
    assert any("omitting its required name/date" in issue for issue in issues)


def test_unverified_tests_block_implementation(tmp_path):
    backend = Script()
    backend.queues["review"] = ["```python\n{'approved': False, 'issues': ['does not test a required behavior']}\n```"]
    stale = tmp_path / "ws" / "tests" / "test_model.py"
    stale.parent.mkdir(parents=True)
    stale.write_text("def test_stale():\n    assert False\n")
    stale_module = tmp_path / "ws" / "src" / "module.py"
    stale_module.parent.mkdir(parents=True)
    stale_module.write_text("def old_result():\n    return True\n")
    result = solve(tmp_path, backend, test_attempts=1)
    assert result.status == "failed" and "code generation was not started" in result.message
    assert not backend.prompts_of("Write the Python module")
    assert not stale.exists() and not stale_module.exists()
    assert len((tmp_path / "ws" / "logs" / "llm_calls.jsonl").read_text().splitlines()) == result.llm_calls


def test_reviewer_can_use_a_distinct_backend(tmp_path):
    backend, reviewer = Script(), Script()
    result = Coder(tmp_path / "ws", backend, CoderConfig(), review_backend=reviewer).solve(REQ)
    assert result.ok
    assert reviewer.prompts_of("You are a senior requirements analyst")
    assert reviewer.prompts_of("You are an independent test reviewer")
    assert not backend.prompts_of("You are a senior requirements analyst")
    assert not backend.prompts_of("You are an independent test reviewer")


def test_prompt_overflow_fails_instead_of_truncating_the_requirement(tmp_path):
    backend = Script()
    backend.prompt_char_budget = lambda _tokens: 100
    result = solve(tmp_path, backend)
    assert result.status == "failed" and "above the model budget" in result.message
    assert not backend.prompts


def test_repair_prompt_contains_the_entire_accepted_suite(tmp_path):
    backend = Script(codes=(WRONG_CODE,), repairs=(WRONG_CODE,))
    solve(tmp_path, backend, n_candidates=1, max_rounds=1, patience=2)
    repair = backend.prompts_of("These tests fail")[0]
    assert "def test_slug_extra_spaces" in repair
    assert "def test_count_empty" in repair


def test_time_budget_returns_the_best_code_found_so_far(tmp_path, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(agent.time, "monotonic", lambda: now[0])
    backend = Script(codes=(WRONG_CODE,), repairs=(WRONG_CODE, GOOD_CODE))
    generate = backend.generate

    def slow_generate(prompt, **kw):
        now[0] += 40.0  # every model call takes 40 simulated seconds
        return generate(prompt, **kw)

    backend.generate = slow_generate
    result = solve(tmp_path, backend, n_candidates=1, max_rounds=5, patience=5, max_seconds=240)
    assert result.status == "partial" and "time budget" in result.message
    assert "return '_'.join" in (tmp_path / "ws" / "src" / "module.py").read_text()  # best so far is still delivered


def test_without_any_code_the_result_is_failed_not_an_exception(tmp_path):
    result = solve(tmp_path, Script(codes=("```python\n```",)), n_candidates=1, max_rounds=1)
    assert result.status == "failed" and not result.ok


# ---------------- prompt helpers ----------------
def test_fit_prompt_trims_logs_before_anything_else():
    sections = {"req": "R" * 100, "code": "C" * 1000, "logs": "L" * 5000}
    prompt = fit_prompt(lambda s: s["req"] + s["code"] + s["logs"], sections, 2500, ("logs", "code"))
    assert len(prompt) <= 2500 and prompt.startswith("R" * 100) and "[trimmed]" in prompt and prompt.count("C") == 1000


def test_test_sources_include_decorators():
    src = "import pytest\n\n\n@pytest.mark.parametrize('a', [1, 2])\ndef test_a(a):\n    assert a\n\n\ndef helper():\n    pass\n"
    assert list(sources_of_tests(src)) == ["test_a"] and sources_of_tests(src)["test_a"].startswith(
        "@pytest.mark.parametrize"
    )
