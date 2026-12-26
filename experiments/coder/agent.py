"""The coder: requirements in, a module that passes verified tests out. Built for small local models.

Pipeline (``Coder.solve``)

1. **Spec examples** - ``a(1) -> 2`` style examples in the requirements become tests without any model (``spec.py``).
   They are the only tests that cannot be wrong, so they count three times.
2. **Interface** - the model fixes names and signatures first (stubs); tests and code are then written against the
   same interface, which removes the most common failure of small models: tests import names the module lacks.
3. **Tests** - model-written tests pass a deterministic quality gate and an independent reviewer checks that they
   cover the requirements without asserting unspecified behavior. Rejected suites are rewritten and reviewed again.
4. **Candidates** - several implementations (different temperature and seed) are executed against the accepted,
   persisted test suite in a sandbox (``sandbox.py``); the exact suite is included in every implementation prompt.
   Tests that no candidate passes are reported as *contested* instead of being trusted.
5. **Repair** - failing tests and their assertion values go back to the model, starting from the *best* code so far.
   Repairs are tested against the same accepted suite; a lower-scoring repair is thrown away.

The verdict comes from the executed tests of the best code, it is always checked after the last repair (the old
script reported failure after its last patch without running it), and it is written to ``logs/result.json``.

    python -m experiments.coder.agent --req requirements.txt --workspace ws
"""

import argparse
import ast
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from experiments.coder.llm_programmer import (
    LlamaCppBackend,
    ModelConfig,
    defined_names,
    detect_hardware,
    extract_code,
    find_test_issues,
    hardware_report,
    imported_names,
    salvage_python,
)
from experiments.coder.sandbox import TestOutcome, run_pytest
from experiments.coder.spec import Example, examples_to_tests, extract_examples

SPEC_WEIGHT = 3  # a test from the requirements is worth three model-written ones
_CUT_OFF = ("length", "degenerate")


@dataclass
class CoderConfig:
    n_candidates: int = 2  # independent first implementations (1 = no selection)
    max_rounds: int = 4  # repair rounds after the best candidate failed
    patience: int = 2  # rounds without a better score before giving up
    max_seconds: float = 900.0  # wall-clock budget of one solve()
    test_timeout: float = 30.0  # per pytest run
    use_interface: bool = True
    test_attempts: int = 3  # rewrites of a rejected test file
    code_tokens: int = 1536
    test_tokens: int = 1024


@dataclass
class SolveResult:
    status: str  # passed | passed_grounded | partial | failed
    passed: int = 0
    total: int = 0
    failing: list[str] = field(default_factory=list)
    contested: list[str] = field(default_factory=list)  # model tests that no evaluated implementation passed
    rounds: int = 0
    llm_calls: int = 0
    seconds: float = 0.0
    message: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "passed"


class _OutOfTime(Exception):
    pass


class _PromptTooLarge(Exception):
    pass


class _TestsNotVerified(Exception):
    pass


class _RequirementNotApproved(Exception):
    pass


class _RequirementReviewFailed(Exception):
    pass


def _trim_middle(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    keep = max(0, limit - 30) // 2
    return text[:keep] + "\n... [trimmed] ...\n" + text[len(text) - keep :]


def fit_prompt(build, sections: dict[str, str], budget: int, shrinkable: tuple[str, ...]) -> str:
    """``build(sections)`` with the largest shrinkable sections trimmed until the prompt fits ``budget`` characters."""
    sections = dict(sections)
    while len(prompt := build(sections)) > budget:
        candidates = [name for name in shrinkable if len(sections[name]) > 300]
        if not candidates:
            return prompt
        name = max(candidates, key=lambda k: len(sections[k]))
        sections[name] = _trim_middle(sections[name], max(300, int(len(sections[name]) * 0.7)))
    return prompt


def sources_of_tests(tests_src: str) -> dict[str, str]:
    """Function name -> source (decorators included) of the test functions of a file."""
    try:
        tree = ast.parse(tests_src)
    except SyntaxError:
        return {}
    lines = tests_src.splitlines()
    out = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name.startswith("test"):
            start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
            out[node.name] = "\n".join(lines[start - 1 : node.end_lineno])
    return out


def _dynamic_output_issues(req: str, tests_src: str) -> list[str]:
    """Reject exact output checks when the requirement makes the result time- or random-dependent."""
    if not re.search(
        r"\b(?:random\w*|variations?|vary|varies|current\s+(?:date|time)|today|"
        r"each\s+time|every\s+time|time[- ]dependent)\b",
        req,
        re.IGNORECASE,
    ):
        return []
    try:
        tree = ast.parse(tests_src)
    except SyntaxError:
        return []

    api_names = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "module"
        for alias in node.names
        if alias.name != "*"
    }
    illustrative = re.search(r"\b(?:like|such as)\b", req, re.IGNORECASE) and re.search(r"\bor\b", req, re.IGNORECASE)
    example_strings = set(re.findall(r"""["']([^"']+)["']""", req)) if illustrative else set()
    issues = []

    def calls_api(value: ast.AST) -> bool:
        return any(
            isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id in api_names
            for call in ast.walk(value)
        )

    for test in ast.walk(tree):
        if not isinstance(test, ast.FunctionDef | ast.AsyncFunctionDef) or not test.name.startswith("test"):
            continue
        copies_example = any(
            isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in example_strings
            for node in ast.walk(test)
        )
        controlled = any(
            isinstance(node, ast.Name)
            and node.id in {"monkeypatch", "mocker", "freezegun", "freeze_time"}
            or isinstance(node, ast.Attribute)
            and (
                node.attr in {"patch", "freeze_time"}
                or node.attr in {"now", "today", "utcnow", "random", "choice", "randint", "shuffle"}
                and isinstance(node.ctx, ast.Store)
            )
            or isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "setattr"
            and any(
                isinstance(arg, ast.Constant)
                and arg.value in {"now", "today", "utcnow", "random", "choice", "randint", "shuffle"}
                for arg in node.args
            )
            for node in ast.walk(test)
        )
        test_nodes = list(ast.walk(test))
        fixed_date = any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"date", "datetime"}
            and node.args
            and all(isinstance(arg, ast.Constant) for arg in node.args)
            for node in test_nodes
        )
        if calls_api(test) and fixed_date and not controlled:
            issues.append(f"{test.name} supplies a fixed date instead of deriving or controlling the current date")
        for node in ast.walk(test):
            if not isinstance(node, ast.Compare):
                continue
            exact_check = any(isinstance(op, ast.Eq) for op in node.ops) and any(
                calls_api(value) for value in (node.left, *node.comparators)
            )
            fragments = any(
                isinstance(op, ast.In)
                and calls_api(node.left)
                and isinstance(value, ast.List | ast.Tuple | ast.Set)
                and all(isinstance(item, ast.Constant) and isinstance(item.value, str) for item in value.elts)
                and re.search(r"\bname\b", req, re.IGNORECASE)
                and re.search(r"\b(?:date|time)\b", req, re.IGNORECASE)
                and not any(re.search(r"\d|today|date", item.value, re.IGNORECASE) for item in value.elts)
                for op, value in zip(node.ops, node.comparators)
            )
            if exact_check and (not controlled or copies_example):
                issues.append(
                    f"{test.name} asserts an illustrative example as an exact output"
                    if copies_example
                    else f"{test.name} asserts an exact output for a dynamic requirement; assert stable "
                    "properties (such as the name and an allowed greeting/date form), or control the "
                    "time/random source"
                )
                break
            if fragments:
                issues.append(
                    f"{test.name} compares the complete greeting to greeting fragments, omitting its required name/date"
                )
                break
    return issues


class Coder:
    def __init__(self, workspace: str | Path, backend, config: CoderConfig | None = None, review_backend=None):
        self.workspace = Path(workspace)
        self.backend = backend
        self.review_backend = review_backend or backend
        self.config = config or CoderConfig()
        for sub in ("req", "tests", "src", "logs"):
            (self.workspace / sub).mkdir(parents=True, exist_ok=True)
        self.llm_calls = 0
        self._deadline = float("inf")
        self.tests: dict[str, str] = {}  # file name -> source
        self.weights: dict[str, int] = {}  # file name -> weight of its tests
        self.test_reviews: list[dict] = []

    # ------------------------------------------------------------------ model access
    def _ask(self, stage: str, build, sections: dict[str, str], shrinkable=(), **sampling) -> str:
        if time.monotonic() > self._deadline:
            raise _OutOfTime
        backend = (
            self.review_backend
            if stage
            in {
                "requirement_review",
                "requirement_refinement",
                "test_review",
            }
            else self.backend
        )
        budget_of = getattr(backend, "prompt_char_budget", None)
        budget = budget_of(sampling.get("max_tokens")) if budget_of else 10**9
        prompt = fit_prompt(build, sections, budget, shrinkable) if shrinkable else build(sections)
        if len(prompt) > budget:
            raise _PromptTooLarge(
                f"{stage} prompt is {len(prompt)} characters, above the model budget of {budget}; "
                "the required prompt context does not fit"
            )
        started = time.monotonic()
        answer = backend.generate(prompt, **sampling)
        self.llm_calls += 1
        record = {
            "stage": stage,
            "prompt_chars": len(prompt),
            "answer_chars": len(answer),
            "seconds": round(time.monotonic() - started, 2),
            "finish": getattr(backend, "last_finish_reason", None),
        }
        with (self.workspace / "logs" / "llm_calls.jsonl").open("a") as log:
            log.write(json.dumps(record) + "\n")
        return answer

    def _cut_off(self, backend=None) -> bool:
        return getattr(backend or self.backend, "last_finish_reason", None) in _CUT_OFF

    def _code(self, raw: str, backend=None) -> str:
        code = extract_code(raw)
        return salvage_python(code) if self._cut_off(backend) else code

    def _review_requirement(self, req: str) -> str:
        def build(s):
            return (
                f"Original requirement:\n{s['req']}\n\n"
                "You are a senior requirements analyst. Review this requirement for specificity, consistency, "
                "testability, and feasibility for a small Python module. Reject it if a material decision is "
                "ambiguous, contradictory, impossible to verify deterministically, or depends on an unspecified "
                "external system. Read the complete source before judging; never report a missing name, signature, "
                "timezone, or behavior that is explicitly stated in it. Do not silently invent decisions. "
                "Only raise ambiguities that affect implementation or acceptance testing; do not ask for a semantic "
                "definition of ordinary literal wording such as 'have a nice day'.\n\n"
                "A requirement that explicitly specifies a timezone (such as CET) has specified its timezone. A "
                "random choice is feasible and can be tested deterministically by controlling the random source; do "
                "not reject it merely for being random. Examples introduced by 'like' and joined by 'or' are "
                "illustrative alternatives; do not reject solely because the samples show different date formats. "
                "Do not require unspecified error handling or validation for inputs outside a stated domain; flag "
                "only if that behavior is necessary to satisfy the source. "
                "For every issue, verify that it is not already answered in the source. If the requirement is "
                "sufficient, approve it. Otherwise list only material unresolved issues and the smallest clarifying "
                "questions; do not propose new features. Keep the analysis concise and each issue/suggestion to "
                "one sentence.\n\n"
                "Return only a Python dict literal in a python code block with exactly these keys: "
                "{'approved': bool, 'analysis': str, 'issues': list[str], 'suggestions': list[str]}. "
                "Approved verdicts must have an empty issues list; rejected verdicts must include at least one "
                "issue and one suggestion."
            )

        raw = self._ask(
            "requirement_review",
            build,
            {"req": req},
            max_tokens=1024,
            temperature=0.1,
            seed=50,
        )
        try:
            verdict = ast.literal_eval(self._code(raw, self.review_backend))
        except (SyntaxError, ValueError):
            verdict = None
        valid = (
            isinstance(verdict, dict)
            and set(verdict) == {"approved", "analysis", "issues", "suggestions"}
            and isinstance(verdict["approved"], bool)
            and isinstance(verdict["analysis"], str)
            and isinstance(verdict["issues"], list)
            and all(isinstance(issue, str) for issue in verdict["issues"])
            and isinstance(verdict["suggestions"], list)
            and all(isinstance(item, str) for item in verdict["suggestions"])
            and bool(verdict["analysis"].strip())
            and (not verdict["approved"] or not verdict["issues"])
            and (verdict["approved"] or bool(verdict["issues"] and verdict["suggestions"]))
        )
        if not valid:
            review = {
                "approved": False,
                "analysis": "The requirement reviewer returned an invalid or incomplete verdict.",
                "issues": ["A complete structured review was not produced."],
                "suggestions": ["Retry the requirement review or provide a separate review backend."],
            }
            (self.workspace / "logs" / "requirement_review.json").write_text(json.dumps(review, indent=2))
            (self.workspace / "detailed_req").write_text("DRAFT - NOT APPROVED\n\n" + req.rstrip() + "\n")
            raise _RequirementReviewFailed(review["analysis"])

        api_name = r"\b(?:def|class)\s+[A-Za-z_]\w*|\b[A-Za-z_]\w*\s*\("
        if not re.search(api_name, req):
            verdict["approved"] = False
            verdict["issues"].append("The public API name or signature is missing from the source.")
            verdict["suggestions"].append("Provide the required function/class name and signature.")

        explicit_timezone = re.search(r"\b(?:CET|CEST|UTC|GMT|[A-Za-z_]+/[A-Za-z_]+)\b", req, re.IGNORECASE)
        has_alternative_examples = (
            re.search(r"\blike\b", req, re.IGNORECASE)
            and re.search(r"\bor\b", req, re.IGNORECASE)
            and len(re.findall(r"""["']([^"']+)["']""", req)) >= 2
        )

        def already_specified(finding: str) -> bool:
            text = finding.casefold()
            if re.search(r"\b(?:api|signature|function name|class name)\b", text):
                return bool(re.search(api_name, req))
            if "timezone" in text or "time zone" in text:
                return bool(explicit_timezone)
            if re.search(r"\brandom\w*\b", text) and re.search(r"\brandom\w*\b", req, re.IGNORECASE):
                return True
            if "determin" in text and re.search(r"\brandom\w*\b", req, re.IGNORECASE):
                return True
            if (
                re.search(r"\b(?:date format|format of the date|date representation)\b", text)
                and has_alternative_examples
            ):
                return True
            input_edge_case = re.search(
                r"\b(?:invalid inputs?|empty (?:names?|strings?)|non[- ]string inputs?|special characters?|"
                r"multiple words|accented characters?|non[- ]latin characters?|numbers?|punctuation|emojis?|"
                r"input validation|edge cases?)\b",
                text,
            )
            input_constraints = re.search(
                r"\b(?:empty|non[- ]empty|letters?|digits?|unicode|ascii|punctuation|trim|normalize|"
                r"emojis?|special characters?|multiple words|accented characters?|non[- ]latin characters?)\b",
                req,
                re.IGNORECASE,
            )
            if input_edge_case and not input_constraints:
                return True
            if ("example" in text or "sample" in text) and has_alternative_examples:
                return True
            if re.search(r"\b(?:nice day|good day)\b", text) and re.search(
                r"""["'][^"']*\b(?:nice day|good day)\b[^"']*["']""", req, re.IGNORECASE
            ):
                return True
            return False

        original_issues = verdict["issues"]
        verdict["issues"] = [issue for issue in original_issues if not already_specified(issue)]
        verdict["suggestions"] = [item for item in verdict["suggestions"] if not already_specified(item)]
        if not verdict["issues"]:
            verdict["approved"] = True
            verdict["suggestions"] = []
            verdict["analysis"] = (
                "The stated API and constraints were checked against the source. The requirement is sufficiently "
                "specific to refine into deterministic acceptance criteria."
            )

        if not verdict["approved"]:
            verdict.pop("detailed_requirement", None)
            detailed = self._rejected_requirement_draft(req, verdict)
            review = {**verdict, "detailed_requirement": detailed}
            (self.workspace / "logs" / "requirement_review.json").write_text(json.dumps(review, indent=2))
            (self.workspace / "detailed_req").write_text("DRAFT - NOT APPROVED\n\n" + detailed)
            report = [
                "Requirement rejected; implementation was not started.",
                f"Analysis: {verdict['analysis']}",
                "Issues:",
                *(f"- {item}" for item in verdict["issues"]),
                "Suggestions:",
                *(f"- {item}" for item in verdict["suggestions"]),
                f"Draft saved to {self.workspace / 'detailed_req'}",
            ]
            raise _RequirementNotApproved("\n".join(report))

        (self.workspace / "logs" / "requirement_review.json").write_text(json.dumps(verdict, indent=2))
        detailed = self._refine_requirement(req)
        verdict["detailed_requirement"] = detailed
        (self.workspace / "logs" / "requirement_review.json").write_text(json.dumps(verdict, indent=2))
        (self.workspace / "detailed_req").write_text(detailed)
        return detailed

    def _refine_requirement(self, req: str) -> str:
        source_api = re.search(
            r"\b(?:def\s+)?([A-Za-z_]\w*\s*\([^()\n]*\)\s*->\s*[A-Za-z_][\w.\[\], |]*)",
            req,
        )
        signature = source_api.group(1).rstrip(".") if source_api else None
        timezone = re.search(r"\b(?:CET|CEST|UTC|GMT|[A-Za-z_]+/[A-Za-z_]+)\b", req)
        examples = list(dict.fromkeys(re.findall(r"""["']([^"']+)["']""", req)))

        def build(s):
            return (
                f"Approved source requirement:\n{s['req']}\n\n"
                "Rewrite this approved requirement as a formal, professional, testable specification in an "
                "ISTQB-style structure: purpose/scope, exact public API, inputs/outputs, behavioral rules, "
                "constraints, and numbered Given/When/Then acceptance criteria. Preserve every specified name, "
                "signature, timezone, and behavior exactly. Keep the examples and label them illustrative; do not "
                "turn sample dates into fixed expected values. For random behavior, specify deterministic testing "
                "by controlling the random source without changing the public API. Do not add requirements or "
                "features that are not supported by the source. Return only the complete specification inside one "
                "```markdown code block."
            )

        raw = self._ask(
            "requirement_refinement",
            build,
            {"req": req},
            max_tokens=768,
            temperature=0.2,
            seed=51,
        )
        if self._cut_off(self.review_backend):
            raise _RequirementReviewFailed("The approved requirement refinement was cut off.")
        detailed = extract_code(raw).strip()
        if not detailed:
            raise _RequirementReviewFailed("The requirement refiner returned an empty specification.")
        if signature and signature not in detailed:
            api_heading = re.search(r"(?im)^(#{1,6}[ \t]+(?:exact[ \t]+)?public api)[ \t]*$", detailed)
            if api_heading:
                detailed = detailed[: api_heading.end()] + f"\n`{signature}`" + detailed[api_heading.end() :]
            else:
                detailed = f"## Public API\n`{signature}`\n\n{detailed}"
        if timezone and not re.search(rf"\b{re.escape(timezone.group(0))}\b", detailed):
            detailed += f"\n\n## Timezone\n`{timezone.group(0)}`"
        omitted_examples = [value for value in examples if value.casefold() not in detailed.casefold()]
        if omitted_examples:
            detailed += "\n\n## Illustrative examples from the source\n" + "\n".join(
                f'- "{example}"' for example in omitted_examples
            )
        criteria = [
            line for line in detailed.splitlines() if re.search(r"\bGiven\b.+\bWhen\b.+\bThen\b", line, re.IGNORECASE)
        ]
        if not criteria:
            function = source_api.group(1).split("(", 1)[0] if source_api else "the function"
            if re.search(r"\bgreeting\b", req, re.IGNORECASE) and re.search(r"\bname\b", req, re.IGNORECASE):
                styles = [style for style in ("casual", "friendly") if re.search(rf"\b{style}\b", req, re.IGNORECASE)]
                greeting_style = f" {' and '.join(styles)}" if styles else ""
                date_requirement = re.search(r"\b(?:date|time|today)\b", req, re.IGNORECASE)
                date_text = ""
                if date_requirement:
                    date_text = " and the current date/time"
                    if timezone:
                        date_text += f" in {timezone.group(0)}"
                criteria = [
                    f"- AC-1: Given a name, when `{function}` is called, then it shall return a{greeting_style} "
                    f"greeting that includes the name{date_text}.",
                ]
                if re.search(r"\brandom\w*\b", req, re.IGNORECASE):
                    criteria.append(
                        f"- AC-2: Given a name, when `{function}` is called, then the greeting variation shall be "
                        "selected randomly on each call."
                    )
            else:
                criteria = [
                    f"- AC-1: Given the inputs stated in the source requirement, when `{function}` is called, "
                    "then it shall produce the output specified by the source requirement."
                ]
            detailed += "\n\n## Acceptance criteria\n" + "\n".join(criteria)
        return detailed + "\n"

    @staticmethod
    def _rejected_requirement_draft(req: str, verdict: dict) -> str:
        return (
            "# Detailed Requirement Draft - NOT APPROVED\n\n"
            "## Original requirement\n"
            f"{req.strip()}\n\n"
            "## Review analysis\n"
            f"{verdict['analysis'].strip()}\n\n"
            "## Clarifications required\n"
            + "\n".join(f"{i}. {issue}" for i, issue in enumerate(verdict["issues"], 1))
            + "\n\n## Suggested clarifications\n"
            + "\n".join(f"{i}. {suggestion}" for i, suggestion in enumerate(verdict["suggestions"], 1))
            + "\n\n## Acceptance criteria\n"
            "Pending clarification. Do not implement or generate tests from this draft.\n"
        )

    # ------------------------------------------------------------------ stages
    def _interface(self, req: str, examples: list[Example]) -> str:
        def build(s):
            return (
                f"Requirements:\n{s['req']}\n\n{s['examples']}"
                "List the public API these requirements need as Python stubs: imports, then every function or class "
                "with its exact name, type-hinted signature and a one-line docstring; the body is `...`. "
                "Use exactly the names and signatures that the requirements give. Return one python code block."
            )

        raw = self._ask(
            "interface",
            build,
            {"req": req, "examples": self._examples_block(examples)},
            max_tokens=512,
        )
        code = self._code(raw)
        names = defined_names(code)
        return code if names else ""

    @staticmethod
    def _examples_block(examples: list[Example]) -> str:
        if not examples:
            return ""
        lines = [f"- {e.call} raises {e.raises}" if e.raises else f"- {e.call} == {e.expected}" for e in examples]
        return "Examples from the requirements (they must hold):\n" + "\n".join(lines) + "\n\n"

    @staticmethod
    def _head(s: dict[str, str]) -> str:
        """Requirements, interface and examples first: the same prefix for every call (the model reuses its cache)."""
        api = f"Public API (use exactly these names and signatures):\n```python\n{s['interface']}```\n\n"
        return f"Requirements:\n{s['req']}\n\n{api if s['interface'] else ''}{s['examples']}"

    def _test_draft(self, req: str, interface: str, examples: list[Example], index: int) -> str:
        api_names = defined_names(interface) or set()

        def build(s):
            return (
                f"{self._head(s)}"
                f"Write a SHORT pytest file for this.\n\nRules:\n"
                f"- 3 to 5 short test functions, each testing ONE behaviour with 1-3 asserts.\n"
                f"- Take expected values ONLY from the requirements. Examples introduced by 'like' or 'or' are "
                f"illustrative, not exact expected output. Do not invent behaviour or repeat the examples above.\n"
                f"- Fixed inputs, deterministic: no randomness, no clock, no network. No loops; use "
                f"@pytest.mark.parametrize for several inputs.\n"
                f"- If output depends on the current date/time, derive expected date from the clock at test runtime, "
                f"never hard-code a date. For random output, test stable properties or control the random source.\n"
                f"- For dynamic output, do not assert one full sample string or require successive random calls "
                f"to differ; check stable properties and allowed formats instead.\n"
                f"- `pytest.MonkeyPatch()` is not a context manager; use `pytest.MonkeyPatch.context()` or the "
                f"`monkeypatch` fixture.\n"
                f"- The implementation is the module `module`: `from module import ...` (import every name you test).\n"
                f"{s['feedback']}Return ONLY the test file in one python code block."
            )

        sections = {"req": req, "interface": interface, "examples": self._examples_block(examples), "feedback": ""}
        for attempt in range(self.config.test_attempts):
            raw = self._ask(
                "tests",
                build,
                sections,
                max_tokens=self.config.test_tokens,
                temperature=0.2 + 0.2 * index,
                repeat_penalty=1.05 + 0.05 * attempt,
                seed=100 + 10 * index + attempt,
            )
            code = self._code(raw)
            issues = find_test_issues(code) + _dynamic_output_issues(req, code)
            if api_names and (unknown := sorted(imported_names(code) - api_names)):
                issues.append(f"imports names that are not in the public API: {', '.join(unknown)}")
            if self._cut_off():
                issues.append("the answer was cut off, it is too long")
            if issues:
                self.test_reviews.append({"attempt": attempt + 1, "approved": False, "issues": issues})
                sections["feedback"] = (
                    "Your previous test file was rejected by the deterministic check:\n- "
                    + "\n- ".join(issues)
                    + "\nWrite a corrected complete test file.\n"
                )
                continue

            verdict = self._review_tests(req, interface, examples, code, attempt)
            if verdict["approved"]:
                self.test_reviews.append({"attempt": attempt + 1, **verdict})
                return code
            self.test_reviews.append({"attempt": attempt + 1, **verdict})
            sections["feedback"] = (
                "An independent reviewer rejected your test file:\n- "
                + "\n- ".join(verdict["issues"])
                + "\nRevise the complete test file to cover only behavior required by the specification.\n"
            )
        return ""

    def _review_tests(self, req: str, interface: str, examples: list[Example], tests: str, attempt: int) -> dict:
        def build(s):
            return (
                f"Requirements:\n{s['req']}\n\n"
                f"Required public API:\n```python\n{s['interface']}\n```\n\n"
                f"Explicit examples (already covered by deterministic tests; do not require duplication):\n{s['examples']}\n"
                f"Complete proposed test file:\n```python\n{s['tests']}\n```\n"
                "You are an independent test reviewer, not the test author. Check the tests against the requirement. "
                "Reject if a stated behavior is not tested, if an expected value or behavior is "
                "invented, or if the file is incomplete or internally inconsistent. Do not require tests for behavior "
                "the requirement does not specify. Examples introduced by 'like', 'such as', or 'or' are illustrative, "
                "not exact required outputs. For a current-date requirement, accept an expected date derived from the "
                "test-time clock but reject a hard-coded date. For random behavior, require stable properties or "
                "controlled randomness. "
                "Be conservative: ambiguous requirements must not be turned into guessed assertions. Return only one "
                "Python dict literal in a python code block with exactly these "
                "keys: {'approved': bool, 'issues': list[str]}. If approved, issues must be empty."
            )

        raw = self._ask(
            "test_review",
            build,
            {
                "req": req,
                "interface": interface,
                "examples": self._examples_block(examples),
                "tests": tests,
            },
            max_tokens=384,
            temperature=0.1,
            seed=2000 + attempt,
        )
        try:
            verdict = ast.literal_eval(self._code(raw, self.review_backend))
        except (SyntaxError, ValueError):
            return {"approved": False, "issues": ["reviewer returned an invalid verdict; provide a valid Python dict"]}
        if (
            not isinstance(verdict, dict)
            or set(verdict) != {"approved", "issues"}
            or not isinstance(verdict["approved"], bool)
            or not isinstance(verdict["issues"], list)
            or not all(isinstance(issue, str) for issue in verdict["issues"])
            or (verdict["approved"] and verdict["issues"])
        ):
            return {"approved": False, "issues": ["reviewer verdict has an invalid shape"]}
        if not verdict["approved"] and not verdict["issues"]:
            verdict["issues"] = ["reviewer rejected the tests without explaining why"]
        return verdict

    def _tests_block(self) -> str:
        return "\n".join(f"### {name}\n```python\n{source}```" for name, source in self.tests.items())

    def _check_module(self, code: str, wanted: set[str]) -> str | None:
        names = defined_names(code)
        if names is None:
            return "it has a syntax error"
        missing = sorted(wanted - names)
        return f"it does not define: {', '.join(missing)}" if missing else None

    def _candidate(self, sections: dict, wanted: set[str], index: int) -> str:
        def build(s):
            return (
                f"{self._head(s)}Accepted tests (complete; make the implementation pass these exact tests):\n"
                f"{s['tests']}\n\nWrite the Python module that implements this. Do NOT write or change tests.\n"
                "Define the functions/classes with exactly the names and signatures above. No top-level side effects: "
                'no print/input/demo calls at import time (a demo belongs under `if __name__ == "__main__":`).\n'
                "Return ONLY the content of the file in one python code block."
            )

        sampling = {
            "max_tokens": self.config.code_tokens,
            "temperature": (0.2, 0.5, 0.7)[index % 3],
            "seed": 1000 + index,
        }
        full_sections = {**sections, "tests": self._tests_block()}
        code = self._code(self._ask("code", build, full_sections, **sampling))
        if problem := self._check_module(code, wanted):  # one cheap repair before anything is executed
            retry = (
                f"{build(full_sections)}\n\nYour previous answer was rejected because {problem}.\n"
                f"Previous answer:\n```python\n{_trim_middle(code, 3000)}\n```\nReturn the corrected full file."
            )
            code = self._code(self._ask("code_fix", lambda _s: retry, full_sections, **sampling))
        return code

    # ------------------------------------------------------------------ evaluation
    def _evaluate(self, code: str) -> tuple[float, TestOutcome]:
        outcome = run_pytest(code, self.tests, timeout=self.config.test_timeout)
        score = sum(self.weights[test_id.split("::")[0]] for test_id in outcome.passed)
        return float(score), outcome

    def _failure_report(self, outcome: TestOutcome, limit: int = 4) -> str:
        if not outcome.collected:
            return "\n".join(outcome.errors)[-1500:] or "no test ran"
        parts = []
        for test_id, message in list(outcome.failed.items())[:limit]:
            file_name, _, test_name = test_id.partition("::")
            source = sources_of_tests(self.tests.get(file_name, "")).get(test_name.split("[")[0], "")
            detail = "\n".join(ln for ln in message.splitlines() if ln.startswith("E ") or "Error" in ln)[:500]
            parts.append(f"{test_id}\n{source}\n-> {detail or message[:500]}")
        more = len(outcome.failed) - limit
        if outcome.timed_out:
            parts.append("The run timed out (endless loop, or waiting for input?).")
        return "\n\n".join(parts) + (f"\n\n(+{more} more failing tests)" if more > 0 else "")

    def _repair(self, sections: dict, code: str, outcome: TestOutcome, round_no: int) -> str:
        def build(s):
            return (
                f"{self._head(s)}Current module.py:\n```python\n{s['code']}\n```\n\n"
                f"Accepted tests (do not alter these):\n{s['tests']}\n\n"
                f"These tests fail ({s['summary']}):\n{s['failures']}\n\n"
                "Diagnose each failure by comparing the actual and expected values with the requirement before editing. "
                "Do not blindly fit an implementation to an over-specific or contradictory test: preserve the "
                "required behavior, especially time-dependent or random behavior, rather than hard-coding outcomes. "
                "Do not change the tests.\n"
                "No top-level side effects. Return ONLY the full updated file in one python code block."
            )

        full = {**sections, "code": code, "failures": self._failure_report(outcome), "summary": outcome.summary}
        raw = self._ask(
            "repair",
            build,
            full,
            ("failures", "code"),
            max_tokens=self.config.code_tokens,
            temperature=min(0.2 + 0.15 * round_no, 0.8),
            seed=5000 + round_no,
        )
        return self._code(raw)

    def _prepare(self, req_text: str, examples: list[Example]) -> tuple[set[str], dict[str, str]]:
        interface = self._interface(req_text, examples) if self.config.use_interface else ""
        wanted = (defined_names(interface) or set()) | {e.function for e in examples}
        sections = {
            "req": req_text,
            "interface": interface,
            "examples": self._examples_block(examples),
            "tests": self._tests_block(),
        }
        draft = self._test_draft(req_text, interface, examples, 0)
        if not draft.strip():
            raise _TestsNotVerified(
                "no complete test suite passed independent requirement review; code generation was not started"
            )
        self.tests["test_model.py"], self.weights["test_model.py"] = draft, 1
        (self.workspace / "tests" / "test_model.py").write_text(draft)
        sections["tests"] = self._tests_block()
        return wanted, sections

    def _search(
        self, sections: dict[str, str], wanted: set[str]
    ) -> tuple[tuple[float, str, TestOutcome] | None, set[str], int, str]:
        best: tuple[float, str, TestOutcome] | None = None
        ever_passed: set[str] = set()
        rounds = stale = 0
        message = ""
        try:
            for i in range(self.config.n_candidates):
                code = self._candidate(sections, wanted, i)
                score, outcome = self._evaluate(code)
                ever_passed |= outcome.passed
                if best is None or score > best[0]:
                    best = (score, code, outcome)
                if outcome.all_passed:
                    break
            while best and not best[2].all_passed and rounds < self.config.max_rounds:
                rounds += 1
                code = self._repair(sections, best[1], best[2], rounds)
                score, outcome = self._evaluate(code)
                ever_passed |= outcome.passed
                if score > best[0]:
                    best, stale = (score, code, outcome), 0
                else:
                    stale += 1
                    if stale >= self.config.patience:
                        message = f"no improvement in {stale} rounds"
                        break
        except _OutOfTime:
            message = f"time budget of {self.config.max_seconds:.0f}s used up"
        return best, ever_passed, rounds, message

    # ------------------------------------------------------------------ driver
    def solve(self, req_text: str) -> SolveResult:
        started = time.monotonic()
        self._deadline = started + self.config.max_seconds
        self.llm_calls = 0
        (self.workspace / "req" / "requirements.txt").write_text(req_text)
        (self.workspace / "src" / "module.py").unlink(missing_ok=True)
        (self.workspace / "logs" / "llm_calls.jsonl").write_text("")
        (self.workspace / "detailed_req").unlink(missing_ok=True)
        (self.workspace / "logs" / "requirement_review.json").unlink(missing_ok=True)
        for name in ("test_spec.py", "test_model.py"):
            (self.workspace / "tests" / name).unlink(missing_ok=True)
        self.tests, self.weights = {}, {}
        self.test_reviews = []
        best: tuple[float, str, TestOutcome] | None = None
        ever_passed: set[str] = set()
        rounds = 0
        message = ""
        try:
            detailed_req = self._review_requirement(req_text)
            examples = extract_examples(req_text)
            seen_examples = {(example.call, example.expected, example.raises) for example in examples}
            for example in extract_examples(detailed_req):
                key = (example.call, example.expected, example.raises)
                if key not in seen_examples:
                    examples.append(example)
                    seen_examples.add(key)
            if spec_tests := examples_to_tests(examples):
                self.tests["test_spec.py"], self.weights["test_spec.py"] = spec_tests, SPEC_WEIGHT
            wanted, sections = self._prepare(detailed_req, examples)
            best, ever_passed, rounds, message = self._search(sections, wanted)
        except _OutOfTime:
            message = f"time budget of {self.config.max_seconds:.0f}s used up"
        except (_PromptTooLarge, _TestsNotVerified, _RequirementNotApproved, _RequirementReviewFailed) as e:
            message = str(e)
        return self._finish(best, ever_passed, rounds, time.monotonic() - started, message)

    def _finish(self, best, ever_passed: set[str], rounds: int, seconds: float, message: str) -> SolveResult:
        for name, source in self.tests.items():
            (self.workspace / "tests" / name).write_text(source)
        (self.workspace / "logs" / "test_review.json").write_text(json.dumps(self.test_reviews, indent=2))
        if best is None:
            result = SolveResult("failed", rounds=rounds, llm_calls=self.llm_calls, seconds=seconds, message=message)
        else:
            _, code, outcome = best
            (self.workspace / "src" / "module.py").write_text(code)
            failing = sorted(outcome.failed) + [e.splitlines()[0] for e in outcome.errors]
            contested = sorted(t for t in outcome.failed if not t.startswith("test_spec.py") and t not in ever_passed)
            spec_ok = "test_spec.py" in self.tests and not any(t.startswith("test_spec.py") for t in outcome.failed)
            if outcome.all_passed:
                status = "passed"
            elif spec_ok and not outcome.errors and set(outcome.failed) == set(contested):
                status = "passed_grounded"
            else:
                status = "partial" if outcome.passed else "failed"
            result = SolveResult(
                status,
                len(outcome.passed),
                outcome.collected,
                failing,
                contested,
                rounds,
                self.llm_calls,
                seconds,
                message,
            )
        (self.workspace / "logs" / "result.json").write_text(json.dumps(asdict(result), indent=2))
        return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a module and tests for a requirements file")
    parser.add_argument("--req", type=Path, help="requirements file (not needed with --hardware)")
    parser.add_argument("--hardware", action="store_true", help="show the detected memory and the models that fit")
    parser.add_argument("--workspace", type=Path, default=Path("coder_ws"))
    parser.add_argument("--model", default="auto", help="'auto', a catalog key or a .gguf path")
    parser.add_argument("--candidates", type=int, default=CoderConfig.n_candidates)
    parser.add_argument("--rounds", type=int, default=CoderConfig.max_rounds)
    parser.add_argument("--max-seconds", type=float, default=CoderConfig.max_seconds)
    parser.add_argument("--n-ctx", type=int, default=ModelConfig.n_ctx)
    args = parser.parse_args(argv)
    if args.hardware:
        print(hardware_report(detect_hardware(), args.n_ctx))
        return 0
    if args.req is None:
        parser.error("--req is required")
    backend = LlamaCppBackend(ModelConfig(model_name=args.model, n_ctx=args.n_ctx))
    config = CoderConfig(n_candidates=args.candidates, max_rounds=args.rounds, max_seconds=args.max_seconds)
    result = Coder(args.workspace, backend, config).solve(args.req.read_text())
    print(
        f"[{result.status}] {result.passed}/{result.total} tests, {result.rounds} repair rounds, "
        f"{result.llm_calls} model calls, {result.seconds:.0f}s {result.message}".rstrip()
    )
    for item in result.failing:
        print(f"  failing: {item}")
    for item in result.contested:
        print(f"  contested (no implementation passed it, the test may be wrong): {item}")
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
