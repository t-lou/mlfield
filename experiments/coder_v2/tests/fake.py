"""A scripted model: answers are chosen by what the controller asks for, so tests need no weights."""

import json
import re

from experiments.coder_v2.model import Reply


def action(tool: str, **args) -> str:
    return json.dumps({"tool": tool, "args": args})


def block(code: str, language: str = "python") -> str:
    return f"```{language}\n{code.rstrip()}\n```"


def fix(search: str, replace: str) -> str:
    return f"<<<<<<< SEARCH\n{search}\n=======\n{replace}\n>>>>>>> REPLACE"


class FakeModel:
    """``plan``: planned paths. ``files``: path -> content. ``actions``: replies to "choose the next action",
    ``contents``: replies to the second step of a write or patch. ``report``: the analysis findings."""

    def __init__(
        self,
        plan=(),
        files=None,
        tests="",
        actions=(),
        contents=(),
        report=None,
        on_call=None,
    ):
        self.plan, self.files, self.tests = list(plan), files or {}, tests
        self.actions, self.contents, self.report = list(actions), list(contents), report
        self.on_call, self.prompts = on_call, []

    def context_chars(self, max_tokens: int) -> int:
        return 60_000

    def generate(self, prompt, *, max_tokens, temperature, schema=None, seed=0) -> Reply:
        self.prompts.append(prompt)
        if self.on_call:
            self.on_call(len(self.prompts))
        return Reply(self._answer(prompt), "stop", 0.0, len(prompt) // 4, 10)

    def _answer(self, prompt: str) -> str:
        if "Choose the ONE next action" in prompt:
            return self.actions.pop(0) if self.actions else action("finish", summary="done")
        if "Plan the " in prompt:
            return json.dumps(
                {
                    "files": [{"path": p, "purpose": "part"} for p in self.plan],
                    "summary": "s",
                }
            )
        if found := re.search(r"Write the complete file `([^`]+)`", prompt):
            return block(self.files.get(found.group(1), ""))
        if "Write at most 4 short pytest tests" in prompt:
            return block(self.tests) if self.tests else "I cannot"
        if "Write the analysis." in prompt:
            return json.dumps(self.report or {"summary": "done", "findings": []})
        if "<<<<<<< SEARCH" in prompt or "complete new content of" in prompt:
            return self.contents.pop(0) if self.contents else "nothing"
        return "nothing"
