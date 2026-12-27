"""Requirement analysis: turn a short requirement into a specification the later stages can work from.

It does not gate. A small model asked "is this clear enough?" answers with the instructions of its own prompt and
rejects requirements a developer would simply implement. So the model writes the specification, fills the gaps with
assumptions and lists them, and the user corrects the requirement if an assumption is wrong. Facts that can be read
from the source (signature, time zone, quoted examples, "this is a script") are added without the model.
"""

import re

SPEC_LIMIT = 3500  # characters of the model's specification that later prompts carry
MIN_WORDS = 4

PROMPT = """Requirement:
{req}

You are a software analyst. Write a short, concrete specification of this requirement for the developer and the tester.
Do not ask questions and do not reject it: where something is left open, choose the simplest reasonable behaviour and
list that choice under Assumptions. Do not add features.

Use exactly these headings:
## Purpose
## Public API
(Python signatures with type hints, one per line, each in backticks)
## Behaviour
(numbered rules R1, R2, ...: input, then the observable result)
## Errors
(each failure case and exactly what happens)
## Assumptions
(one short line per choice you made)

Keep it under 40 lines. Write plain markdown."""


def is_script(req: str) -> bool:
    return bool(re.search(r"\b(?:script|command[- ]line|CLI)\b", req, re.IGNORECASE))


def reads_files(req: str) -> bool:
    return bool(re.search(r"\bfiles?\b", req, re.IGNORECASE)) and bool(
        re.search(r"\b(?:pars\w+|read\w*|load\w*|analy[sz]\w+|summar\w+)\b", req, re.IGNORECASE)
    )


def has_task(req: str) -> bool:
    return len(re.findall(r"[^\W\d_]{2,}", req)) >= MIN_WORDS


def strip_fence(answer: str) -> str:
    """The specification without the code fence that models like to put around markdown."""
    text = answer.strip()
    opening = re.match(r"```(?:markdown|md)?[ \t]*\n", text)
    if opening:
        text = text[opening.end() :].rstrip()
        text = text.removesuffix("```").rstrip()
    return text


def assumptions_of(spec: str) -> list[str]:
    section = re.search(r"(?ims)^#+\s*Assumptions\b[^\n]*\n(.*?)(?=^#+\s|\Z)", spec)
    if not section:
        return []
    lines = [re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", ln).strip() for ln in section.group(1).splitlines()]
    return [ln for ln in lines if ln and ln.lower().rstrip(".") not in ("none", "n/a")][:8]


def script_contract(req: str) -> list[str]:
    """One fixed convention for command line programs, so that tests and code agree on it."""
    if not is_script(req):
        return []
    argument = "the input file path" if reads_files(req) else "the command line arguments"
    return [
        f"`main(argv: list[str] | None = None) -> int` is the entry point; argv holds {argument}",
        "results are printed to stdout; main returns 0 on success",
        "on a failure main prints a warning with the reason and returns 1; it does not raise",
    ]


def specification(req: str, spec: str, example: str) -> str:
    """The text that every later stage reads: the source first, because it has the last word."""
    spec = spec[:SPEC_LIMIT].rstrip()
    parts = [f"## Original requirement (authoritative)\n{req.strip()}"]
    if spec:
        parts.append(spec)
    signature = re.search(r"\b(?:def\s+)?([A-Za-z_]\w*\s*\([^()\n]*\)\s*->\s*[A-Za-z_][\w.\[\], |]*)", req)
    if signature and signature.group(1).rstrip(". ") not in spec:
        parts.append(f"## Required signature\n`{signature.group(1).rstrip('. ')}`")
    if contract := script_contract(req):
        parts.append("## Script conventions\n" + "\n".join(f"- {line}" for line in contract))
    if example:
        parts.append(f"## Example of a valid input file (written by the model)\n```\n{example.rstrip()}\n```")
    return "\n\n".join(parts) + "\n"
