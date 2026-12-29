"""Post-processing of model answers that is independent of what was asked."""

import re

_FENCE = re.compile(r"```[a-zA-Z0-9_+-]*[ \t]*\n(.*?)```", re.DOTALL)


def is_degenerate(text: str, repeats: int = 6) -> bool:
    """The answer ends in the same (non-trivial) line repeated ``repeats`` times: a loop that will never end."""
    lines = [ln.strip() for ln in text.splitlines()[-repeats - 1 :]]
    return len(lines) > repeats and len(set(lines[-repeats:])) == 1 and len(lines[-1]) > 8


def extract_code(text: str) -> str:
    """Return the code of the longest markdown fence, or the stripped text if there is none."""
    blocks = _FENCE.findall(text)
    if blocks:
        return max(blocks, key=len).strip() + "\n"
    # unterminated fence (answer cut off by max_tokens): drop the opening line
    stripped = re.sub(r"^\s*```[a-zA-Z0-9_+-]*[ \t]*\n", "", text)
    return stripped.strip() + "\n"


def _string_end(text: str, start: int) -> int:
    """Index of the quote closing the JSON string opened at ``start`` (``len(text)`` if it is never closed)."""
    escaped = False
    for i in range(start + 1, len(text)):
        if escaped:
            escaped = False
        elif text[i] == "\\":
            escaped = True
        elif text[i] == '"':
            return i
    return len(text)


def _object_end(text: str, start: int) -> int | None:
    """End (exclusive) of the balanced ``{...}`` starting at ``start``, or None if it is cut off."""
    depth, i = 0, start
    while i < len(text):
        c = text[i]
        if c == '"':
            i = _string_end(text, i)
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return None


def extract_json(text: str) -> str:
    """The first balanced ``{...}`` of an answer, without reasoning blocks and markdown around it."""
    text = re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.DOTALL)
    start = text.find("{")
    if start < 0:
        raise ValueError("the answer contains no JSON object")
    end = _object_end(text, start)
    if end is None:
        raise ValueError("the JSON object is cut off; answer more briefly")
    return text[start:end]
