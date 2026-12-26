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


def extract_json(text: str) -> str:
    """The first balanced ``{...}`` of an answer, without reasoning blocks and markdown around it."""
    text = re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.DOTALL)
    start = text.find("{")
    if start < 0:
        raise ValueError("the answer contains no JSON object")
    depth, in_string, escaped = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                in_string = False
        elif c == '"':
            in_string = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    raise ValueError("the JSON object is cut off; answer more briefly")
