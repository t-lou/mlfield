"""A compact prompt from prioritized sections: the model never sees the history, only what matters now."""

from dataclasses import dataclass


@dataclass
class Section:
    title: str
    text: str
    priority: int  # smaller = more important
    keep_end: bool = False  # logs: the end matters


def _cut(text: str, limit: int, keep_end: bool) -> str:
    mark = "\n...[omitted; read the file or log for more]...\n"
    if len(text) <= limit:
        return text
    room = max(limit - len(mark), 0)
    if keep_end:
        return mark + text[len(text) - room :]
    return text[:room] + mark


def build(sections: list[Section], budget: int, tail: str) -> str:
    """Sections in the given order, shortened or dropped from the least important one until they fit. ``tail``
    (the question and the tool list) is never cut."""
    present = [s for s in sections if s.text.strip()]
    room = budget - len(tail) - sum(len(s.title) + 6 for s in present)
    granted: dict[int, int] = {}
    for index, section in sorted(enumerate(present), key=lambda item: item[1].priority):
        granted[index] = min(len(section.text), max(room, 0))
        room -= granted[index]
    parts = [
        f"## {s.title}\n{_cut(s.text, granted[i], s.keep_end)}"
        for i, s in enumerate(present)
        if granted[i] >= 80 or granted[i] >= len(s.text) > 0
    ]
    return "\n\n".join([*parts, tail])
