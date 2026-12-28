"""Whether a scene has ground or walls is decided by the words of the description, never by the model.

Without such a word the objects stand alone: no floor, no room, nothing that was not asked for.
"""

import re

_ROOM = r"rooms?|indoors?|kitchen|bedroom|bathroom|office|hallway|living ?room|interior (?:scene|design|space)"
_WALL = r"walls?"
_GROUND = (
    r"ground|floor|outdoors?|outside|grass|lawn|field|forest|woods|garden|yard|meadow|sand|beach|snow|street|road|"
    r"river|stream|lake|pond|mountain|hill|park|landscape|courtyard|path"
)


def _has(words: str, text: str) -> bool:
    return re.search(rf"\b(?:{words})\b", text) is not None


def environment_from(description: str, mode: str = "auto", has_strips: bool = False) -> tuple[str, list[str]]:
    """``(setting, wall sides)``. ``mode``: "auto", or force "studio", "ground" or "indoor"."""
    text = description.lower()
    if mode == "studio":
        return "studio", []
    if mode == "ground":
        return "ground", []
    if mode == "indoor" or _has(_ROOM, text):
        return "indoor", ["back", "left", "right"]
    if _has(_WALL, text):  # only the walls that were mentioned
        sides = [s for s in ("back", "left", "right") if _has(rf"{s} (?:{_WALL})", text)]
        return "indoor", sides or ["back"]
    if has_strips or _has(_GROUND, text):
        return "ground", []
    return "studio", []
