"""Goal: understand what the user needs, and keep the search terms useful."""

import hashlib
import re

from experiments.reading_list.bus import Agent, Message
from experiments.reading_list.llm import INT, LLM, STR, arr, obj
from experiments.reading_list.models import Area, Profile
from experiments.reading_list.store import Store

SCHEMA = obj(
    background=STR,
    goals=arr(STR),
    known=arr(STR),
    areas=arr(obj(name=STR, weight=INT, queries=arr(STR), keywords=arr(STR))),
)
STOPWORDS = set(
    ["a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "do", "for", "from", "have", "i", "in", "into", "is", "it", "its", "like", "m", "me", "more", "my", "of", "on", "or", "our", "so", "some", "such", "that", "the", "their", "them", "then", "there", "these", "they", "this", "to", "use", "used", "using", "want", "was", "we", "what", "when", "which", "who", "will", "with", "would", "also", "about", "work", "working", "works", "interested", "interest", "learn", "learning", "research", "researcher", "engineer", "currently", "years", "year", "new", "recent", "papers", "paper", "especially", "mainly", "focus", "focused", "experience", "background", "goal", "goals"]
)
PROFILE_VERSION = "2"


def plain(text: str) -> str:
    """Search words as papers write them: small models like to answer with identifiers_like_this."""
    return " ".join(str(text).replace("_", " ").replace('"', " ").split())


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-zA-Z][a-zA-Z0-9-]*", text) if w.lower() not in STOPWORDS and len(w) > 1]


def heuristic_profile(text: str, max_areas: int) -> Profile:
    """Without a model: take an ``interests:`` line if there is one, otherwise one area per line or sentence."""
    listed = re.search(r"^\s*(?:research )?interests?\s*[:=]\s*(.+)$", text, re.IGNORECASE | re.MULTILINE)
    if listed:
        chunks = re.split(r"[;,]", listed.group(1))
    else:
        chunks = re.split(r"\n+|(?<=[.!?])\s+", text)
    areas = []
    for chunk in chunks:
        words = _words(chunk)[:6]
        if len(words) < (1 if listed else 2):
            continue
        name = " ".join(words[:4])
        if any(a.name.lower() == name.lower() for a in areas):
            continue
        areas.append(Area(name, 3, [" ".join(words[:3])], [w.lower() for w in words]))
        if len(areas) == max_areas:
            break
    if not areas:
        raise ValueError("the profile has no usable text; describe your interests in a few sentences")
    return Profile(areas=areas, background=" ".join(text.split())[:600])


def clean_profile(data: dict, max_areas: int) -> Profile | None:
    areas = []
    for raw in data["areas"]:
        name = plain(raw["name"])
        queries = [" ".join(plain(q).split()[:5]) for q in raw["queries"] if plain(q)]
        if queries:  # the name of the area is the most reliable search there is
            queries = list({q.lower(): q for q in [" ".join(name.split()[:5]), *queries] if q}.values())[:3]
        if not name or not queries or any(a.name.lower() == name.lower() for a in areas):
            continue
        keywords = [plain(k).lower() for k in raw["keywords"] if plain(k)][:10] or _words(name.lower())
        areas.append(Area(name, min(5, max(1, raw["weight"])), queries, keywords))
    areas = sorted(areas, key=lambda a: -a.weight)[:max_areas]
    if not areas:
        return None
    return Profile(areas, data["background"].strip(), data["goals"][:5], data["known"][:10])


class Profiler(Agent):
    name = "profiler"

    def __init__(self, llm: LLM, store: Store, max_areas: int = 4):
        super().__init__()
        self.llm, self.store, self.max_areas = llm, store, max_areas
        self.profile: Profile | None = None
        self.reformulated: dict[str, int] = {}

    def analyze(self, text: str) -> Profile:
        key = hashlib.sha1(f"{PROFILE_VERSION}|{self.max_areas}|{text}".encode()).hexdigest()
        cached = self.store.get("profile", key)
        if cached and (cached["by"] == "model" or not self.llm.available):
            self.note("same self-description as before, reusing its analysis")
            return Profile.from_dict(cached["profile"])
        prompt = (
            f"Analyze this self-description. Give at most {self.max_areas} distinct research areas the person wants to "
            "read about. For each: a short name, weight 1-5 (importance to the person), 2 search queries of 2-4 words "
            "as used in paper titles, and 4-8 lowercase keywords. Write names, queries and keywords as ordinary words "
            "separated by spaces. Areas are research topics: limits such as hardware or little data are goals, "
            "not areas or queries. Also: background (one sentence), goals, and "
            "known (topics or papers they say they already know). Only use what the text says.\n\n"
            f"SELF-DESCRIPTION:\n{text[: self.llm.prompt_chars()]}"
        )
        data = self.llm.ask(prompt, SCHEMA, max_tokens=900)
        profile = clean_profile(data, self.max_areas) if data else None
        by = "model" if profile else "rules"
        profile = profile or heuristic_profile(text, self.max_areas)
        self.store.put("profile", key, {"by": by, "profile": profile.to_dict()})
        if by == "rules":
            self.note("no model answer, derived the interests with simple rules (check them in the report)")
        return profile

    def on_start(self, message: Message) -> None:
        self.profile = self.analyze(message.body["text"])
        self.note("areas: " + "; ".join(f"{a.name} ({a.weight}/5)" for a in self.profile.areas))
        for to in ("analyst", "curator", "writer", "critic"):
            self.send(to, "profile", profile=self.profile.to_dict())
        for area in self.profile.areas:
            for kind in ("newest", "influential"):
                self.send("scout", "need", area=area.name, kind=kind, queries=area.queries)

    def on_query_failed(self, message: Message) -> None:
        """The Scout found nothing: try other words, at most twice per area and kind."""
        area = self.profile.area(message.body["area"])
        kind, tried = message.body["kind"], message.body["queries"]
        slot = f"{area.name}|{kind}"
        attempt = self.reformulated.get(slot, 0)
        if attempt >= 2:
            self.note(f"giving up on {kind} papers for '{area.name}'")
            return
        self.reformulated[slot] = attempt + 1
        answer = self.llm.ask(
            f"These paper searches for the area '{area.name}' found nothing: {tried}. "
            "Give 2 broader search queries of 2-3 common words.",
            obj(queries=arr(STR)),
            max_tokens=200,
        )
        offered = [" ".join(plain(q).split()[:4]) for q in (answer or {}).get("queries", [])]
        queries = [q for q in offered if q and q not in tried]
        if not queries:  # shorten the words we have
            words = area.name.split() if attempt == 0 else area.keywords
            queries = [" ".join(words[:2])]
        self.note(f"rephrased the {kind} search for '{area.name}': {queries}")
        self.send("scout", "need", area=area.name, kind=kind, queries=queries[:2])
