"""Goal: one reading card per paper and one relevance judgement per paper and interest, never made twice."""

import re

from experiments.reading_list.agents.curator import balanced, quotas
from experiments.reading_list.bus import Agent, Message
from experiments.reading_list.config import Settings
from experiments.reading_list.llm import INT, LLM, STR, obj
from experiments.reading_list.models import Area, Paper, Profile
from experiments.reading_list.store import Store

CARD_VERSION = "1"
CHECK_VERSION = 2  # bump when the review changes: summaries it had rejected are then written again
FILLER = {"a", "an", "and", "for", "from", "in", "of", "on", "the", "to", "via", "with", "learning", "based"}
KINDS = ["method", "survey", "benchmark", "dataset", "system", "analysis", "other"]
CARD = {"summary": STR, "contribution": STR, "type": {"type": "string", "enum": KINDS}}
JUDGE = {"relevance": INT, "why": STR}


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text) if s]


def overlap(paper: Paper, area: Area) -> float:
    """Share of the area's keywords found in title (counted double) and abstract."""
    title, abstract = paper.title.lower(), paper.abstract.lower()
    words = {w for k in area.keywords for w in k.split()}
    words = (words - FILLER) or words
    if not words:
        return 0.0
    hits = sum(
        2 * bool(re.search(rf"\b{re.escape(w)}", title)) + bool(re.search(rf"\b{re.escape(w)}", abstract))
        for w in words
    )
    return min(1.0, hits / (len(words) * 1.5))


def extractive_card(paper: Paper) -> dict:
    parts = sentences(paper.abstract)
    rest = parts[1:]  # the first sentence is the summary already
    claim = next((s for s in rest if re.match(r"(?i)(we|this (paper|work))\b", s)), rest[-1] if rest else "")
    kind = "survey" if re.search(r"(?i)\b(survey|review)\b", paper.title) else "other"
    return {
        "summary": parts[0] if parts else "No abstract available.",
        "contribution": claim,
        "type": kind,
        "by": "rules",
    }


class Analyst(Agent):
    name = "analyst"

    def __init__(self, llm: LLM, store: Store, settings: Settings):
        super().__init__()
        self.llm, self.store, self.settings = llm, store, settings
        self.profile: Profile | None = None
        self.stats = {"analysed": 0, "reused": 0}

    def on_profile(self, message: Message) -> None:
        self.profile = Profile.from_dict(message.body["profile"])

    def _cached(self, kind: str, key: str) -> dict | None:
        """A rule-made entry is replaced once a model is available."""
        hit = self.store.get(kind, key)
        if hit and self.llm.available:
            outdated = hit["by"] == "abstract" and hit.get("check") != CHECK_VERSION
            if hit["by"] == "rules" or outdated:
                return None
        return hit

    def keys(self, pid: str, area: Area) -> tuple[str, str]:
        return f"{pid}|{CARD_VERSION}", f"{pid}|{area.key()}|{self.profile.key()}"

    def _interest(self, area: Area) -> str:
        return (
            f"READER: {self.profile.background[:400]}\nGOALS: {'; '.join(self.profile.goals)[:300]}\n"
            f"ALREADY KNOWS: {'; '.join(self.profile.known)[:200]}\n"
            f"INTEREST: {area.name} ({', '.join(area.keywords)})"
        )

    def _prompt(self, paper: Paper, area: Area, judge: bool, card: bool, feedback: str) -> str:
        """Everything that repeats comes first, so llama.cpp can reuse its work on that prefix for the next paper."""
        prompt = ""
        if judge:
            prompt += self._interest(area) + (
                "\nrelevance: 0-5, how useful this paper is for this reader (5 = must read, 0 = off topic; at most 1 "
                "for a paper the reader already knows). why: one sentence addressed to the reader.\n"
            )
        if card:
            prompt += (
                "summary: at most 2 sentences, plain words. contribution: one sentence, what is new. "
                f"type: one of {KINDS}. Use only numbers that appear in the abstract.\n"
            )
        return prompt + f"\nTITLE: {paper.title}\nABSTRACT: {paper.abstract[:2500] or '(none)'}{feedback}"

    def assess(self, pid: str, area: Area, feedback: str = "") -> bool:
        """Make sure card and judgement exist. True if a model call or rule had to produce one."""
        card_key, judge_key = self.keys(pid, area)
        card = None if feedback else self._cached("card", card_key)
        judge = self._cached("judge", judge_key)
        if card and judge:
            return False
        paper = self.store.paper(pid)
        fields = {**({} if card else CARD), **({} if judge else JUDGE)}
        prompt = self._prompt(paper, area, not judge, not card, feedback)
        answer = self.llm.ask(prompt, obj(**fields), max_tokens=450)
        if not card:
            made = {k: answer[k] for k in CARD} | {"by": "model"} if answer else extractive_card(paper)
            self.store.put("card", card_key, made)
        if not judge:
            if answer:
                made = {"relevance": min(5, max(0, answer["relevance"])), "why": answer["why"], "by": "model"}
            else:
                score = overlap(paper, area)
                matched = [k for k in area.keywords if k in (paper.title + " " + paper.abstract).lower()][:4]
                made = {
                    "relevance": round(5 * score),
                    "why": "Mentions " + ", ".join(matched or [area.name]) + ".",
                    "by": "rules",
                }
            self.store.put("judge", judge_key, made)
        return True

    def _relevant(self, pid: str, area: Area, kind: str) -> bool:
        """Relevant and usable: the Curator takes an older "influential" paper only if others cite it."""
        if kind == "influential" and (self.store.paper(pid).citations or 0) < 20:
            return False
        return self.store.get("judge", self.keys(pid, area)[1])["relevance"] >= self.settings.min_relevance

    def _enough(self, area: Area, kind: str) -> int:
        """This area's share of the section, plus a few spares to choose from."""
        weights = balanced({a.name: a.weight for a in self.profile.areas})
        return quotas(weights, getattr(self.settings, f"n_{kind}"))[area.name] + self.settings.spare_per_batch

    def on_candidates(self, message: Message) -> None:
        area = self.profile.area(message.body["area"])
        kind = message.body["kind"]
        papers = [self.store.paper(pid) for pid in message.body["ids"]]
        papers = [p for p in papers if not self.store.is_read(p.id)]
        if not self.settings.include_listed:
            papers = [p for p in papers if not self.store.is_listed(p.id)]
        if kind != "foundation":  # cheap pre-selection; referenced papers were chosen by citations already
            if kind == "newest":
                papers.sort(key=lambda p: p.published, reverse=True)  # the newer one wins a tie below
            papers.sort(key=lambda p: (-overlap(p, area), -(p.citations or 0)))
        done, relevant, new = [], 0, []
        for paper in papers:  # what is known already costs nothing and counts first
            card_key, judge_key = self.keys(paper.id, area)
            if self._cached("card", card_key) and self._cached("judge", judge_key):
                self.stats["reused"] += 1
                done.append(paper.id)
                relevant += self._relevant(paper.id, area, kind)
            elif paper.abstract:
                new.append(paper)
        enough = self._enough(area, kind)
        limit = self.settings.analyze_per_batch + (self.settings.extra_newest if kind == "newest" else 0)
        for paper in new[:limit]:
            if relevant >= enough:
                break  # the list cannot take more from this batch, save the model calls
            self.assess(paper.id, area)
            self.stats["analysed"] += 1
            done.append(paper.id)
            relevant += self._relevant(paper.id, area, kind)
        self.note(f"assessed {len(done)} {kind} papers for '{area.name}'")
        if done:
            self.send("curator", "assessed", area=area.name, kind=kind, ids=done)

    def on_revise_card(self, message: Message) -> None:
        """The Critic found a claim the abstract does not support."""
        pid, area = message.body["id"], self.profile.area(message.body["area"])
        paper = self.store.paper(pid)
        if message.body["attempt"] == 1 and self.llm.available:
            self.assess(pid, area, feedback=f" A previous version was rejected: {message.body['problem']}")
        else:
            self.store.put(
                "card", self.keys(pid, area)[0], extractive_card(paper) | {"by": "abstract", "check": CHECK_VERSION}
            )
            self.note(f"replaced the summary of '{paper.title[:60]}' by sentences from its abstract")
