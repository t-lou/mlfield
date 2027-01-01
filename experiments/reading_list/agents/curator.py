"""Goal: a balanced, ordered list. Asks for more when an area is thin, then ranks and selects."""

import math
from datetime import date

from experiments.reading_list.bus import Agent, Message
from experiments.reading_list.config import Settings
from experiments.reading_list.models import Paper, Profile
from experiments.reading_list.store import Store

SECTIONS = ("foundation", "influential", "newest")


def age_days(paper: Paper, today: date) -> int:
    text = paper.published
    try:
        when = date.fromisoformat(text) if len(text) == 10 else date(int(text[:4]), 7, 1)
    except ValueError:
        return 3650
    return max(0, (today - when).days)


def influence(paper: Paper, today: date) -> float:
    """0..1 from citations per year, so that a strong paper of last year can compete with an old classic."""
    if not paper.citations:
        return 0.0
    per_year = paper.citations / max(1.0, age_days(paper, today) / 365)
    value = math.log1p(per_year) / math.log1p(1000)
    bonus = 0.1 if (paper.influential_citations or 0) >= 20 else 0.0
    return min(1.0, value + bonus)


def score(paper: Paper, relevance: int, weight: int, section: str, today: date) -> float:
    fresh = math.exp(-age_days(paper, today) / 180)
    signal = 0.8 * fresh + 0.2 * influence(paper, today) if section == "newest" else influence(paper, today)
    return (0.6 * relevance / 5 + 0.4 * signal) * (0.7 + 0.06 * weight)


def quotas(weights: dict[str, int], total: int) -> dict[str, int]:
    """Split ``total`` slots by weight (largest remainder)."""
    whole = sum(weights.values()) or 1
    exact = {k: total * w / whole for k, w in weights.items()}
    result = {k: int(v) for k, v in exact.items()}
    for key in sorted(exact, key=lambda k: -(exact[k] - result[k]))[: total - sum(result.values())]:
        result[key] += 1
    return result


def balanced(weights: dict[str, int]) -> dict[str, int]:
    """Weights 5 and 2 become 8 and 5: important areas get more, none gets crowded out."""
    return {k: w + 3 for k, w in weights.items()}


def share_out(items: list[dict], weights: dict[str, int], total: int) -> list[dict]:
    """Give the slots one by one to the area that is furthest behind its share. ``items`` are best first."""
    queues = {area: [i for i in items if i["area"] == area] for area in weights}
    taken = dict.fromkeys(weights, 0)
    picked = []
    while len(picked) < total and any(queues.values()):
        area = min((a for a in queues if queues[a]), key=lambda a: ((taken[a] + 1) / weights[a], -weights[a]))
        picked.append(queues[area].pop(0))
        taken[area] += 1
    return picked


class Curator(Agent):
    name = "curator"

    def __init__(self, store: Store, settings: Settings, today: date):
        super().__init__()
        self.store, self.settings, self.today = store, settings, today
        self.profile: Profile | None = None
        self.seen: dict[tuple[str, str], str] = {}  # (area, paper id) -> kind of search that found it first
        self.rejected: set[str] = set()
        self.widened = self.snowballed = self.selected = False

    def on_profile(self, message: Message) -> None:
        self.profile = Profile.from_dict(message.body["profile"])

    def on_assessed(self, message: Message) -> None:
        for pid in message.body["ids"]:
            key = (message.body["area"], pid)
            if message.body["kind"] == "foundation" or key not in self.seen:
                self.seen[key] = message.body["kind"]

    def _judgement(self, pid: str, area_name: str) -> dict:
        area = self.profile.area(area_name)
        return self.store.get("judge", f"{pid}|{area.key()}|{self.profile.key()}") or {"relevance": 0, "why": ""}

    def _section(self, paper: Paper, kind: str) -> str | None:
        old = age_days(paper, self.today) > self.settings.newest_days
        if kind == "foundation":
            return "foundation" if old else "newest"
        widened = kind == "newest" and age_days(paper, self.today) <= 2 * self.settings.newest_days
        if not old or widened:
            return "newest"
        # an old paper belongs in the list only if others cite it
        return "influential" if (paper.citations or 0) >= 20 else None

    def pool(self) -> list[dict]:
        """All relevant, not yet read papers, each under the area it fits best."""
        best: dict[str, dict] = {}
        for (area, pid), kind in self.seen.items():
            paper = self.store.paper(pid)
            if pid in self.rejected or self.store.is_read(pid):
                continue
            if not self.settings.include_listed and self.store.is_listed(pid):
                continue
            judge = self._judgement(pid, area)
            section = self._section(paper, kind)
            if judge["relevance"] < self.settings.min_relevance or section is None:
                continue
            item = {
                "id": pid,
                "area": area,
                "section": section,
                "relevance": judge["relevance"],
                "why": judge["why"],
                "score": score(paper, judge["relevance"], self.profile.area(area).weight, section, self.today),
            }
            if pid not in best or item["score"] > best[pid]["score"]:
                best[pid] = item
        return sorted(best.values(), key=lambda i: (-i["score"], i["id"]))

    def select(self) -> list[dict]:
        pool = self.pool()
        weights = balanced({a.name: a.weight for a in self.profile.areas})
        chosen: list[dict] = []
        for section in SECTIONS:
            items = [i for i in pool if i["section"] == section]
            picked = share_out(items, weights, getattr(self.settings, f"n_{section}"))
            if section == "foundation":  # reading order: oldest first
                picked.sort(key=lambda i: self.store.paper(i["id"]).published)
            else:
                picked.sort(key=lambda i: -i["score"])
            chosen += picked
        return chosen

    def _thin(self) -> list[tuple[str, str]]:
        pool = self.pool()
        need = {"newest": self.settings.min_newest_per_area, "influential": self.settings.min_influential_per_area}
        return [
            (a.name, kind)
            for a in self.profile.areas
            for kind, minimum in need.items()
            if sum(i["area"] == a.name and i["section"] == kind for i in pool) < minimum
        ]

    def _publish(self) -> None:
        chosen = self.select()
        self.note("selected " + ", ".join(f"{sum(i['section'] == s for i in chosen)} {s}" for s in SECTIONS))
        self.selected = True
        self.send("writer", "selection", items=chosen)

    def on_idle(self) -> None:
        """Runs when no work is in flight: everything asked for so far has arrived."""
        if self.profile is None or self.selected:
            return
        if not self.widened:
            self.widened = True
            thin = self._thin()
            for area, kind in thin:
                self.note(f"too few {kind} papers for '{area}', asking for a wider search")
                # one short keyword per query: every term of a query must match, so fewer terms find more
                queries = [" ".join(k.split()[:2]) for k in self.profile.area(area).keywords[:2]]
                self.send("scout", "need", area=area, kind=kind, queries=queries, widen=True)
            if thin:
                return
        if not self.snowballed:
            self.snowballed = True
            pool = self.pool()
            seeds = {a.name: [i["id"] for i in pool if i["area"] == a.name][:8] for a in self.profile.areas}
            seeds = {k: v for k, v in seeds.items() if len(v) >= 2}
            if seeds:
                self.send("scout", "snowball", seeds=seeds)
                return
        self._publish()

    def on_drop(self, message: Message) -> None:
        self.rejected.update(message.body["ids"])
        self.note(f"removed {len(message.body['ids'])} entries on the Critic's request: {message.body['reason']}")
        self._publish()
