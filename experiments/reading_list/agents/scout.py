"""Goal: deliver candidates. Chooses the source, works around failing ones, and digs up the papers that others cite."""

from collections import Counter
from datetime import date, timedelta
from functools import partial

from experiments.reading_list.bus import Agent, Message
from experiments.reading_list.config import Settings
from experiments.reading_list.models import Paper
from experiments.reading_list.sources import S2_FIELDS, SemanticScholar, SourceError, parse_s2
from experiments.reading_list.store import Store

# preference per kind of search
ORDER = {"newest": ("arxiv", "semantic_scholar", "openalex"), "influential": ("semantic_scholar", "openalex")}


class Scout(Agent):
    name = "scout"

    def __init__(self, sources: list, store: Store, settings: Settings, today: date):
        super().__init__()
        self.sources = {s.name: s for s in sources}
        self.store, self.settings, self.today = store, settings, today
        self.failures: Counter = Counter()  # consecutive failures per source
        self.errors: list[str] = []
        self.used: Counter = Counter()

    @property
    def s2_has_key(self) -> bool:
        return getattr(self.sources.get("semantic_scholar"), "has_key", False)

    def order(self, kind: str) -> tuple[str, ...]:
        """Without a key Semantic Scholar refuses often; keep it for what only it can do: references."""
        names = ORDER[kind]
        if self.s2_has_key:
            return names
        return tuple(sorted(names, key=lambda n: n == "semantic_scholar"))

    def healthy(self, name: str) -> bool:
        return name in self.sources and self.failures[name] < 2

    def _call(self, name: str, what: str, action):
        """Run one request; after two failures in a row the source is not asked again in this run."""
        try:
            result = action()
        except SourceError as e:
            self.failures[name] += 1
            self.errors.append(f"{what}: {e}")
            if self.failures[name] == 2:
                self.note(f"{name} keeps failing ({e}); not using it any more in this run")
            return None
        self.failures[name] = 0
        return result

    def _keep(self, papers: list[Paper]) -> list[str]:
        ids = [self.store.upsert(p) for p in papers if p.title]
        return list(dict.fromkeys(ids))

    def on_need(self, message: Message) -> None:
        area, kind, queries = (message.body[k] for k in ("area", "kind", "queries"))
        days = self.settings.newest_days * (2 if message.body.get("widen") else 1)
        since = self.today - timedelta(days=days)
        found: list[str] = []
        answered = False
        for query in queries[:2]:
            for name in self.order(kind):
                if not self.healthy(name):
                    continue
                search = partial(self.sources[name].search, query, kind, self.settings.fetch_per_query, since)
                papers = self._call(name, f"{kind} '{query}'", search)
                if papers is None:
                    continue
                answered = True
                if papers:
                    self.used[name] += 1
                    found += self._keep(papers)
                    break  # one source answering this query is enough
        found = list(dict.fromkeys(found))
        if found:
            self.note(f"{len(found)} {kind} candidates for '{area}'")
            if kind == "newest" and self.s2_has_key:  # new papers have few citations: not worth a keyless request
                self._add_citations(found)
            self._add_abstracts(found)
            self.send("analyst", "candidates", area=area, kind=kind, ids=found)
        elif answered and not message.body.get("widen"):
            self.send("profiler", "query_failed", area=area, kind=kind, queries=queries)
        else:
            self.note(f"no {kind} candidates for '{area}'")

    def _add_citations(self, ids: list[str]) -> None:
        s2: SemanticScholar | None = self.sources.get("semantic_scholar")
        if not s2 or not self.healthy(s2.name):
            return
        papers = [p for p in map(self.store.paper, ids) if p.arxiv_id and p.citations is None]
        records = self._call(
            s2.name, "citation counts", lambda: s2.batch([f"ARXIV:{p.arxiv_id}" for p in papers], S2_FIELDS)
        )
        self._keep([parse_s2(r) for r in records or []])

    def _add_abstracts(self, ids: list[str]) -> None:
        """Semantic Scholar withholds many abstracts; arXiv has them for its own papers."""
        arxiv = self.sources.get("arxiv")
        if not arxiv or not self.healthy(arxiv.name):
            return
        missing = [p.arxiv_id for p in map(self.store.paper, ids) if p.arxiv_id and not p.abstract]
        if missing:
            self._keep(self._call(arxiv.name, "missing abstracts", partial(arxiv.by_ids, missing[:50])) or [])

    def on_snowball(self, message: Message) -> None:
        """References shared by several good papers are the field's standard reading."""
        s2: SemanticScholar | None = self.sources.get("semantic_scholar")
        if not s2:
            self.note("Semantic Scholar is not available, cannot follow references")
            return
        self.failures[s2.name] = 0  # a rate limit passes: earlier refusals do not rule this out
        for area, ids in message.body["seeds"].items():
            if not self.healthy(s2.name):
                break
            keys = [
                f"ARXIV:{p.arxiv_id}" if p.arxiv_id else p.s2_id or f"DOI:{p.doi}"
                for p in map(self.store.paper, ids)
                if p and (p.arxiv_id or p.s2_id or p.doi)
            ]
            records = self._call(s2.name, "references", partial(s2.batch, keys, "references.paperId"))
            if not records:
                continue
            counts = Counter(ref["paperId"] for r in records for ref in r.get("references") or [] if ref.get("paperId"))
            shared = [pid for pid, n in counts.most_common(30) if n >= 2]
            details = self._call(s2.name, "referenced papers", partial(s2.batch, shared, S2_FIELDS))
            if not details:
                continue
            details.sort(key=lambda d: (-counts[d["paperId"]], -(d.get("citationCount") or 0)))
            found = self._keep([parse_s2(d) for d in details[:15]])
            self._add_abstracts(found)
            self.note(f"{len(found)} papers are cited by several of the best '{area}' candidates")
            self.send("analyst", "candidates", area=area, kind="foundation", ids=found)
