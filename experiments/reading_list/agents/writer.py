"""Goal: a report that is quick to act on. Writes from the cached cards only."""

from datetime import date

from experiments.reading_list.agents.analyst import CARD_VERSION
from experiments.reading_list.agents.curator import SECTIONS
from experiments.reading_list.bus import Agent, Message
from experiments.reading_list.config import Settings
from experiments.reading_list.llm import LLM, STR, obj
from experiments.reading_list.models import Paper, Profile
from experiments.reading_list.store import Store

HEADINGS = {
    "foundation": ("1. Foundations", "Cited by several of the strongest candidates. Read in this order."),
    "influential": ("2. Influential", "Relevant and well cited."),
    "newest": ("3. Newest", "Recent work; citation counts say little yet."),
}


def md(text: str) -> str:
    """Paper text inside markdown: one line, no HTML, no link syntax."""
    return " ".join(str(text).split()).replace("<", "&lt;").replace("[", "(").replace("]", ")")


def authors(paper: Paper) -> str:
    names = [a for a in paper.authors if a]
    return ", ".join(names[:3]) + (" et al." if len(names) > 3 else "")


class Writer(Agent):
    name = "writer"

    def __init__(self, llm: LLM, store: Store, settings: Settings, today: date):
        super().__init__()
        self.llm, self.store, self.settings, self.today = llm, store, settings, today
        self.profile: Profile | None = None
        self.items: list[dict] = []
        self.overviews: dict[str, str] = {}

    def on_profile(self, message: Message) -> None:
        self.profile = Profile.from_dict(message.body["profile"])

    def card(self, item: dict) -> dict:
        return self.store.get("card", f"{item['id']}|{CARD_VERSION}") or {
            "summary": "",
            "contribution": "",
            "type": "other",
        }

    def _overview_key(self, area: str) -> str:
        return f"{area}|{'|'.join(sorted(i['id'] for i in self.items if i['area'] == area))}"

    def _overview(self, area: str) -> str:
        items = [i for i in self.items if i["area"] == area]
        if len(items) < 2:
            return ""
        lines = "\n".join(f"- {self.store.paper(i['id']).title}: {self.card(i)['summary'][:300]}" for i in items[:8])
        key = self._overview_key(area)
        cached = self.store.get("overview", key)
        if cached:
            return cached["text"]
        answer = self.llm.ask(
            f"Papers on '{area}':\n{lines}\n\noverview: 2-3 sentences on the common directions in these papers. "
            "Do not add facts or numbers that are not above.",
            obj(overview=STR),
            max_tokens=300,
        )
        if not answer:
            return ""
        self.store.put("overview", key, {"text": answer["overview"]})
        return answer["overview"]

    def entry(self, item: dict, number: int) -> str:
        paper, card = self.store.paper(item["id"]), self.card(item)
        facts = [authors(paper), paper.published, md(paper.venue)]
        if paper.citations is not None:
            facts.append(f"{paper.citations} citations")
        facts += [card.get("type", "other"), f"relevance {item['relevance']}/5", item["area"]]
        lines = [
            f"- [ ] **{number}. [{md(paper.title)}]({paper.url.replace(' ', '%20').replace(')', '%29')})** "
            f"<!-- id:{paper.id} -->",
            f"  <br>{md(' · '.join(f for f in facts if f))}",
            f"  <br>*Why you:* {md(item['why'])}",
            f"  <br>{md(card['summary'])}",
        ]
        if card.get("contribution"):
            lines.append(f"  <br>*New:* {md(card['contribution'])}")
        return "\n".join(lines)

    def render(self) -> str:
        p = self.profile
        out = [f"# Reading list, {self.today.isoformat()}", "", "## What I understood about you", ""]
        if p.background:
            out.append(md(p.background))
        if p.goals:
            out.append("\nGoals: " + md("; ".join(p.goals)))
        out += ["", "| Area | Weight | Searched for |", "| --- | --- | --- |"]
        out += [f"| {md(a.name)} | {a.weight}/5 | {md(', '.join(a.queries))} |" for a in p.areas]
        out += ["", "Tick `[x]` on what you have read; the next run will pick that up.", ""]
        if not self.items:
            out += ["## No new papers", "", "Nothing relevant and new was found this time.", ""]
        else:
            top = sorted(self.items, key=lambda i: -i["score"])[:3]
            out += ["## Start with these", ""]
            out += [f"- {md(self.store.paper(i['id']).title)}" for i in top] + [""]
        number = 0
        for section in SECTIONS:
            items = [i for i in self.items if i["section"] == section]
            if not items:
                continue
            title, intro = HEADINGS[section]
            out += [f"## {title}", "", intro, ""]
            for item in items:
                number += 1
                out += [self.entry(item, number), ""]
        overviews = {a: t for a, t in self.overviews.items() if t}
        if overviews:
            out += ["## Directions by area", "", "Written by the local model from the summaries above.", ""]
            out += [f"**{md(a)}.** {md(t)}\n" for a, t in overviews.items()]
        selected = {i["id"] for i in self.items}
        backlog = [self.store.paper(pid) for pid in self.store.backlog() if pid not in selected]
        if backlog:
            out += ["## Still open from earlier reports", ""]
            out += [f"- [ ] [{md(b.title)}]({b.url}) <!-- id:{b.id} -->" for b in backlog[:20]]
            if len(backlog) > 20:
                out.append(f"\n{len(backlog) - 20} more are in the cache.")
            out.append("")
        return "\n".join(out)

    def on_selection(self, message: Message) -> None:
        self.items = message.body["items"]
        self.overviews = {a.name: self._overview(a.name) for a in self.profile.areas}
        self.send("critic", "draft", text=self.render(), items=self.items, overviews=self.overviews)

    def on_revise(self, message: Message) -> None:
        for area in message.body.get("drop_overviews", []):
            self.overviews.pop(area, None)
            self.store.put("overview", self._overview_key(area), {"text": ""})
        self.note("rewrote the draft after the review")
        self.send("critic", "draft", text=self.render(), items=self.items, overviews=self.overviews)
