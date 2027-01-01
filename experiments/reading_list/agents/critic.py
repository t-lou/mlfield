"""Goal: nothing wrong reaches the user. Checks the draft and sends each problem to the agent that can fix it."""

import hashlib
import re
from datetime import date

from experiments.reading_list.agents.analyst import CARD_VERSION, CHECK_VERSION
from experiments.reading_list.bus import USER, Agent, Message
from experiments.reading_list.config import Settings
from experiments.reading_list.llm import LLM, STR, obj
from experiments.reading_list.models import Profile, title_key
from experiments.reading_list.store import Store

NUMBER = re.compile(r"(?<![\w.-])\d+(?:[.,]\d+)*(?![\w-])")


def numbers(text: str) -> set[str]:
    """Numbers claimed in a text: free-standing ones, not the 1 in "ImageNet-1k"."""
    return {n.replace(",", "") for n in NUMBER.findall(text)}


def digits(text: str) -> set[str]:
    """Every number written anywhere in a source, so that "5-shot" supports "5 shots"."""
    return {n.replace(",", "") for n in re.findall(r"\d+(?:[.,]\d+)*", text)}


class Critic(Agent):
    name = "critic"

    def __init__(self, llm: LLM, store: Store, settings: Settings, today: date):
        super().__init__()
        self.llm, self.store, self.settings, self.today = llm, store, settings, today
        self.profile: Profile | None = None
        self.round = 0

    def on_profile(self, message: Message) -> None:
        self.profile = Profile.from_dict(message.body["profile"])

    def check_card(self, item: dict) -> str:
        """Problem with one summary, or '' if it holds."""
        paper = self.store.paper(item["id"])
        card = self.store.get("card", f"{item['id']}|{CARD_VERSION}")
        if not card or card["by"] != "model":
            return ""  # sentences copied from the abstract
        text = f"{card['summary']} {card['contribution']}"
        invented = numbers(text) - digits(f"{paper.title} {paper.abstract}")
        if invented:
            return f"numbers not in the abstract: {', '.join(sorted(invented))}"
        key = f"{item['id']}|{CHECK_VERSION}|{hash_text(text)}"
        verdict = self.store.get("verdict", key)
        if verdict is None:
            answer = self.llm.ask(
                f"ABSTRACT: {paper.abstract[:2500]}\n\nSUMMARY: {text}\n\n"
                "unsupported: copy, word for word, the part of the SUMMARY that the ABSTRACT contradicts or does not "
                "say. A rewording of the abstract is fine. If nothing is wrong, answer with an empty string.",
                obj(unsupported=STR),
                max_tokens=200,
            )
            if answer is None:
                return ""
            verdict = answer
            self.store.put("verdict", key, verdict)
        # a small model's bare "no" is not evidence: it has to point at words that are really in the summary
        quoted = words(verdict["unsupported"])
        return f"unsupported: {verdict['unsupported']}" if len(quoted) >= 8 and quoted in words(text) else ""

    def review(self, items: list[dict], overviews: dict[str, str], text: str) -> tuple[list, list, list]:
        """(duplicate ids, [(item, problem)] for cards, areas whose overview must go)."""
        duplicates, seen = [], set()
        for item in items:
            paper = self.store.paper(item["id"])
            key = title_key(paper.title)
            if key in seen or f"id:{paper.id} " not in text:
                duplicates.append(item["id"])
            seen.add(key)
        cards = [(item, problem) for item in items if (problem := self.check_card(item))]
        bad = []
        for area, overview in overviews.items():
            source = " ".join(
                f"{self.store.paper(i['id']).title} {self.store.paper(i['id']).abstract}"
                for i in items
                if i["area"] == area
            )
            if overview and numbers(overview) - digits(source):
                bad.append(area)
        return duplicates, cards, bad

    def on_draft(self, message: Message) -> None:
        items, overviews, text = (message.body[k] for k in ("items", "overviews", "text"))
        self.round += 1
        duplicates, cards, bad = self.review(items, overviews, text)
        problems = len(duplicates) + len(cards) + len(bad)
        self.note(f"review round {self.round}: {problems} problems")
        if problems:
            # once the model had its chances, every remaining fix is a rule that cannot fail: the loop ends
            last = self.round > self.settings.review_rounds
            for item, problem in cards:
                attempt = 99 if last else self.round
                self.send("analyst", "revise_card", id=item["id"], area=item["area"], problem=problem, attempt=attempt)
            if duplicates:
                self.send("curator", "drop", ids=duplicates, reason="duplicate or missing entry")
            else:  # the Analyst's messages are delivered first, so the Writer sees the new cards
                self.send("writer", "revise", drop_overviews=bad)
            return
        gaps = [a.name for a in self.profile.areas if not any(i["area"] == a.name for i in items)]
        review = [f"Review: {self.round} round(s)."]
        if gaps:
            review.append("No new paper for: " + ", ".join(gaps) + ".")
        self.send(
            USER, "report", text=text + "\n## Review notes\n\n" + " ".join(review) + "\n", ids=[i["id"] for i in items]
        )


def words(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def hash_text(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:12]
