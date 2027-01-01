"""Data passed between the agents."""

import hashlib
import re
from dataclasses import asdict, dataclass, field


def title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", title.lower())[:160]


def normalize_arxiv_id(value: str | None) -> str | None:
    if not value:
        return None
    match = re.search(r"(\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(v\d+)?$", value.strip())
    return match.group(1) if match else None


@dataclass
class Paper:
    title: str
    abstract: str = ""
    authors: list[str] = field(default_factory=list)
    published: str = ""  # YYYY-MM-DD, or YYYY when nothing better is known
    arxiv_id: str | None = None
    doi: str | None = None
    s2_id: str | None = None
    url: str = ""
    venue: str = ""
    citations: int | None = None
    influential_citations: int | None = None
    id: str = ""  # assigned by the store

    def __post_init__(self):
        self.title = " ".join((self.title or "").split())
        self.abstract = " ".join((self.abstract or "").split())
        if self.doi:
            self.doi = self.doi.lower().removeprefix("https://doi.org/")
            if self.doi.startswith("10.48550/arxiv."):
                self.arxiv_id = self.arxiv_id or self.doi.removeprefix("10.48550/arxiv.")
        self.arxiv_id = normalize_arxiv_id(self.arxiv_id)
        if self.arxiv_id:
            self.url = f"https://arxiv.org/abs/{self.arxiv_id}"
        elif not self.url and self.doi:
            self.url = f"https://doi.org/{self.doi}"

    def new_id(self) -> str:
        if self.arxiv_id:
            return f"arxiv:{self.arxiv_id}"
        if self.doi:
            return f"doi:{self.doi}"
        return "title:" + hashlib.sha1(title_key(self.title).encode()).hexdigest()[:12]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Area:
    name: str
    weight: int  # 1..5
    queries: list[str]
    keywords: list[str]

    def key(self) -> str:
        """Identity for cached relevance judgements: changes when the interest itself changes."""
        text = "|".join([self.name.lower(), *sorted(k.lower() for k in self.keywords)])
        return hashlib.sha1(text.encode()).hexdigest()[:12]


@dataclass
class Profile:
    areas: list[Area]
    background: str = ""
    goals: list[str] = field(default_factory=list)
    known: list[str] = field(default_factory=list)

    def key(self) -> str:
        text = "|".join([self.background, *self.goals, *self.known])
        return hashlib.sha1(text.encode()).hexdigest()[:12]

    def area(self, name: str) -> Area:
        return next(a for a in self.areas if a.name == name)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Profile":
        return cls(**{**data, "areas": [Area(**a) for a in data["areas"]]})
