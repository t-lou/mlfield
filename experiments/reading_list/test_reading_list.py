"""Offline tests: the APIs are replaced by canned answers in their documented formats, the model by a script."""

import http.client
import json
import re
import urllib.error
import urllib.parse
from datetime import date

import pytest

from experiments.reading_list.agents.critic import digits, numbers
from experiments.reading_list.agents.curator import balanced, quotas, share_out
from experiments.reading_list.agents.profiler import clean_profile, heuristic_profile
from experiments.reading_list.config import Settings
from experiments.reading_list.llm import LLM, STR, obj
from experiments.reading_list.main import run
from experiments.reading_list.models import Paper
from experiments.reading_list.sources import (
    Arxiv,
    Http,
    OpenAlex,
    SemanticScholar,
    SourceError,
    parse_arxiv,
    parse_openalex,
)
from experiments.reading_list.store import Store

TODAY = date(2027, 1, 1)
PROFILE = "I build perception models.\nInterests: masked image modeling; object detection"


def arxiv_feed(entries):
    body = "".join(
        f"<entry><id>http://arxiv.org/abs/{i}v1</id><title>{t}</title><summary>{a}</summary>"
        f"<published>{d}T00:00:00Z</published><author><name>A. Author</name></author></entry>"
        for i, t, a, d in entries
    )
    return f'<feed xmlns="http://www.w3.org/2005/Atom">{body}</feed>'


def s2_record(pid, arxiv, title, cites, day="2022-03-01", abstract=True):
    text = f"We study {title.lower()}. We propose a method for masked image modeling and object detection."
    return {
        "paperId": pid,
        "title": title,
        "abstract": text if abstract else None,
        "publicationDate": day,
        "citationCount": cites,
        "influentialCitationCount": cites // 20,
        "authors": [{"name": "B. Writer"}],
        "externalIds": {"ArXiv": arxiv},
        "venue": "CVPR",
    }


NEW = [
    (
        "2612.00001",
        "Fast masked image modeling for object detection",
        "We propose masked image modeling for object detection.",
        "2026-12-01",
    ),
    (
        "2611.00002",
        "Sparse masked image modeling of scenes",
        "We present a masked image modeling method for object detection.",
        "2026-11-01",
    ),
]
CLASSIC = [
    s2_record("s1", "2111.00001", "Masked autoencoders for masked image modeling", 5000),
    s2_record("s2", "2005.00002", "End to end object detection with transformers", 9000, "2020-05-26"),
]
ROOT = s2_record(
    "root",
    "1706.00003",
    "Attention for object detection and masked image modeling",
    90000,
    "2017-06-12",
    abstract=False,
)


class Web:
    """Fake transport for all three APIs."""

    def __init__(self, dead=()):
        self.urls, self.dead = [], dead

    def __call__(self, url, data, headers, timeout):
        self.urls.append(url)
        parsed = urllib.parse.urlparse(url)
        if parsed.hostname in self.dead:
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", {}, None)
        if parsed.hostname == "export.arxiv.org":
            ids = urllib.parse.parse_qs(parsed.query).get("id_list")
            if ids:
                return arxiv_feed(
                    [(ids[0], ROOT["title"], "We introduce attention for object detection.", "2017-06-12")]
                )
            return arxiv_feed(NEW)
        if parsed.hostname == "api.openalex.org":
            return json.dumps({"results": []})
        if parsed.path.endswith("/search/bulk"):
            return json.dumps({"data": CLASSIC})
        wanted = json.loads(data)["ids"]
        known = {r["paperId"]: r for r in [*CLASSIC, ROOT]}
        if "references" in urllib.parse.unquote(parsed.query):
            return json.dumps([{"references": [{"paperId": "root"}]} for _ in wanted])
        return json.dumps([known.get(i) for i in wanted])


class Model:
    """Answers by the fields the schema asks for."""

    def __init__(self, invent_number=False):
        self.prompts, self.invent = [], invent_number

    def generate(self, prompt, response_format=None, **_):
        self.prompts.append(prompt)
        fields = response_format["schema"]["properties"]
        if "areas" in fields:
            area = {
                "name": "Masked image modeling",
                "weight": 5,
                "queries": ["masked image modeling"],
                "keywords": ["masked", "image", "detection"],
            }
            return json.dumps({"background": "Perception engineer.", "goals": [], "known": [], "areas": [area]})
        answer = {}
        if "relevance" in fields:
            answer |= {"relevance": 4, "why": "Close to your work."}
        if "summary" in fields:
            rejected = "previous version was rejected" in prompt
            claim = "It gains 37.5 percent." if self.invent and not rejected else "It masks images."
            answer |= {"summary": claim, "contribution": "A method.", "type": "method"}
        if "unsupported" in fields:
            answer |= {"unsupported": ""}
        if "overview" in fields:
            answer |= {"overview": "These papers mask images."}
        return json.dumps(answer)


def system(tmp_path, web=None, model=None, **settings):
    store = Store(tmp_path / "cache.sqlite")
    http = Http(store, transport=web or Web(), sleep=lambda _: None)
    sources = [Arxiv(http), SemanticScholar(http), OpenAlex(http)]
    llm = LLM(model) if model else LLM(None)

    def go():
        path, runtime = run(PROFILE, llm, store, sources, Settings(**settings), tmp_path, TODAY, echo=lambda _: None)
        return path, runtime, path.read_text(encoding="utf-8")

    return go, store, llm


def listed_ids(text):
    return re.findall(r"^- \[ \] \*\*.*<!-- id:(\S+) -->", text, re.M)


@pytest.mark.parametrize("model", [None, Model()], ids=["rules", "model"])
def test_end_to_end(tmp_path, model):
    go, store, _ = system(tmp_path, model=model)
    _, runtime, text = go()
    assert {"arxiv:2612.00001", "arxiv:2111.00001", "arxiv:1706.00003"} <= set(listed_ids(text))
    assert text.index("## 1. Foundations") < text.index("## 2. Influential") < text.index("## 3. Newest")
    assert "We introduce attention" in store.paper("arxiv:1706.00003").abstract  # filled from arXiv
    talk = {(m.sender, m.to, m.kind) for m in runtime.delivered}
    assert {("curator", "scout", "snowball"), ("writer", "critic", "draft"), ("critic", "user", "report")} <= talk


def test_second_run_reuses_the_cache_and_does_not_repeat_papers(tmp_path):
    model, web = Model(), Web()
    go, _, _ = system(tmp_path, web=web, model=model)
    _, _, first = go()
    calls, requests = len(model.prompts), len(web.urls)
    path, _, second = go()
    assert listed_ids(first) and not listed_ids(second)
    assert "Still open from earlier reports" in second
    assert len(model.prompts) == calls, "nothing may be analysed again"
    assert not set(web.urls[requests:]) & set(web.urls[:requests]), "cached answers are not fetched twice"
    assert path.name.endswith("_2.md")


def test_ticked_papers_disappear(tmp_path):
    go, store, _ = system(tmp_path)
    path, _, first = go()
    path.write_text(first.replace("- [ ] **1.", "- [x] **1."), encoding="utf-8")
    ticked = re.search(r"- \[x\].*id:(\S+)", path.read_text()).group(1)
    _, _, second = go()
    assert store.is_read(ticked) and f"id:{ticked}" not in second


def test_invented_number_goes_back_to_the_analyst(tmp_path):
    go, _, _ = system(tmp_path, model=Model(invent_number=True))
    _, runtime, text = go()
    assert any(m.kind == "revise_card" and m.sender == "critic" for m in runtime.delivered)
    assert "37.5" not in text.split("## How this list was made")[0]


def test_dead_source_is_dropped_and_reported(tmp_path):
    web = Web(dead=("api.semanticscholar.org",))
    go, _, _ = system(tmp_path, web=web)
    _, runtime, text = go()
    assert "arxiv:2612.00001" in listed_ids(text)
    assert "source requests failed" in text
    assert len([u for u in web.urls if "semanticscholar" in u]) <= 12, "a refusing source is not hammered"


def test_everything_down_still_ends_with_a_report(tmp_path):
    web = Web(dead=("api.semanticscholar.org", "export.arxiv.org", "api.openalex.org"))
    go, _, _ = system(tmp_path, web=web)
    _, runtime, text = go()
    assert "No new papers" in text and "source requests failed" in text
    assert not runtime.agents["scout"].used


def test_same_paper_from_two_sources_has_one_id():
    store = Store(":memory:")
    a = store.upsert(Paper(title="A fairly long and specific paper title", doi="10.1000/xyz", citations=7))
    b = store.upsert(Paper(title="A Fairly Long and Specific Paper Title.", arxiv_id="2401.00001v3"))
    assert a == b
    merged = store.paper(a)
    assert merged.citations == 7 and merged.url == "https://arxiv.org/abs/2401.00001"
    assert store.mark_read("2401.00001", "2027-01-01") and store.is_read(a)


def test_parsers():
    paper = parse_arxiv(arxiv_feed(NEW[:1]))[0]
    assert (paper.arxiv_id, paper.published) == ("2612.00001", "2026-12-01")
    oa = parse_openalex(
        {
            "title": "T",
            "abstract_inverted_index": {"world": [1], "hello": [0]},
            "doi": "https://doi.org/10.48550/arxiv.2401.00002",
            "cited_by_count": 3,
        }
    )
    assert (oa.abstract, oa.arxiv_id) == ("hello world", "2401.00002")


def test_small_helpers():
    assert sum(quotas({"a": 5, "b": 3, "c": 1}, 7).values()) == 7
    assert numbers("3D boxes on ImageNet-1k: 83.6% with 1,000 labels") == {"83.6", "1000"}
    assert heuristic_profile(PROFILE, 4).areas[1].name == "object detection"
    with pytest.raises(ValueError):
        heuristic_profile("hi", 4)


def test_source_numbers_count_wherever_they_stand():
    assert not numbers("It needs 5 shots.") - digits("A 5-shot benchmark.")
    assert numbers("It gains 7 points.") - digits("A 5-shot benchmark.") == {"7"}


def test_bad_answer_is_not_cached():
    answers = ["<html>please log in</html>", json.dumps({"data": []})]
    http = Http(Store(":memory:"), transport=lambda *_: answers.pop(0), sleep=lambda _: None)
    search = SemanticScholar(http).search
    with pytest.raises(SourceError):
        search("masked modeling", "influential", 5, TODAY)
    assert search("masked modeling", "influential", 5, TODAY) == []  # asked again, not stuck with the bad page


def test_cut_transfer_is_a_source_error():
    def cut(*_):
        raise http.client.IncompleteRead(b"")

    client = Http(Store(":memory:"), transport=cut, sleep=lambda _: None)
    with pytest.raises(SourceError):
        client.fetch("https://export.arxiv.org/x", ttl=1, parse=str)


def test_widened_search_uses_fewer_terms(tmp_path):
    web = Web()
    go, _, _ = system(tmp_path, web=web, model=Model())
    go()
    _, runtime, _ = go()  # everything is listed now, so every area is thin
    widened = [m.body["queries"] for m in runtime.delivered if m.kind == "need" and m.body.get("widen")]
    assert widened and all(len(q.split()) <= 2 for queries in widened for q in queries)


def test_unverified_summary_never_survives_the_review(tmp_path):
    class Doubter(Model):
        def generate(self, prompt, response_format=None, **_):
            if "unsupported" in response_format["schema"]["properties"]:
                return json.dumps({"unsupported": "It masks images."})
            return super().generate(prompt, response_format)

    go, _, _ = system(tmp_path, model=Doubter(), review_rounds=0)
    _, _, text = go()
    assert "It masks images." not in text.split("## Directions")[0]


def test_analysis_stops_when_the_share_is_filled(tmp_path):
    many = [
        (f"2612.{i:05d}", f"Masked image modeling study number {i} of detection", NEW[0][2], "2026-12-01")
        for i in range(1, 9)
    ]

    class Wide(Web):
        def __call__(self, url, data, headers, timeout):
            if "export.arxiv.org" in url and "id_list" not in url:
                return arxiv_feed(many)
            return super().__call__(url, data, headers, timeout)

    go, _, _ = system(tmp_path, web=Wide(), model=Model(), n_newest=2, spare_per_batch=1)
    _, runtime, _ = go()
    assert "assessed 3 newest papers" in " ".join(note for _, note in runtime.notes)


def test_truncated_answer_gets_more_room_and_a_dead_model_is_left_alone():
    asked = []

    class Cut:
        def generate(self, prompt, max_tokens, **_):
            asked.append(max_tokens)
            return '{"overview": "unfinished'

    llm = LLM(Cut())
    for _ in range(20):
        llm.ask("x", obj(overview=STR), max_tokens=100)
    assert asked[:2] == [100, 200] and len(asked) == 16 and not llm.available


def test_identifier_style_answers_become_search_words():
    area = {
        "name": "semi_supervised_object_detection",
        "weight": 4,
        "queries": ["semi_supervised_object_detection", "pseudo_label_detection"],
        "keywords": ["semi_supervised", "object_detection"],
    }
    profile = clean_profile({"areas": [area], "background": "", "goals": [], "known": []}, 4)
    assert profile.areas[0].queries == ["semi supervised object detection", "pseudo label detection"]
    assert profile.areas[0].keywords == ["semi supervised", "object detection"]


def test_one_area_cannot_crowd_out_the_others():
    items = [{"area": "points", "id": i} for i in range(20)] + [{"area": "ssl", "id": 20}, {"area": "det", "id": 21}]
    picked = share_out(items, balanced({"points": 3, "ssl": 5, "det": 4}), 6)
    assert {"ssl", "det"} <= {i["area"] for i in picked} and len(picked) == 6
    even = share_out([{"area": a} for a in "ab" * 10], balanced({"a": 5, "b": 2}), 13)
    assert sum(i["area"] == "a" for i in even) == 8


def test_a_bare_no_from_the_reviewer_rejects_nothing(tmp_path):
    class Vague(Model):
        def generate(self, prompt, response_format=None, **_):
            if "unsupported" in response_format["schema"]["properties"]:
                return json.dumps({"unsupported": "unsupported claim"})
            return super().generate(prompt, response_format)

    go, _, _ = system(tmp_path, model=Vague())
    _, runtime, text = go()
    assert "It masks images." in text
    assert not any(m.kind == "revise_card" for m in runtime.delivered)


def test_keyless_semantic_scholar_is_asked_last_and_little(tmp_path, monkeypatch):
    monkeypatch.delenv("S2_API_KEY", raising=False)

    class Alex(Web):
        def __call__(self, url, data, headers, timeout):
            if "api.openalex.org" in url:
                self.urls.append(url)
                work = {"title": CLASSIC[0]["title"], "cited_by_count": 500, "publication_date": "2022-03-01"}
                work |= {"abstract_inverted_index": {"masked": [0], "image": [1], "detection": [2]}}
                work |= {"doi": "https://doi.org/10.48550/arxiv.2111.00001"}
                return json.dumps({"results": [work]})
            return super().__call__(url, data, headers, timeout)

    web = Alex()
    go, _, _ = system(tmp_path, web=web)
    go()
    assert not [u for u in web.urls if "semanticscholar" in u and "/search/" in u]
