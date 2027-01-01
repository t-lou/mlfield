"""Public paper APIs: arXiv, Semantic Scholar, OpenAlex. Standard library only.

Optional keys (environment): ``S2_API_KEY``, ``OPENALEX_API_KEY``. Only search terms are sent, never the
self-description.
"""

import http.client
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date, timedelta

from experiments.reading_list.models import Paper
from experiments.reading_list.store import Store

DAY = 86400.0
S2 = "https://api.semanticscholar.org/graph/v1"
S2_FIELDS = "title,abstract,year,publicationDate,citationCount,influentialCitationCount,externalIds,authors,venue,url"
ATOM = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}


class SourceError(RuntimeError):
    pass


def _urlopen(url: str, data: bytes | None, headers: dict, timeout: float) -> str:
    request = urllib.request.Request(url, data, headers)
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return reply.read().decode("utf-8")


class Http:
    """Cached, polite requests: a minimum gap per host and a few retries on 429 / 5xx."""

    GAPS = {"export.arxiv.org": 3.1, "api.semanticscholar.org": 1.2, "api.openalex.org": 0.2}

    def __init__(self, store: Store, transport=_urlopen, sleep=time.sleep, retries: int = 2):
        self.store, self.transport, self.sleep, self.retries = store, transport, sleep, retries
        self.last: dict[str, float] = {}

    def fetch(self, url: str, *, ttl: float, parse, data: dict | None = None, headers: dict | None = None):
        """``parse(text)`` must raise SourceError for an unusable answer: only parsed answers are cached."""
        body = None if data is None else json.dumps(data, sort_keys=True).encode()
        cache_key = url.split("&api_key=")[0] + ("" if body is None else body.decode())
        cached = self.store.http_get(cache_key, ttl)
        if cached is not None:
            return parse(cached)
        host = urllib.parse.urlparse(url).hostname or ""
        headers = {"User-Agent": "mlfield-reading-list/1.0", **(headers or {})}
        if body is not None:
            headers["Content-Type"] = "application/json"
        error = ""
        for attempt in range(self.retries + 1):
            wait = self.GAPS.get(host, 1.0) - (time.monotonic() - self.last.get(host, -1e9))
            if wait > 0:
                self.sleep(wait)
            self.last[host] = time.monotonic()
            try:
                text = self.transport(url, body, headers, 60.0)
            except urllib.error.HTTPError as e:
                error = f"HTTP {e.code}"
                if (e.code != 429 and e.code < 500) or attempt == self.retries:
                    break
                retry_after = (e.headers or {}).get("Retry-After", "")
                self.sleep(min(float(retry_after), 60.0) if retry_after.isdigit() else 5.0 * 3**attempt)
            except (OSError, http.client.HTTPException, UnicodeDecodeError) as e:  # URLError is an OSError
                error = str(e)
                if attempt < self.retries:
                    self.sleep(2.0 * (attempt + 1))
            else:
                result = parse(text)
                self.store.http_put(cache_key, text)
                return result
        raise SourceError(f"{host}: {error}")


def _json(what: str, expected: type):
    """Parser for a JSON answer of the expected outer type."""

    def parse(text: str):
        try:
            data = json.loads(text)
        except ValueError as e:
            raise SourceError(f"{what}: answer is not JSON ({e})") from e
        if not isinstance(data, expected):
            raise SourceError(f"{what}: unexpected answer")
        return data

    return parse


# ---------------------------------------------------------------------- arXiv
def parse_arxiv(xml: str) -> list[Paper]:
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as e:
        raise SourceError(f"arXiv: bad XML ({e})") from e
    papers = []
    for entry in root.findall("a:entry", ATOM):
        link = entry.findtext("a:id", "", ATOM)
        if "/abs/" not in link:  # arXiv reports errors as an entry
            continue
        papers.append(
            Paper(
                title=entry.findtext("a:title", "", ATOM),
                abstract=entry.findtext("a:summary", "", ATOM),
                authors=[a.findtext("a:name", "", ATOM) for a in entry.findall("a:author", ATOM)],
                published=entry.findtext("a:published", "", ATOM)[:10],
                arxiv_id=link.split("/abs/")[1],
                doi=entry.findtext("x:doi", None, ATOM),
                venue="arXiv",
            )
        )
    return papers


class Arxiv:
    name = "arxiv"
    kinds = ("newest",)  # arXiv has no citation counts

    def __init__(self, http: Http):
        self.http = http

    def search(self, query: str, kind: str, limit: int, since: date) -> list[Paper]:
        terms = [t for t in query.replace('"', " ").split() if len(t) > 1]
        clause = " AND ".join(f'all:"{t}"' for t in terms)
        window = f"submittedDate:[{since:%Y%m%d}0000 TO {date.today() + timedelta(days=1):%Y%m%d}2359]"
        found: dict[str, Paper] = {}
        # by date alone a busy topic only shows its last few days, so also ask for the best matches of the window
        for order in ("submittedDate", "relevance"):
            params = {"search_query": f"{clause} AND {window}", "sortBy": order, "sortOrder": "descending"}
            url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(params | {"max_results": limit})
            for paper in self.http.fetch(url, ttl=0.5 * DAY, parse=parse_arxiv):
                if paper.published >= since.isoformat():
                    found.setdefault(paper.arxiv_id, paper)
        return list(found.values())

    def by_ids(self, ids: list[str]) -> list[Paper]:
        params = {"id_list": ",".join(ids), "max_results": len(ids)}
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(params)
        return self.http.fetch(url, ttl=30 * DAY, parse=parse_arxiv)


# ---------------------------------------------------------------------- Semantic Scholar
def parse_s2(item: dict) -> Paper:
    ids = item.get("externalIds") or {}
    return Paper(
        title=item.get("title") or "",
        abstract=item.get("abstract") or "",
        authors=[a.get("name", "") for a in item.get("authors") or []],
        published=item.get("publicationDate") or str(item.get("year") or ""),
        arxiv_id=ids.get("ArXiv"),
        doi=ids.get("DOI"),
        s2_id=item.get("paperId"),
        url=item.get("url") or "",
        venue=item.get("venue") or "",
        citations=item.get("citationCount"),
        influential_citations=item.get("influentialCitationCount"),
    )


class SemanticScholar:
    name = "semantic_scholar"
    kinds = ("influential", "newest")

    def __init__(self, http: Http, api_key: str | None = None):
        self.http = http
        key = api_key or os.environ.get("S2_API_KEY")
        self.headers = {"x-api-key": key} if key else {}
        self.has_key = bool(key)
        if not key:  # the keyless pool is shared with everybody: ask more slowly
            http.GAPS = {**http.GAPS, "api.semanticscholar.org": 3.5}

    def search(self, query: str, kind: str, limit: int, since: date) -> list[Paper]:
        required = " ".join(f"+{t}" for t in query.replace('"', " ").split() if len(t) > 1)  # every term must appear
        params = {"query": required, "fields": S2_FIELDS}
        if kind == "newest":
            params |= {"sort": "publicationDate:desc", "publicationDateOrYear": f"{since.isoformat()}:"}
        else:
            params |= {"sort": "citationCount:desc"}
        url = f"{S2}/paper/search/bulk?" + urllib.parse.urlencode(params)
        ttl = 0.5 * DAY if kind == "newest" else 7 * DAY
        data = self.http.fetch(url, ttl=ttl, headers=self.headers, parse=_json(self.name, dict))
        return [parse_s2(item) for item in (data.get("data") or [])[:limit]]

    def batch(self, ids: list[str], fields: str) -> list[dict]:
        """Records for ids such as ``ARXIV:2111.06377``; unknown ones are left out."""
        if not ids:
            return []
        url = f"{S2}/paper/batch?" + urllib.parse.urlencode({"fields": fields})
        body = {"ids": ids[:500]}
        data = self.http.fetch(url, ttl=7 * DAY, data=body, headers=self.headers, parse=_json(self.name, list))
        return [d for d in data if d]


# ---------------------------------------------------------------------- OpenAlex
def parse_openalex(item: dict) -> Paper:
    index = item.get("abstract_inverted_index") or {}
    words = sorted((position, word) for word, positions in index.items() for position in positions)
    locations = [item.get("primary_location") or {}, *(item.get("locations") or [])]
    arxiv_url = next(
        (u for loc in locations if (u := loc.get("landing_page_url") or "") and "arxiv.org/abs/" in u), None
    )
    source = (locations[0].get("source") or {}).get("display_name", "")
    return Paper(
        title=item.get("title") or "",
        abstract=" ".join(word for _, word in words),
        authors=[(a.get("author") or {}).get("display_name", "") for a in item.get("authorships") or []],
        published=item.get("publication_date") or str(item.get("publication_year") or ""),
        arxiv_id=arxiv_url,
        doi=item.get("doi"),
        url=locations[0].get("landing_page_url") or item.get("id") or "",
        venue=source or "",
        citations=item.get("cited_by_count"),
    )


class OpenAlex:
    name = "openalex"
    kinds = ("influential", "newest")

    def __init__(self, http: Http, api_key: str | None = None):
        self.http = http
        self.key = api_key or os.environ.get("OPENALEX_API_KEY")

    def search(self, query: str, kind: str, limit: int, since: date) -> list[Paper]:
        terms = query.replace(",", " ").replace(":", " ").replace("|", " ")
        filters = [f"title_and_abstract.search:{terms}"]
        if kind == "newest":
            tomorrow = date.today() + timedelta(days=1)  # some records carry publication dates far in the future
            filters += [f"from_publication_date:{since.isoformat()}", f"to_publication_date:{tomorrow.isoformat()}"]
        params = {
            "filter": ",".join(filters),
            "sort": "publication_date:desc" if kind == "newest" else "cited_by_count:desc",
            "per_page": limit,
        }
        url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
        if self.key:
            url += "&api_key=" + urllib.parse.quote(self.key)
        ttl = 0.5 * DAY if kind == "newest" else 7 * DAY
        data = self.http.fetch(url, ttl=ttl, parse=_json(self.name, dict))
        return [parse_openalex(item) for item in data.get("results") or []]
