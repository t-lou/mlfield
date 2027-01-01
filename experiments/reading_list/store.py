"""SQLite memory of the system: papers, analyses, HTTP responses, and what the user was already shown or has read."""

import json
import sqlite3
import time
import zlib
from pathlib import Path

from experiments.reading_list.models import Paper, title_key

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (id TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS aliases (alias TEXT PRIMARY KEY, id TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS notes (kind TEXT, key TEXT, data TEXT NOT NULL, PRIMARY KEY (kind, key));
CREATE TABLE IF NOT EXISTS http (key TEXT PRIMARY KEY, at REAL NOT NULL, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS status (id TEXT PRIMARY KEY, listed TEXT, read TEXT);
"""


class Store:
    def __init__(self, path: Path | str):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.executescript(SCHEMA)
        with self.db:  # no request is trusted for longer than this
            self.db.execute("DELETE FROM http WHERE at < ?", (time.time() - 30 * 86400,))

    def close(self) -> None:
        self.db.close()

    # ------------------------------------------------------------------ papers
    @staticmethod
    def _aliases(paper: Paper) -> list[str]:
        found = []
        if paper.arxiv_id:
            found.append(f"arxiv:{paper.arxiv_id}")
        if paper.doi:
            found.append(f"doi:{paper.doi}")
        if paper.s2_id:
            found.append(f"s2:{paper.s2_id}")
        if len(title_key(paper.title)) > 20:  # short titles collide too easily
            found.append(f"title:{title_key(paper.title)}")
        return found

    def resolve(self, alias: str) -> str | None:
        row = self.db.execute("SELECT id FROM aliases WHERE alias = ?", (alias,)).fetchone()
        return row[0] if row else None

    def upsert(self, paper: Paper) -> str:
        """Insert or merge. The same paper from two sources keeps one id, so it is analysed only once."""
        pid = next((hit for a in self._aliases(paper) if (hit := self.resolve(a))), None) or paper.new_id()
        old = self.paper(pid)
        if old:
            for name in ("abstract", "authors"):
                if len(getattr(old, name)) > len(getattr(paper, name)):
                    setattr(paper, name, getattr(old, name))
            paper.published = max(old.published, paper.published, key=len)  # "2024-03-01" over "2024"
            for name in ("arxiv_id", "doi", "s2_id", "venue"):
                setattr(paper, name, getattr(old, name) or getattr(paper, name))
            for name in ("citations", "influential_citations"):
                values = [v for v in (getattr(old, name), getattr(paper, name)) if v is not None]
                setattr(paper, name, max(values) if values else None)
            paper.url = f"https://arxiv.org/abs/{paper.arxiv_id}" if paper.arxiv_id else (old.url or paper.url)
        paper.id = pid
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO papers VALUES (?, ?)", (pid, json.dumps(paper.to_dict())))
            for alias in self._aliases(paper):
                self.db.execute("INSERT OR IGNORE INTO aliases VALUES (?, ?)", (alias, pid))
        return pid

    def paper(self, pid: str) -> Paper | None:
        row = self.db.execute("SELECT data FROM papers WHERE id = ?", (pid,)).fetchone()
        return Paper(**json.loads(row[0])) if row else None

    # ------------------------------------------------------------------ cached work
    def get(self, kind: str, key: str) -> dict | None:
        row = self.db.execute("SELECT data FROM notes WHERE kind = ? AND key = ?", (kind, key)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, kind: str, key: str, data: dict) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO notes VALUES (?, ?, ?)", (kind, key, json.dumps(data)))

    def http_get(self, key: str, max_age: float) -> str | None:
        row = self.db.execute("SELECT at, body FROM http WHERE key = ?", (key,)).fetchone()
        if not row or time.time() - row[0] > max_age:
            return None
        return zlib.decompress(row[1]).decode() if isinstance(row[1], bytes) else row[1]  # str: older cache

    def http_put(self, key: str, body: str) -> None:
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO http VALUES (?, ?, ?)", (key, time.time(), zlib.compress(body.encode()))
            )

    # ------------------------------------------------------------------ reading state
    def mark_listed(self, ids: list[str], day: str) -> None:
        with self.db:
            for pid in ids:
                self.db.execute(
                    "INSERT INTO status (id, listed) VALUES (?, ?) "
                    "ON CONFLICT(id) DO UPDATE SET listed = COALESCE(listed, excluded.listed)",
                    (pid, day),
                )

    def mark_read(self, ident: str, day: str) -> bool:
        """``ident`` is a paper id, a bare arXiv id or a DOI. False if the paper is unknown."""
        for alias in (ident, f"arxiv:{ident}", f"doi:{ident.lower()}"):
            pid = self.resolve(alias) or (alias if self.paper(alias) else None)
            if pid:
                with self.db:
                    self.db.execute(
                        "INSERT INTO status (id, read) VALUES (?, ?) "
                        "ON CONFLICT(id) DO UPDATE SET read = excluded.read",
                        (pid, day),
                    )
                return True
        return False

    def is_read(self, pid: str) -> bool:
        return self.db.execute("SELECT 1 FROM status WHERE id = ? AND read IS NOT NULL", (pid,)).fetchone() is not None

    def is_listed(self, pid: str) -> bool:
        row = self.db.execute("SELECT 1 FROM status WHERE id = ? AND listed IS NOT NULL", (pid,)).fetchone()
        return row is not None

    def backlog(self) -> list[str]:
        """Listed in an earlier report and not yet read, newest listing first."""
        rows = self.db.execute("SELECT id FROM status WHERE listed IS NOT NULL AND read IS NULL ORDER BY listed DESC")
        return [r[0] for r in rows]
