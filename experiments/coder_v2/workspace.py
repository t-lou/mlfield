"""The only place that touches files: boundaries, atomic writes, a patch journal, diffs and rollback."""

import difflib
import fnmatch
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

SECRET_PATTERNS = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "id_rsa*",
    "id_ed25519*",
    ".netrc",
    ".npmrc",
    "credentials*",
)
SECRET_DIRS = (".git", ".ssh", ".aws", ".gnupg")
MAX_FILE_BYTES = 2_000_000
_SECRET_TEXT = re.compile(
    r"(?i)((?:api[_-]?key|secret|token|password|passwd)\w*[\"']?\s*[:=]\s*)([\"']?)[^\s\"',]{6,}\2"
    r"|\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)"
)


class WorkspaceError(Exception):
    pass


def redact(text: str) -> str:
    return _SECRET_TEXT.sub(lambda m: (m.group(1) or "") + "[REDACTED]", text)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(data)
        if path.exists():
            shutil.copymode(path, temp)
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def is_secret(relative: Path) -> bool:
    if any(part in SECRET_DIRS for part in relative.parts):
        return True
    return any(fnmatch.fnmatch(relative.name, pattern) for pattern in SECRET_PATTERNS)


def is_test_file(relative: str) -> bool:
    path = Path(relative)
    return path.suffix == ".py" and (
        path.name.startswith("test_") or path.stem.endswith("_test") or path.name == "conftest.py"
    )


def project_files(root: Path, excluded: list[str]):
    """Regular files below ``root`` without excluded directories, secrets and symlinks."""
    for folder, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in excluded and not os.path.islink(os.path.join(folder, d)))
        for name in sorted(names):
            path = Path(folder) / name
            if path.is_symlink() or not path.is_file() or is_secret(path.relative_to(root)):
                continue
            yield path


MAX_PROJECT_FILES, MAX_PROJECT_BYTES = 3000, 200_000_000


def copy_project(source: Path, target: Path, excluded: list[str]) -> None:
    """Working copy of a project, including uncommitted changes; secrets and symlinks are left out."""
    paths, size = [], 0
    for path in project_files(source, excluded):  # measured first: a home directory must not be copied by accident
        paths.append(path)
        size += path.stat().st_size
        if len(paths) > MAX_PROJECT_FILES or size > MAX_PROJECT_BYTES:
            raise WorkspaceError(
                f"{source} is too large to copy (over {MAX_PROJECT_FILES} files or {MAX_PROJECT_BYTES // 10**6} MB); "
                "point to a smaller directory or add to excluded_dirs in the configuration"
            )
    for path in paths:
        if path.stat().st_size <= MAX_FILE_BYTES:
            destination = target / path.relative_to(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)


def snapshot_hashes(root: Path, excluded: list[str]) -> dict[str, str]:
    return {str(p.relative_to(root)): digest(p.read_bytes()) for p in project_files(root, excluded)}


class Workspace:
    """Files below ``root``. ``journal`` keeps the content before every change made by this session."""

    def __init__(self, root: Path, journal: Path, excluded: list[str] | None = None):
        self.root = root.resolve()
        self.journal = journal
        self.excluded = excluded or []
        self.root.mkdir(parents=True, exist_ok=True)
        self.journal.mkdir(parents=True, exist_ok=True)
        self.index = journal / "journal.json"
        self.entries: list[dict] = json.loads(self.index.read_text()) if self.index.exists() else []
        self.protected: set[str] = set()  # files the model may not change (existing and controller-written tests)

    # ---- paths
    def resolve(self, path: str) -> Path:
        if not isinstance(path, str) or not path or "\x00" in path:
            raise WorkspaceError("invalid path")
        candidate = Path(path)
        full = (candidate if candidate.is_absolute() else self.root / candidate).resolve()  # follows symlinks
        if full != self.root and self.root not in full.parents:
            raise WorkspaceError(f"path is outside the workspace: {path}")
        if full != self.root and is_secret(full.relative_to(self.root)):
            raise WorkspaceError(f"protected file (version control data or credentials): {path}")
        return full

    def relative(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def files(self, below: str = ".") -> list[str]:
        base = self.resolve(below)
        if base.is_file():
            return [self.relative(base)]
        return [
            p.relative_to(self.root).as_posix()
            for p in project_files(self.root, self.excluded)
            if base == self.root or base in p.parents
        ]

    def state_hash(self) -> str:
        return digest(json.dumps(snapshot_hashes(self.root, self.excluded), sort_keys=True).encode())

    def read(self, path: str) -> str:
        full = self.resolve(path)
        if not full.is_file():
            raise WorkspaceError(f"no such file: {path}")
        if full.stat().st_size > MAX_FILE_BYTES:
            raise WorkspaceError(f"file is too large: {path}")
        return full.read_bytes().decode("utf-8", errors="replace")

    # ---- changes
    def write(self, path: str, content: str, overwrite: bool = False, by_model: bool = True) -> str:
        full = self.resolve(path)
        relative = self.relative(full)
        if full.is_dir():
            raise WorkspaceError(f"is a directory: {path}")
        if by_model and relative in self.protected:
            raise WorkspaceError(f"not authorized to change {relative} (tests are the evidence)")
        if full.exists() and not overwrite:
            raise WorkspaceError(f"{relative} exists; overwriting was not authorized")
        data = content.encode()
        if len(data) > MAX_FILE_BYTES:
            raise WorkspaceError("content is too large")
        before = full.read_bytes() if full.exists() else None
        number = len(self.entries) + 1
        if before is not None:
            atomic_write(self.journal / f"{number}.before", before)
        atomic_write(full, data)
        self.entries.append(
            {
                "n": number,
                "path": relative,
                "existed": before is not None,
                "after": digest(data),
                "undone": False,
            }
        )
        self._save()
        return digest(data)

    def patch(
        self,
        path: str,
        old: str,
        new: str,
        expected: int = 1,
        known_hash: str | None = None,
    ) -> str:
        """Replace ``old`` by ``new``; returns the diff."""
        full = self.resolve(path)
        text = self.read(path)
        if known_hash and digest(full.read_bytes()) != known_hash:
            raise WorkspaceError("stale patch: the file changed since it was read; read it again")
        if not old:
            raise WorkspaceError("old_text must not be empty")
        count = text.count(old)
        if count != expected:
            raise WorkspaceError(f"old_text occurs {count} time(s), expected {expected}; copy it exactly from the file")
        changed = text.replace(old, new)
        if changed == text:
            raise WorkspaceError("the patch changes nothing")
        self.write(path, changed, overwrite=True)
        return unified(text, changed, self.relative(full))

    def rollback(self, scope: str = "last_patch") -> list[str]:
        """Undo this session's changes, newest first. Refuses when a file is not as the session left it."""
        live = [e for e in self.entries if not e["undone"]]
        chosen = live[-1:] if scope == "last_patch" else live[::-1]
        current: dict[str, str | None] = {}
        for entry in chosen:  # verify everything before the first change
            full = self.resolve(entry["path"])
            have = current.get(entry["path"], digest(full.read_bytes()) if full.is_file() else None)
            if have != entry["after"]:
                raise WorkspaceError(f"cannot roll back {entry['path']}: it was changed outside this session")
            saved = self.journal / f"{entry['n']}.before"
            current[entry["path"]] = digest(saved.read_bytes()) if entry["existed"] else None
        restored = []
        for entry in chosen:
            full = self.resolve(entry["path"])
            if entry["existed"]:
                atomic_write(full, (self.journal / f"{entry['n']}.before").read_bytes())
            else:
                full.unlink()
            entry["undone"] = True
            restored.append(entry["path"])
        self._save()
        return restored

    def _save(self) -> None:
        atomic_write(self.index, json.dumps(self.entries, indent=1).encode())

    # ---- inspection
    def original(self, path: str) -> str | None:
        """Content before this session changed the file (None: the session created it)."""
        first = next((e for e in self.entries if e["path"] == path and not e["undone"]), None)
        if first is None:
            return self.read(path)
        if not first["existed"]:
            return None
        return (self.journal / f"{first['n']}.before").read_bytes().decode("utf-8", errors="replace")

    def changed_files(self) -> list[str]:
        changed = []
        for path in dict.fromkeys(e["path"] for e in self.entries if not e["undone"]):
            if not (self.root / path).is_file() or self.original(path) != self.read(path):
                changed.append(path)
        return changed

    def diff(self, path: str | None = None) -> str:
        parts = []
        for name in self.changed_files():
            if path is None or self.relative(self.resolve(path)) == name:
                after = self.read(name) if (self.root / name).is_file() else ""
                parts.append(unified(self.original(name) or "", after, name))
        return "".join(parts)


def unified(before: str, after: str, name: str) -> str:
    lines = difflib.unified_diff(before.splitlines(), after.splitlines(), f"a/{name}", f"b/{name}", lineterm="")
    return "".join(f"{line}\n" for line in lines)
