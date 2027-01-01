"""Command line entry point. Run from the repository root:

python -m experiments.reading_list.main --profile experiments/reading_list/example_profile.txt
python -m experiments.reading_list.main --mark-read 2111.06377
"""

import argparse
import re
import sys
from datetime import date
from pathlib import Path

from experiments.reading_list.agents import Analyst, Critic, Curator, Profiler, Scout, Writer
from experiments.reading_list.bus import Message, Runtime
from experiments.reading_list.config import Settings
from experiments.reading_list.llm import LLM, build_llm
from experiments.reading_list.sources import Arxiv, Http, OpenAlex, SemanticScholar
from experiments.reading_list.store import Store

TICKED = re.compile(r"^- \[[xX]\].*<!-- id:(\S+) -->", re.M)


def import_ticks(store: Store, reports: Path, day: str) -> int:
    """Mark as read what the user ticked in earlier reports."""
    count = 0
    for path in sorted(reports.glob("reading_list_*.md")):
        for match in TICKED.finditer(path.read_text(encoding="utf-8")):
            pid = match.group(1)
            if not store.is_read(pid):
                count += store.mark_read(pid, day)
    return count


def free_path(folder: Path, day: str) -> Path:
    """Never overwrite an earlier report: it holds the user's ticks."""
    path, n = folder / f"reading_list_{day}.md", 2
    while path.exists():
        path, n = folder / f"reading_list_{day}_{n}.md", n + 1
    return path


def run(
    text: str, llm: LLM, store: Store, sources: list, settings: Settings, workdir: Path, today: date, echo=print
) -> tuple[Path, Runtime]:
    reports = workdir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    ticked = import_ticks(store, reports, today.isoformat())
    if ticked:
        echo(f"{ticked} papers marked as read from earlier reports")
    scout = Scout(sources, store, settings, today)
    analyst = Analyst(llm, store, settings)
    agents = [
        Profiler(llm, store, settings.max_areas),
        scout,
        analyst,
        Curator(store, settings, today),
        Writer(llm, store, settings, today),
        Critic(llm, store, settings, today),
    ]
    trace = workdir / "trace.jsonl"
    trace.unlink(missing_ok=True)
    runtime = Runtime(agents, settings.max_messages, trace, echo)
    results = runtime.run(Message("user", "profiler", "start", {"text": text}))
    if not results:
        raise RuntimeError("the agents stopped without a report; see " + str(trace))
    report = results[-1].body
    lines = [
        "",
        "## How this list was made",
        "",
        f"Model: {llm.name} ({llm.calls} calls, {llm.failures} unusable answers). "
        f"Papers analysed: {analyst.stats['analysed']}, reused from cache: {analyst.stats['reused']}. "
        f"Sources that returned papers: {', '.join(scout.used) or 'none'}.",
    ]
    if scout.errors:
        unique = list(dict.fromkeys(scout.errors))
        lines += ["", f"**{len(scout.errors)} source requests failed**, so the list may be incomplete:", ""]
        lines += [f"- {e}" for e in unique[:8]]
    lines += ["", "<details><summary>Agent decisions</summary>", ""]
    lines += [f"- {agent}: {note}" for agent, note in runtime.notes]
    lines += ["", "</details>", ""]
    path = free_path(reports, today.isoformat())
    path.write_text(report["text"] + "\n".join(lines), encoding="utf-8")
    store.mark_listed(report["ids"], today.isoformat())
    return path, runtime


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", type=Path, help="text file with your self-description")
    parser.add_argument("--workdir", type=Path, default=Path("reading_list_data"), help="cache and reports")
    parser.add_argument(
        "--model", default="auto", help="auto | qwen3.5-4b | qwen2.5-3b | llama-3.2-3b | path.gguf | none (rules only)"
    )
    parser.add_argument("--server", help="use a running llama-server instead, e.g. http://127.0.0.1:8080")
    parser.add_argument("--n-ctx", type=int, default=4096)
    parser.add_argument("--newest", type=int, default=Settings.n_newest, help="number of new papers in the list")
    parser.add_argument("--influential", type=int, default=Settings.n_influential)
    parser.add_argument("--foundation", type=int, default=Settings.n_foundation)
    parser.add_argument("--include-listed", action="store_true", help="rank papers of earlier reports again")
    parser.add_argument("--mark-read", nargs="+", metavar="ID", help="arXiv ids, DOIs or ids from a report")
    args = parser.parse_args(argv)
    if not args.profile and not args.mark_read:
        parser.error("give --profile or --mark-read")

    store = Store(args.workdir / "cache.sqlite")
    today = date.today()
    try:
        if args.mark_read:
            unknown = [i for i in args.mark_read if not store.mark_read(i, today.isoformat())]
            if unknown:
                print(f"not in the cache: {', '.join(unknown)}", file=sys.stderr)
            if not args.profile:
                return 1 if unknown else 0
        if not args.profile.is_file():
            print(f"profile not found: {args.profile}", file=sys.stderr)
            return 1
        text = args.profile.read_text(encoding="utf-8").strip()
        settings = Settings(
            n_newest=args.newest,
            n_influential=args.influential,
            n_foundation=args.foundation,
            include_listed=args.include_listed,
        )
        llm = build_llm(args.model, args.server, args.n_ctx, settings.max_llm_calls)
        http = Http(store)
        sources = [Arxiv(http), SemanticScholar(http), OpenAlex(http)]
        path, runtime = run(text, llm, store, sources, settings, args.workdir, today)
        print(f"report: {path}")
        nothing = not runtime.results[-1].body["ids"] and not runtime.agents["scout"].used
        return 1 if nothing else 0  # 1: no source could be reached
    except (RuntimeError, ValueError, ImportError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())
