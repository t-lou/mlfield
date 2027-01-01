# reading_list: multi-agent paper assistant

A text file describing yourself goes in; a prioritized reading list comes out as markdown: foundations, influential
papers and the newest work in your areas. Runs from the repository root, with a small local model.

```bash
pip install llama-cpp-python huggingface-hub     # see components/llm/backend.py for Metal / CUDA builds
python -m experiments.reading_list.main --profile experiments/reading_list/example_profile.txt
python -m experiments.reading_list.main --profile me.txt --model qwen2.5-3b     # or qwen3.5-4b, llama-3.2-3b
python -m experiments.reading_list.main --profile me.txt --server http://127.0.0.1:8080   # running llama-server
python -m experiments.reading_list.main --profile me.txt --model none           # rules only, no model
python -m experiments.reading_list.main --mark-read 2111.06377
```

Everything is written to `--workdir` (default `reading_list_data/`): `reports/`, `cache.sqlite` and `trace.jsonl`
(every message between the agents in the last run).

## Agents

Each agent has its own state and goal and only communicates by messages (`bus.py`). The runtime delivers them and has
no script: the run ends when nothing is in flight and no agent wants to start more work. Decisions are rules in the
agents; the model is a tool for reading and writing text, and every use of it has a rule-based fallback.

| Agent | Goal | Decides | Asks others |
| --- | --- | --- | --- |
| Profiler | understand your needs | areas, weights, queries; rephrases a search that found nothing | Scout: find |
| Scout | deliver candidates | which source, when to give up on one, which references to follow | Analyst: assess; Profiler: rephrase |
| Analyst | one card and one judgement per paper | what is cached, what is worth a model call | Curator: ranked input |
| Curator | balanced, ordered list | whether an area is thin, ranking, quotas | Scout: widen, follow references; Writer: selection |
| Writer | report that is quick to act on | layout, overview per area | Critic: review |
| Critic | nothing wrong reaches you | unsupported claims, invented numbers, duplicates | Analyst: redo; Curator: drop; Writer: revise |

## Sources and priorities

| Source | Used for | Key (optional, environment variable) |
| --- | --- | --- |
| arXiv | newest papers, missing abstracts | none |
| Semantic Scholar | references; with a key also influential papers and citation counts | `S2_API_KEY` |
| OpenAlex | influential papers without an S2 key, fallback for new ones | `OPENALEX_API_KEY` |

Without keys Semantic Scholar and arXiv often answer "429 Too Many Requests"; OpenAlex's keyless budget is small.
A source that fails twice in a row is skipped (Semantic Scholar gets one more try for the references), and the
report lists the failures. Without an S2 key it is asked last, slowly, and only for what others cannot answer.
Only search terms are sent to these services, never your text.

By default a list holds up to 12 new, 5 influential and 3 foundation papers, shared between the areas by
weight, flattened so that a minor area is not crowded out.

- **Foundations**: references shared by several of the best candidates.
- **Influential**: relevance and citations per year.
- **Newest**: relevance and recency (last 180 days, 360 if an area is thin).

## Cache and repeated runs

- The Analyst stops a batch once it has its share of the list plus `spare_per_batch` (config.py); raise it to
  rank more candidates at the cost of more model calls.
- A paper is summarized once, whatever source or model; only its relevance is judged again if your interests change.
- Searches are cached for 12 hours (newest) or 7 days (influential).
- Papers from earlier reports are not listed again; they appear as one line under "Still open" until read.
  `--include-listed` ranks them again.
- Tick `- [x]` in a report (or use `--mark-read`) and the paper disappears. Keep the reports in the work folder.
- Delete `cache.sqlite` to start over.

## Status

Tests (`python -m pytest experiments/reading_list`) use canned API answers and a scripted model. Not yet run against the
live APIs or with a real model, so query quality, ranking weights and summary quality are untuned. The model's
fact check of summaries is weak with 3-4B models; the number check and the fallback to abstract sentences are rules.
Summaries are based on abstracts only, not full texts.
