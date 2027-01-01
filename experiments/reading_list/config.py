"""Run settings and the model preference list."""

from dataclasses import dataclass

from components.llm.catalog import CODER_CATALOG, DESIGN_CATALOG, ModelSpec


def _spec(catalog: tuple[ModelSpec, ...], key: str) -> ModelSpec:
    return next(m for m in catalog if m.key == key)


# General instruct models first; the coder's 3B is accepted last, so an existing download is still usable.
# As in components/llm, a model that is already on disk wins over downloading an earlier entry.
READING_CATALOG: tuple[ModelSpec, ...] = (
    _spec(DESIGN_CATALOG, "qwen3.5-4b"),
    ModelSpec(
        "qwen2.5-3b",
        2.8,
        (
            ("Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct-q4_k_m.gguf"),
            ("bartowski/Qwen2.5-3B-Instruct-GGUF", "Qwen2.5-3B-Instruct-Q4_K_M.gguf"),
        ),
        file_gb=1.9,
        kv_gb_4k=0.15,
        note="3B, Q4_K_M",
    ),
    ModelSpec(
        "llama-3.2-3b",
        3.1,
        (("bartowski/Llama-3.2-3B-Instruct-GGUF", "Llama-3.2-3B-Instruct-Q4_K_M.gguf"),),
        file_gb=1.9,
        kv_gb_4k=0.47,
        note="3B, Q4_K_M",
    ),
    _spec(CODER_CATALOG, "qwen2.5-coder-3b"),
)


@dataclass
class Settings:
    max_areas: int = 4
    fetch_per_query: int = 25  # results asked from a source per search
    analyze_per_batch: int = 8  # new (uncached) papers analysed per area and kind of search
    extra_newest: int = 4  # additional new papers analysed in searches for recent work
    spare_per_batch: int = 2  # stop analysing a batch once it has its share of the list plus this many
    n_foundation: int = 3
    n_influential: int = 5
    n_newest: int = 12
    min_relevance: int = 3  # 0..5
    newest_days: int = 180  # "newest" means submitted within this many days
    min_newest_per_area: int = 3  # below this the Curator asks the Scout to widen the search
    min_influential_per_area: int = 2
    review_rounds: int = 2
    max_llm_calls: int = 300
    max_messages: int = 400
    include_listed: bool = False  # rank papers of earlier reports again
