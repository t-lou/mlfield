"""GGUF model catalogs and the choice of the best entry for this machine.

``CODER_CATALOG`` is the preference list of the coding agent (``experiments/coder``); other experiments define their
own tuple of ``ModelSpec`` and pass it to the same functions.
"""

from dataclasses import dataclass

from components.llm.hardware import Hardware


@dataclass(frozen=True)
class ModelSpec:
    key: str
    needs_gb: float  # file + KV cache (n_ctx=4096, f16) + compute buffers, fully offloaded
    sources: tuple[tuple[str, str], ...]  # (hf repo, filename): official first, then mirrors
    file_gb: float = 0.0  # size of the download (about)
    kv_gb_4k: float = 0.0  # f16 KV cache of 4096 tokens: 2 x layers x kv_heads x head_dim x 2 bytes x 4096
    note: str = ""
    ctx_limit: int = 32768  # the context the model was trained for (the 4k Phi-3 cannot use more)

    def needs_at(self, n_ctx: int) -> float:
        """Memory for a context of ``n_ctx`` tokens (the KV cache grows linearly with it)."""
        return self.needs_gb + self.kv_gb_4k * (n_ctx / 4096 - 1)


# Ordered by preference. The first entry that fits the hardware is used; if it cannot be
# obtained, the following entries that fit are tried. Phi-3-mini has no grouped-query
# attention (about 1.6 GB KV cache at 4k), so it only fits large budgets and is the last resort.
CODER_CATALOG: tuple[ModelSpec, ...] = (
    # ---- 48 GB class (48 GB card, 2x24 GB, 64 GB Mac; a 48 GB Mac has about 36 GB for the GPU) ----
    # Qwen3-Coder-30B-A3B: mixture of experts, 3B parameters active per token, so it is about as fast as a 3B model
    # and needs the memory of a 30B one. Q8_0 is near lossless. 48 layers x 4 KV heads x 128 -> 0.4 GB KV at 4k.
    ModelSpec(
        "qwen3-coder-30b-a3b-q8",
        34.0,
        (
            ("unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF", "Qwen3-Coder-30B-A3B-Instruct-Q8_0.gguf"),
            ("lmstudio-community/Qwen3-Coder-30B-A3B-Instruct-GGUF", "Qwen3-Coder-30B-A3B-Instruct-Q8_0.gguf"),
        ),
        file_gb=32.5,
        kv_gb_4k=0.4,
        note="MoE 30B (3B active), Q8_0",
    ),
    # Dense 32B coder, Q6_K (64 layers x 8 KV heads x 128 -> 1.07 GB KV at 4k): slower than the MoE, similar quality.
    ModelSpec(
        "qwen2.5-coder-32b-q6",
        29.0,
        (
            ("Qwen/Qwen2.5-Coder-32B-Instruct-GGUF", "qwen2.5-coder-32b-instruct-q6_k.gguf"),
            ("bartowski/Qwen2.5-Coder-32B-Instruct-GGUF", "Qwen2.5-Coder-32B-Instruct-Q6_K.gguf"),
        ),
        file_gb=26.9,
        kv_gb_4k=1.07,
        note="dense 32B, Q6_K",
    ),
    # ---- 24 GB class (24 GB card, 32 GB Mac) ----
    ModelSpec(
        "qwen3-coder-30b-a3b",
        20.0,
        (
            ("unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF", "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf"),
            ("lmstudio-community/Qwen3-Coder-30B-A3B-Instruct-GGUF", "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf"),
        ),
        file_gb=18.6,
        kv_gb_4k=0.4,
        note="MoE 30B (3B active), Q4_K_M",
    ),
    ModelSpec(
        "qwen2.5-coder-32b",
        22.0,
        (
            ("Qwen/Qwen2.5-Coder-32B-Instruct-GGUF", "qwen2.5-coder-32b-instruct-q4_k_m.gguf"),
            ("bartowski/Qwen2.5-Coder-32B-Instruct-GGUF", "Qwen2.5-Coder-32B-Instruct-Q4_K_M.gguf"),
        ),
        file_gb=19.9,
        kv_gb_4k=1.07,
        note="dense 32B, Q4_K_M",
    ),
    # ---- 12 GB class (12 GB card, 16 GB Mac) ----
    # 48 layers x 8 KV heads x 128 -> 0.8 GB KV at 4k. A 12 GB card with a desktop running has about 10 GB free:
    # the Q8 7B below is the choice then.
    ModelSpec(
        "qwen2.5-coder-14b",
        10.3,
        (
            ("Qwen/Qwen2.5-Coder-14B-Instruct-GGUF", "qwen2.5-coder-14b-instruct-q4_k_m.gguf"),
            ("bartowski/Qwen2.5-Coder-14B-Instruct-GGUF", "Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf"),
        ),
        file_gb=9.0,
        kv_gb_4k=0.8,
        note="dense 14B, Q4_K_M",
    ),
    ModelSpec(
        "qwen2.5-coder-7b-q8",
        8.9,
        (
            ("Qwen/Qwen2.5-Coder-7B-Instruct-GGUF", "qwen2.5-coder-7b-instruct-q8_0.gguf"),
            ("bartowski/Qwen2.5-Coder-7B-Instruct-GGUF", "Qwen2.5-Coder-7B-Instruct-Q8_0.gguf"),
        ),
        file_gb=8.1,
        kv_gb_4k=0.23,
        note="dense 7B, Q8_0",
    ),
    # ---- 6-8 GB class ----
    ModelSpec(
        "qwen2.5-coder-7b",
        5.5,
        (
            ("Qwen/Qwen2.5-Coder-7B-Instruct-GGUF", "qwen2.5-coder-7b-instruct-q4_k_m.gguf"),
            ("bartowski/Qwen2.5-Coder-7B-Instruct-GGUF", "Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf"),
        ),
        file_gb=4.7,
        kv_gb_4k=0.23,
        note="dense 7B, Q4_K_M",
    ),
    # ---- 4 GB card / 8 GB Mac and below ----
    ModelSpec(
        "qwen2.5-coder-3b",
        2.8,
        (
            ("Qwen/Qwen2.5-Coder-3B-Instruct-GGUF", "qwen2.5-coder-3b-instruct-q4_k_m.gguf"),
            ("bartowski/Qwen2.5-Coder-3B-Instruct-GGUF", "Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf"),
        ),
        file_gb=2.1,
        kv_gb_4k=0.15,
        note="dense 3B, Q4_K_M",
    ),
    # General instruct model without thinking mode (no <think> blocks in the output), stronger reasoning than
    # the coder models. 36 layers x 8 KV heads -> about 0.6 GB KV cache at 4k, so it needs ~3.5 GB:
    # fits an 8 GB Mac, and a 4 GB CUDA card only if nearly all VRAM is free (headless).
    ModelSpec(
        "qwen3-4b-instruct-2507",
        3.5,
        (
            ("unsloth/Qwen3-4B-Instruct-2507-GGUF", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
            ("lmstudio-community/Qwen3-4B-Instruct-2507-GGUF", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
            ("LocalScribe/Qwen3-4B-Instruct-2507-Q4_K_M", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
        ),
        file_gb=2.5,
        kv_gb_4k=0.6,
        note="dense 4B, Q4_K_M",
    ),
    ModelSpec(
        "qwen2.5-coder-1.5b",
        1.8,
        (
            ("Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF", "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"),
            ("bartowski/Qwen2.5-Coder-1.5B-Instruct-GGUF", "Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf"),
            ("unsloth/Qwen2.5-Coder-1.5B-Instruct-GGUF", "Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf"),
        ),
        file_gb=1.1,
        kv_gb_4k=0.12,
        note="dense 1.5B, Q4_K_M",
    ),
    ModelSpec(
        "phi-3-mini",
        4.5,
        (
            ("microsoft/Phi-3-mini-4k-instruct-gguf", "Phi-3-mini-4k-instruct-q4.gguf"),
            ("mzwing/Phi-3-mini-4k-instruct-GGUF", "Phi-3-mini-4k-instruct-Q4_K_M.gguf"),
        ),
        file_gb=2.4,
        kv_gb_4k=1.6,
        note="dense 3.8B, Q4",
        ctx_limit=4096,
    ),
)


def select_models(hw: Hardware, n_ctx: int = 4096, catalog: tuple[ModelSpec, ...] = CODER_CATALOG) -> list[ModelSpec]:
    """Catalog entries that fit, in preference order. Smallest model as a warned last resort."""
    fitting = [m for m in catalog if m.needs_at(n_ctx) <= hw.budget_gb]
    if not fitting:
        smallest = min(catalog, key=lambda m: m.needs_at(n_ctx))
        print(
            f"[llm] WARNING: only {hw.budget_gb:.1f} GB usable on {hw.backend}, "
            f"{smallest.key} needs about {smallest.needs_at(n_ctx):.1f} GB - expect swapping or failure."
        )
        return [smallest]
    return fitting


@dataclass(frozen=True)
class Proposal:
    spec: ModelSpec
    status: str  # "recommended" | "fits" | "too big"
    needs_gb: float
    headroom_gb: float  # budget minus need (negative: this much is missing)
    max_ctx: int  # the largest context (4k steps up to 32k) that still fits, 0 if the model does not fit at all


def max_context(spec: ModelSpec, budget_gb: float) -> int:
    fitting = [c for c in (2048, 4096, 8192, 16384, 32768) if c <= spec.ctx_limit and spec.needs_at(c) <= budget_gb]
    return max(fitting, default=0)


def propose_models(hw: Hardware, n_ctx: int = 4096, catalog: tuple[ModelSpec, ...] = CODER_CATALOG) -> list[Proposal]:
    """Every catalog model with its verdict for this machine; the first one that fits is the recommendation."""
    proposals, recommended = [], False
    for spec in catalog:
        needs = spec.needs_at(n_ctx)
        fits = needs <= hw.budget_gb
        status = "too big" if not fits else ("fits" if recommended else "recommended")
        recommended = recommended or fits
        proposals.append(Proposal(spec, status, needs, hw.budget_gb - needs, max_context(spec, hw.budget_gb)))
    return proposals


def hardware_report(hw: Hardware, n_ctx: int = 4096, catalog: tuple[ModelSpec, ...] = CODER_CATALOG) -> str:
    """Text for ``--hardware``: what was detected, which models fit, which would be the next step up."""
    lines = [f"Backend: {hw.backend}" + (f"  ({hw.name})" if hw.name else "")]
    if hw.backend == "cuda":
        for name, total, free in hw.gpus:
            lines.append(f"  GPU {name}: {total:.1f} GB total, {free:.1f} GB free")
    elif hw.total_gb is not None:
        available = f", {hw.available_gb:.1f} GB available now" if hw.available_gb is not None else ""
        lines.append(f"  RAM: {hw.total_gb:.1f} GB total{available}")
    lines.append(f"  Usable for the model: {hw.budget_gb:.1f} GB (context {n_ctx} tokens)")
    if hw.backend == "metal" and hw.available_gb is not None and hw.available_gb < hw.budget_gb:
        lines.append(
            f"  NOTE: only {hw.available_gb:.1f} GB of RAM are free right now; close apps before loading a big model."
        )
    lines.append("")
    lines.append(f"{'model':<26}{'needs GB':>9}{'headroom':>10}{'max ctx':>9}  verdict")
    proposals = propose_models(hw, n_ctx, catalog)
    for p in proposals:
        ctx = f"{p.max_ctx // 1024}k" if p.max_ctx >= 1024 else "-"
        mark = "<- recommended" if p.status == "recommended" else ("" if p.status == "fits" else "too big")
        lines.append(
            f"{p.spec.key:<26}{p.needs_gb:>9.1f}{p.headroom_gb:>+10.1f}{ctx:>9}  {mark}  {p.spec.note}".rstrip()
        )
    bigger = [p for p in proposals if p.status == "too big" and p.spec.needs_at(n_ctx) > hw.budget_gb]
    if bigger:
        step = min(bigger, key=lambda p: p.needs_gb)
        lines.append(f"\nNext step up: {step.spec.key} needs {-step.headroom_gb:.1f} GB more than is usable.")
    return "\n".join(lines)


# Preference list for structured (JSON) design work such as ``experiments/scene_generation``: general instruct models
# first. Memory figures of the Qwen3.5 entry are estimates (hybrid architecture), not measurements.
DESIGN_CATALOG: tuple[ModelSpec, ...] = (
    ModelSpec(
        "qwen3.5-4b",
        3.9,
        (
            ("unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf"),
            ("lmstudio-community/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf"),
        ),
        file_gb=2.7,
        kv_gb_4k=0.5,
        note="4B, Q4_K_M, multimodal (mmproj for the visual review)",
    ),
    next(m for m in CODER_CATALOG if m.key == "qwen2.5-coder-3b"),
    ModelSpec(
        "qwen2.5-0.5b",
        0.9,
        (
            ("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q4_k_m.gguf"),
            ("bartowski/Qwen2.5-0.5B-Instruct-GGUF", "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"),
        ),
        file_gb=0.4,
        kv_gb_4k=0.05,
        note="0.5B, smoke tests only",
    ),
)
