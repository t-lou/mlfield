"""Local model backend (llama.cpp / GGUF) and the text utilities of the coder; the pipeline is in ``agent.py``.

The model is no longer hard-wired to one file. ``ModelConfig.model_name`` is one of

* ``"auto"``         - pick the best model from ``MODEL_CATALOG`` that fits this machine: the memory of the
                       NVIDIA GPU(s) or the unified memory of an Apple-Silicon Mac is detected and the catalog
                       reaches from a 4 GB card / 8 GB Mac up to 12 GB (Qwen2.5-Coder-14B) and 48 GB
                       (Qwen3-Coder-30B-A3B at Q8),
* a catalog key      - e.g. ``"qwen2.5-coder-1.5b"``,
* a path to a ``.gguf`` file.

If a model (or one of its mirrors) cannot be found / downloaded, the next model that fits
the hardware is tried.

See what the machine can run before loading anything:
    python agent.py --hardware [--n-ctx 8192]

Setup (pick the line that matches your hardware):
    pip install huggingface-hub
    CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python    # Apple Silicon
    CMAKE_ARGS="-DGGML_CUDA=on"  pip install llama-cpp-python    # NVIDIA
    pip install llama-cpp-python                                  # CPU only
"""

import ast
import glob
import os
import platform
import re
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

MODELS_DIR = Path("./models")
SYSTEM_PROMPT = (
    "You are a careful Python programmer. Answer with exactly one ```python code block and no text before or after it."
)
SYSTEM_TOKENS_RESERVE = 120  # chat template + system prompt


@dataclass
class ModelConfig:
    model_name: str = "auto"  # "auto", a MODEL_CATALOG key, or a path to a .gguf file
    temperature: float = 0.2  # code generation: low temperature is more reliable than 0.7
    max_tokens: int = 2048
    repeat_penalty: float = 1.05  # small models fall into repetition loops without it
    n_ctx: int = 4096  # prompt + answer; KV-cache memory grows linearly with it
    memory_budget_gb: float | None = None  # override the detected usable memory


# ---------------------------------------------------------
# Model catalog
# ---------------------------------------------------------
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
MODEL_CATALOG: tuple[ModelSpec, ...] = (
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


def salvage_python(code: str) -> str:
    """Drop trailing lines until the code parses (answer cut off by max_tokens)."""
    lines = code.splitlines()
    while lines:
        src = "\n".join(lines) + "\n"
        try:
            ast.parse(src)
            return src
        except SyntaxError:
            lines.pop()
    return ""


MAX_TESTS = 12


def find_test_issues(code: str, max_tests: int = MAX_TESTS) -> list[str]:
    """Deterministic quality gate for a generated pytest file. Empty list = acceptable."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax error: {e.msg} (line {e.lineno})"]
    issues = []
    tests = [
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) and n.name.startswith("test")
    ]
    if not tests:
        issues.append("no test functions")
    if len(tests) > max_tests:
        issues.append(f"{len(tests)} test functions, write at most {max_tests}")
    names = Counter(t.name for t in tests)
    issues += [f"test function '{n}' is defined {c} times" for n, c in names.items() if c > 1]
    if not imported_names(code):
        issues.append("no `from module import ...` of the tested names")

    bad_monkeypatch_context = any(
        isinstance(node, ast.With | ast.AsyncWith)
        and any(
            isinstance(item.context_expr, ast.Call)
            and isinstance(item.context_expr.func, ast.Attribute)
            and item.context_expr.func.attr == "MonkeyPatch"
            and isinstance(item.context_expr.func.value, ast.Name)
            and item.context_expr.func.value.id == "pytest"
            for item in node.items
        )
        for node in ast.walk(tree)
    )
    if bad_monkeypatch_context:
        issues.append("pytest.MonkeyPatch() is not a context manager; use pytest.MonkeyPatch.context() or the fixture")

    api_names = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "module"
        for alias in node.names
        if alias.name != "*"
    }
    no_api_call = [
        test.name
        for test in tests
        if not any(
            isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in api_names
            for node in ast.walk(test)
        )
    ]
    if no_api_call:
        issues.append(f"tests that do not call an imported module API: {', '.join(no_api_call)}")

    def has_check(fn) -> bool:
        return any(
            isinstance(n, ast.Assert) or (isinstance(n, ast.Attribute) and n.attr in ("raises", "warns"))
            for n in ast.walk(fn)
        )

    no_assert = [t.name for t in tests if not has_check(t)]
    if no_assert:
        issues.append(f"tests without any assert: {', '.join(no_assert)}")
    lines = [ln.strip() for ln in code.splitlines() if len(ln.strip()) > 15]
    if lines:
        line, count = Counter(lines).most_common(1)[0]
        if count >= 4:
            issues.append(f"the line '{line[:50]}' is repeated {count} times - do not repeat yourself")
    return issues


# ---------------------------------------------------------
# Hardware detection (no torch required)
# ---------------------------------------------------------
@dataclass(frozen=True)
class Hardware:
    backend: str  # "cuda" | "metal" | "cpu"
    budget_gb: float  # memory usable for the model on that backend
    # details for the report; they do not take part in comparisons
    name: str = field(default="", compare=False)
    total_gb: float | None = field(default=None, compare=False)  # RAM (metal, cpu) or VRAM of all GPUs (cuda)
    available_gb: float | None = field(default=None, compare=False)  # RAM that is free right now
    gpus: tuple[tuple[str, float, float], ...] = field(default=(), compare=False)  # (name, total GB, free GB)


def _cuda_devices() -> list[tuple[str, float, float]]:
    """(name, total GB, free GB) of every NVIDIA GPU, [] without nvidia-smi."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
        devices = []
        for line in out.strip().splitlines():
            name, total, free = (x.strip() for x in line.rsplit(",", 2))
            devices.append((name, float(total) / 1024, float(free) / 1024))  # MiB -> GiB
        return devices
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


def _cuda_free_gb() -> float | None:
    """Free memory of all GPUs (llama.cpp splits the layers over every visible GPU), or None without NVIDIA GPU."""
    devices = _cuda_devices()
    return sum(free for _, _, free in devices) if devices else None


def _system_ram_gb() -> float | None:
    """Memory that is free for a model: MemAvailable on Linux; total RAM on macOS (see ``_mac_ram_available_gb``)."""
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True).stdout
            return int(out.strip()) / 2**30
        if sys.platform.startswith("linux"):
            match = re.search(r"MemAvailable:\s+(\d+) kB", Path("/proc/meminfo").read_text())
            if match:
                return int(match.group(1)) / 2**20
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (OSError, subprocess.SubprocessError, ValueError, AttributeError):
        return None


def _mac_ram_available_gb() -> float | None:
    """Free + inactive + speculative + purgeable pages from ``vm_stat``: what macOS can hand out without swapping."""
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True, timeout=10).stdout
        page = int(re.search(r"page size of (\d+) bytes", out).group(1))
        pages = sum(
            int(m.group(1))
            for key in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable")
            if (m := re.search(rf"{key}:\s+(\d+)", out))
        )
        return pages * page / 2**30
    except (OSError, subprocess.SubprocessError, ValueError, AttributeError):
        return None


def _mac_wired_limit_gb() -> float | None:
    """GPU memory limit set by the user (``sudo sysctl iogpu.wired_limit_mb=...``), None for the default (0)."""
    try:
        out = subprocess.run(["sysctl", "-n", "iogpu.wired_limit_mb"], capture_output=True, text=True, check=True)
        mb = int(out.stdout.strip())
        return mb / 1024 if mb > 0 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _mac_chip() -> str:
    try:
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "Apple Silicon"


def _is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def usable_vram_gb(free_gb: float) -> float:
    """Part of a GPU's free memory to plan with: 90 %, but never less than free minus a fixed 0.8 GB reserve.

    The reserve (CUDA context growth, fragmentation, the display) is fixed, not proportional, so a 12 GB card is not
    penalized with 10 % (1.2 GB) and a 48 GB card not with 4.8 GB. Small cards keep the 10 % margin.
    """
    return max(free_gb * 0.9, free_gb - 0.8)


def metal_budget_gb(ram_gb: float, wired_limit_gb: float | None = None) -> float:
    """GPU-usable share of the unified memory of an Apple-Silicon Mac.

    macOS lets the GPU wire about 2/3 of RAM (8 GB -> 5.3 GB, 16 GB -> 10.7 GB) and 3/4 from 48 GB on. A limit that
    the user raised with ``iogpu.wired_limit_mb`` is used as it is, minus 0.5 GB for the system.
    """
    if wired_limit_gb is not None:
        return min(wired_limit_gb, ram_gb) - 0.5
    return ram_gb * (0.75 if ram_gb >= 48 else 0.65)


def detect_hardware(memory_budget_gb: float | None = None) -> Hardware:
    """
    CUDA : sum over all GPUs of ``usable_vram_gb(free VRAM)`` (llama.cpp splits layers over every visible GPU).
    Metal: unified memory; ``metal_budget_gb`` (about 2/3 of RAM, 3/4 from 48 GB, or the user's wired limit).
    CPU  : 60 % of the available RAM (the OS and Python need the rest).
    ``memory_budget_gb`` overrides the budget, the rest of the report stays as detected.
    """
    devices = _cuda_devices()
    free = _cuda_free_gb()
    if free is not None:
        usable = sum(usable_vram_gb(f) for _, _, f in devices) if devices else usable_vram_gb(free)
        name = " + ".join(n for n, _, _ in devices) if devices else "NVIDIA GPU"
        total = sum(t for _, t, _ in devices) if devices else None
        return Hardware("cuda", memory_budget_gb or usable, name, total, free, tuple(devices))
    ram = _system_ram_gb()
    if _is_apple_silicon() and ram is not None:
        budget = memory_budget_gb or metal_budget_gb(ram, _mac_wired_limit_gb())
        return Hardware("metal", budget, _mac_chip(), ram, _mac_ram_available_gb())
    cpu_budget = memory_budget_gb or (ram * 0.6 if ram is not None else 4.0)
    return Hardware("cpu", cpu_budget, platform.processor() or platform.machine(), ram, ram)


def select_models(hw: Hardware, n_ctx: int = 4096) -> list[ModelSpec]:
    """Catalog entries that fit, in preference order. Smallest model as a warned last resort."""
    fitting = [m for m in MODEL_CATALOG if m.needs_at(n_ctx) <= hw.budget_gb]
    if not fitting:
        smallest = min(MODEL_CATALOG, key=lambda m: m.needs_at(n_ctx))
        print(
            f"[coder] WARNING: only {hw.budget_gb:.1f} GB usable on {hw.backend}, "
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


def propose_models(hw: Hardware, n_ctx: int = 4096) -> list[Proposal]:
    """Every catalog model with its verdict for this machine; the first one that fits is the recommendation."""
    proposals, recommended = [], False
    for spec in MODEL_CATALOG:
        needs = spec.needs_at(n_ctx)
        fits = needs <= hw.budget_gb
        status = "too big" if not fits else ("fits" if recommended else "recommended")
        recommended = recommended or fits
        proposals.append(Proposal(spec, status, needs, hw.budget_gb - needs, max_context(spec, hw.budget_gb)))
    return proposals


def hardware_report(hw: Hardware, n_ctx: int = 4096) -> str:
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
    proposals = propose_models(hw, n_ctx)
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


# ---------------------------------------------------------
# ---------------------------------------------------------
# Output post-processing
# ---------------------------------------------------------
_FENCE = re.compile(r"```[a-zA-Z0-9_+-]*[ \t]*\n(.*?)```", re.DOTALL)


def is_degenerate(text: str, repeats: int = 6) -> bool:
    """The answer ends in the same (non-trivial) line repeated ``repeats`` times: a loop that will never end."""
    lines = [ln.strip() for ln in text.splitlines()[-repeats - 1 :]]
    return len(lines) > repeats and len(set(lines[-repeats:])) == 1 and len(lines[-1]) > 8


def extract_code(text: str) -> str:
    """Return the code of the longest markdown fence, or the stripped text if there is none."""
    blocks = _FENCE.findall(text)
    if blocks:
        return max(blocks, key=len).strip() + "\n"
    # unterminated fence (answer cut off by max_tokens): drop the opening line
    stripped = re.sub(r"^\s*```[a-zA-Z0-9_+-]*[ \t]*\n", "", text)
    return stripped.strip() + "\n"


def imported_names(tests_src: str, module: str = "module") -> set[str]:
    """Names the tests import with `from module import ...`."""
    try:
        tree = ast.parse(tests_src)
    except SyntaxError:
        return set()
    return {
        a.name
        for n in ast.walk(tree)
        if isinstance(n, ast.ImportFrom) and n.module == module
        for a in n.names
        if a.name != "*"
    }


def defined_names(code: str) -> set[str] | None:
    """Top-level names a module defines, or None if it does not parse."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    names: set[str] = set()
    for n in tree.body:
        if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.add(n.name)
        elif isinstance(n, ast.Assign | ast.AnnAssign):
            for t in n.targets if isinstance(n, ast.Assign) else [n.target]:
                names.update(x.id for x in ast.walk(t) if isinstance(x, ast.Name))
        elif isinstance(n, ast.Import | ast.ImportFrom):
            names.update((a.asname or a.name).split(".")[0] for a in n.names)
    return names


# ---------------------------------------------------------
# llama.cpp backend
# ---------------------------------------------------------
def _import_llama_cpp():
    try:
        import llama_cpp
    except ImportError as e:
        raise ImportError(
            "llama-cpp-python is not installed. Metal: CMAKE_ARGS='-DGGML_METAL=on' pip install llama-cpp-python, "
            "CUDA: CMAKE_ARGS='-DGGML_CUDA=on' pip install llama-cpp-python, CPU: pip install llama-cpp-python"
        ) from e
    return llama_cpp


def _hf_download(repo: str, filename: str, local_dir: Path) -> Path:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise ImportError("pip install huggingface-hub") from e
    return Path(hf_hub_download(repo_id=repo, filename=filename, local_dir=str(local_dir)))


class LlamaCppBackend:
    """
    llama.cpp backend for GGUF chat models with automatic, hardware-aware model choice.
    Uses the chat template stored in the GGUF, so any catalog model works without prompt changes.
    """

    def __init__(self, model_config: ModelConfig):
        self.n_ctx = model_config.n_ctx
        self.max_tokens = min(model_config.max_tokens, model_config.n_ctx // 2)  # leave room for the prompt
        self.temperature = model_config.temperature
        self.repeat_penalty = model_config.repeat_penalty
        self.last_finish_reason = None
        self.hardware = detect_hardware(model_config.memory_budget_gb)
        print(
            f"[LlamaCppBackend] Hardware: {self.hardware.backend} ({self.hardware.name or 'unknown'}), "
            f"usable {self.hardware.budget_gb:.1f} GB"
        )

        self.model_path, self.model_key = self._resolve_model(model_config.model_name)
        print(f"[LlamaCppBackend] Using model: {self.model_path}")

        llama_cpp = _import_llama_cpp()
        offload = self.hardware.backend in ("cuda", "metal") and llama_cpp.llama_supports_gpu_offload()
        if self.hardware.backend != "cpu" and not offload:
            print(
                "[LlamaCppBackend] WARNING: this llama-cpp-python build has no GPU support, running on CPU. "
                "Reinstall with CMAKE_ARGS='-DGGML_CUDA=on' (or '-DGGML_METAL=on') pip install --force-reinstall "
                "--no-cache-dir llama-cpp-python"
            )
        options = {
            "model_path": str(self.model_path),
            "n_ctx": model_config.n_ctx,
            "n_gpu_layers": -1 if offload else 0,  # the selected model fits the budget -> offload everything
            "verbose": False,
        }
        try:  # flash attention: faster prompt processing and a smaller compute buffer on Metal / CUDA
            self._llm = llama_cpp.Llama(**options, flash_attn=offload)
        except TypeError:  # llama-cpp-python builds without the option
            self._llm = llama_cpp.Llama(**options)

    # ---------------------------------------------------------
    # Model resolution
    # ---------------------------------------------------------
    @staticmethod
    def _local_dirs() -> list[Path]:
        return [MODELS_DIR, Path.home() / ".cache" / "huggingface" / "hub", Path.home() / ".cache" / "llama.cpp"]

    @classmethod
    def _find_local(cls, spec: ModelSpec) -> Path | None:
        """Any known filename of the spec in the local model folder or the HF / llama.cpp caches."""
        names = {filename.lower() for _, filename in spec.sources}
        for d in cls._local_dirs():
            for hit in sorted(glob.glob(str(d / "**" / "*.gguf"), recursive=True)):
                if Path(hit).name.lower() in names:
                    return Path(hit)
        return None

    @staticmethod
    def _download(spec: ModelSpec) -> Path:
        """Try the official repo, then the mirrors. Raises with all failures listed."""
        MODELS_DIR.mkdir(exist_ok=True)
        free_disk = shutil.disk_usage(MODELS_DIR).free / 2**30
        if spec.file_gb and free_disk < spec.file_gb + 1:  # a 30 GB download must not die at 90 %
            raise RuntimeError(f"{spec.key} needs about {spec.file_gb:.0f} GB of disk, {free_disk:.0f} GB are free")
        if spec.file_gb:
            print(f"[LlamaCppBackend] {spec.key}: download of about {spec.file_gb:.1f} GB")
        errors = []
        for repo, filename in spec.sources:
            try:
                print(f"[LlamaCppBackend] Downloading {repo}/{filename} …")
                return _hf_download(repo, filename, MODELS_DIR)
            except Exception as e:  # noqa: BLE001  # 404 / removed repo / network / gated: try the next source
                errors.append(f"{repo}/{filename}: {type(e).__name__}: {e}")
                print(f"[LlamaCppBackend] Source failed: {errors[-1]}")
        raise RuntimeError(f"All sources for '{spec.key}' failed:\n  " + "\n  ".join(errors))

    def _resolve_model(self, model_name: str) -> tuple[Path, str]:
        # explicit file
        if model_name.lower().endswith(".gguf"):
            path = Path(model_name).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"GGUF file not found: {path}")
            return path, path.stem

        if model_name == "auto":
            candidates = select_models(self.hardware, self.n_ctx)
        else:
            wanted = model_name.lower()
            spec = next((m for m in MODEL_CATALOG if m.key == wanted), None)
            if spec is None:  # old style names like "Phi-3-mini-4k-instruct-q4"
                spec = next((m for m in MODEL_CATALOG if any(f.lower().startswith(wanted) for _, f in m.sources)), None)
            if spec is None:
                raise ValueError(
                    f"Unknown model '{model_name}'. Use 'auto', a .gguf path or one of: "
                    f"{[m.key for m in MODEL_CATALOG]}"
                )
            candidates = [spec]
            if spec.needs_at(self.n_ctx) > self.hardware.budget_gb:
                print(
                    f"[LlamaCppBackend] WARNING: {spec.key} needs about {spec.needs_at(self.n_ctx):.1f} GB, "
                    f"only {self.hardware.budget_gb:.1f} GB usable."
                )

        # 1. anything already on disk wins over any download
        for spec in candidates:
            local = self._find_local(spec)
            if local is not None:
                return local, spec.key

        # 2. download in preference order, fall through to the next model on failure
        failures = []
        for spec in candidates:
            try:
                return self._download(spec), spec.key
            except Exception as e:  # noqa: BLE001
                failures.append(str(e))
                print(f"[LlamaCppBackend] {spec.key} not available, trying next model.")
        raise RuntimeError("No model could be obtained:\n" + "\n".join(failures))

    def prompt_char_budget(self, max_tokens: int | None = None) -> int:
        """Characters of prompt that leave room for the answer (about 3 characters per token for code, minus margin)."""
        answer = min(max_tokens or self.max_tokens, self.max_tokens)
        return max(1000, (self.n_ctx - answer - SYSTEM_TOKENS_RESERVE) * 3)

    def generate(
        self,
        prompt: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
        repeat_penalty: float | None = None,
        seed: int | None = None,
        system: str | None = SYSTEM_PROMPT,
        stop_after_code: bool = True,
    ) -> str:
        """Answer to ``prompt``. Streams, and with ``stop_after_code`` ends as soon as one code block is closed
        (models like to append explanations: tokens that cost time and that nobody reads) or when the answer is
        a repetition loop (``last_finish_reason`` is then ``"degenerate"``)."""
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        stream = self._llm.create_chat_completion(
            messages=messages,
            max_tokens=min(max_tokens or self.max_tokens, self.max_tokens),
            temperature=self.temperature if temperature is None else temperature,
            repeat_penalty=self.repeat_penalty if repeat_penalty is None else repeat_penalty,
            seed=seed,
            stream=True,
        )
        parts: list[str] = []
        finish = None
        for chunk in stream:
            choice = chunk["choices"][0]
            delta = (choice.get("delta") or {}).get("content") or ""
            parts.append(delta)
            finish = choice.get("finish_reason") or finish
            if "`" in delta or "\n" in delta:  # only these can complete a fence or a repeated line
                text = "".join(parts)
                if stop_after_code and _FENCE.search(text):
                    finish = "stop"
                    break
                if is_degenerate(text):
                    finish = "degenerate"
                    break
        if hasattr(stream, "close"):
            stream.close()
        self.last_finish_reason = finish  # "length" / "degenerate" = cut off
        answer = "".join(parts)
        print(f"[LlamaCppBackend] Generated {len(answer)} chars ({self.last_finish_reason})")
        return answer


# backwards compatible name of the backend
Phi3MiniBackend = LlamaCppBackend


if __name__ == "__main__":
    from agent import main

    main()
