"""Local model backend (llama.cpp / GGUF) and the text utilities of the coder; the pipeline is in ``agent.py``.

The model is no longer hard-wired to one file. ``ModelConfig.model_name`` is one of

* ``"auto"``         - pick the best model from ``MODEL_CATALOG`` that fits this machine
                       (8 GB Apple-Silicon Mac or 4 GB CUDA card are the design targets),
* a catalog key      - e.g. ``"qwen2.5-coder-1.5b"``,
* a path to a ``.gguf`` file.

If a model (or one of its mirrors) cannot be found / downloaded, the next model that fits
the hardware is tried.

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
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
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


# Ordered by preference. The first entry that fits the hardware is used; if it cannot be
# obtained, the following entries that fit are tried. Phi-3-mini has no grouped-query
# attention (about 1.6 GB KV cache at 4k), so it only fits large budgets and is the last resort.
MODEL_CATALOG: tuple[ModelSpec, ...] = (
    ModelSpec(
        "qwen2.5-coder-3b",
        2.8,
        (
            ("Qwen/Qwen2.5-Coder-3B-Instruct-GGUF", "qwen2.5-coder-3b-instruct-q4_k_m.gguf"),
            ("bartowski/Qwen2.5-Coder-3B-Instruct-GGUF", "Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf"),
        ),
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
    ),
    ModelSpec(
        "qwen2.5-coder-1.5b",
        1.8,
        (
            ("Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF", "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"),
            ("bartowski/Qwen2.5-Coder-1.5B-Instruct-GGUF", "Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf"),
            ("unsloth/Qwen2.5-Coder-1.5B-Instruct-GGUF", "Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf"),
        ),
    ),
    ModelSpec(
        "phi-3-mini",
        4.5,
        (
            ("microsoft/Phi-3-mini-4k-instruct-gguf", "Phi-3-mini-4k-instruct-q4.gguf"),
            ("mzwing/Phi-3-mini-4k-instruct-GGUF", "Phi-3-mini-4k-instruct-Q4_K_M.gguf"),
        ),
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


def _cuda_free_gb() -> float | None:
    """Free memory of GPU 0 (the one llama.cpp uses by default), or None without NVIDIA GPU."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
        return float(out.strip().splitlines()[0]) / 1024  # MiB -> GiB
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def _system_ram_gb() -> float | None:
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


def _is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def detect_hardware(memory_budget_gb: float | None = None) -> Hardware:
    """
    CUDA : 90 % of the free VRAM of GPU 0.
    Metal: unified memory, macOS lets the GPU use roughly 2/3 of RAM (about 5.3 GB on an 8 GB Mac).
    CPU  : 60 % of the available RAM (the OS and Python need the rest).
    """
    free = _cuda_free_gb()
    if free is not None:
        return Hardware("cuda", memory_budget_gb or free * 0.9)
    ram = _system_ram_gb()
    if _is_apple_silicon() and ram is not None:
        return Hardware("metal", memory_budget_gb or ram * 0.65)
    return Hardware("cpu", memory_budget_gb or (ram * 0.6 if ram is not None else 4.0))


def select_models(hw: Hardware) -> list[ModelSpec]:
    """Catalog entries that fit, in preference order. Smallest model as a warned last resort."""
    fitting = [m for m in MODEL_CATALOG if m.needs_gb <= hw.budget_gb]
    if not fitting:
        smallest = min(MODEL_CATALOG, key=lambda m: m.needs_gb)
        print(
            f"[coder] WARNING: only {hw.budget_gb:.1f} GB usable on {hw.backend}, "
            f"{smallest.key} needs about {smallest.needs_gb} GB - expect swapping or failure."
        )
        return [smallest]
    return fitting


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
        print(f"[LlamaCppBackend] Hardware: {self.hardware.backend}, usable {self.hardware.budget_gb:.1f} GB")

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
            candidates = select_models(self.hardware)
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
            if spec.needs_gb > self.hardware.budget_gb:
                print(
                    f"[LlamaCppBackend] WARNING: {spec.key} needs about {spec.needs_gb} GB, "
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
