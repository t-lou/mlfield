"""Local LLM programmer: generates pytest tests + implementation with a llama.cpp (GGUF) model.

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
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

MODELS_DIR = Path("./models")


@dataclass
class TestRefinementResult:
    needs_more_refinement: bool
    issues: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)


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


class LLMProgrammer(ABC):
    def __init__(self, workspace: str, model: str, init_req: str):
        self.workspace = Path(workspace)
        if not self.workspace.exists():
            self.workspace.mkdir(parents=True)
        self.model = model

        self.req_dir = self.workspace / "req"
        self.tests_dir = self.workspace / "tests"
        self.src_dir = self.workspace / "src"
        self.logs_dir = self.workspace / "logs"

        self._ensure_structure()

        self.state = {
            "requirements_loaded": False,
            "tests_generated": False,
            "tests_frozen": False,
            "code_generated": False,
            "tests_passed": False,
        }

    # ---------------------------------------------------------
    # Workspace setup
    # ---------------------------------------------------------
    def _ensure_structure(self):
        for d in [self.req_dir, self.tests_dir, self.src_dir, self.logs_dir]:
            d.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # Git helpers
    # ---------------------------------------------------------
    def _git(self, *args):
        subprocess.run(["git", "-C", str(self.workspace), *args], check=True)

    def commit(self, message: str):
        return  # need to solve the gitignore conflict first
        self._git("add", ".")
        self._git("commit", "-m", message)

    # ---------------------------------------------------------
    # LLM call placeholder
    # ---------------------------------------------------------
    @abstractmethod
    def _llm(self, prompt: str) -> str:
        """
        Replace this with your actual model call.
        Could be local (llama.cpp, vLLM) or remote (OpenAI, etc.)
        """

    # ---------------------------------------------------------
    # Stage 1: Load requirements
    # ---------------------------------------------------------
    def load_req(self, filename: Path = Path("raw.txt")) -> str:
        if filename.exists():
            req_path = filename
        elif (self.req_dir / filename).exists():
            req_path = self.req_dir / filename
        else:
            raise FileNotFoundError(f"File not found: {filename}")
        text = req_path.read_text()
        print(f"[load_req] Loaded requirements: {text}")
        return text

    # ---------------------------------------------------------
    # Stage 2: Generate tests
    # ---------------------------------------------------------
    @abstractmethod
    def generate_tests(self, req_text: str) -> str:
        pass

    # ---------------------------------------------------------
    # Stage 3: Refine tests
    # ---------------------------------------------------------
    @abstractmethod
    def refine_tests(self) -> TestRefinementResult:
        pass

    # ---------------------------------------------------------
    # Stage 4: Generate initial API / code
    # ---------------------------------------------------------
    @abstractmethod
    def generate_api(self, req_text: str) -> str:
        pass

    # ---------------------------------------------------------
    # Stage 5: Update code (patching)
    # ---------------------------------------------------------
    @abstractmethod
    def update_code(self, failing_output: str | None = None) -> str:
        """
        failing_output: pytest output or error message
        """

    # ---------------------------------------------------------
    # Stage 6: Run tests
    # ---------------------------------------------------------
    @abstractmethod
    def run_tests(self) -> bool:
        """
        Returns True if tests pass, False otherwise.
        """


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
        self._llm = llama_cpp.Llama(
            model_path=str(self.model_path),
            n_ctx=model_config.n_ctx,
            n_gpu_layers=-1 if offload else 0,  # the selected model fits the budget -> offload everything
            verbose=False,
        )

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

    def generate(
        self,
        prompt: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
        repeat_penalty: float | None = None,
    ) -> str:
        output = self._llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=min(max_tokens or self.max_tokens, self.max_tokens),
            temperature=self.temperature if temperature is None else temperature,
            repeat_penalty=self.repeat_penalty if repeat_penalty is None else repeat_penalty,
        )
        choice = output["choices"][0]
        self.last_finish_reason = choice.get("finish_reason")  # "length" = cut off by max_tokens
        answer = choice["message"]["content"] or ""
        print(f"[LlamaCppBackend] Generated {len(answer)} chars ({self.last_finish_reason})")
        return answer


class LlamaProgrammer(LLMProgrammer):
    """
    Concrete implementation for:
    - Python code generation
    - pytest test generation
    - llama.cpp backend (any GGUF chat model)
    """

    MAX_LOG_CHARS = 3000  # tail of the pytest output handed back to the model
    MAX_TEST_ATTEMPTS = 3
    TESTS_MAX_TOKENS = 1024  # a test file longer than this is degenerate anyway
    MAX_REPAIRS = 2  # re-prompts when module.py does not define what the tests import
    CODE_RULES = (
        "Define the functions/classes the tests import, with exactly those names and signatures. "
        "No top-level side effects: no print/input/demo calls at import time "
        '(put any demo under `if __name__ == "__main__":`).'
    )

    @staticmethod
    def _read(path: Path) -> str:
        return path.read_text() if path.exists() else ""

    def _check_module(self, code: str) -> str | None:
        """Cheap deterministic check before pytest: does module.py parse and define what the tests import?"""
        defined = defined_names(code)
        if defined is None:
            return "it has a syntax error"
        missing = sorted(imported_names(self._read(self.tests_dir / "test_generated.py")) - defined)
        return f"it does not define: {', '.join(missing)}" if missing else None

    def _write_module(self, code: str, prompt: str) -> str:
        for attempt in range(self.MAX_REPAIRS + 1):
            problem = self._check_module(code)
            if problem is None:
                break
            if attempt == self.MAX_REPAIRS:
                print(f"[LlamaProgrammer] WARNING: module.py still invalid: {problem}")
                break
            print(f"[LlamaProgrammer] module.py rejected ({problem}), re-prompting")
            code = self._extract(
                self._llm(
                    f"{prompt}\nYour previous answer was rejected because {problem}.\n"
                    f"Previous answer:\n```python\n{code}\n```\n"
                    "Return the corrected full file in one python code block."
                )
            )
        (self.src_dir / "module.py").write_text(code)
        return code

    def __init__(self, workspace: str, backend: LlamaCppBackend, init_req: str):
        super().__init__(workspace, model=backend, init_req=init_req)
        self.backend = backend
        self.init_req = init_req

    # -------------------------
    # LLM call
    # -------------------------
    def _llm(self, prompt: str, **sampling) -> str:
        return self.backend.generate(prompt, **sampling)

    def _truncated(self) -> bool:
        return getattr(self.backend, "last_finish_reason", None) == "length"

    def _extract(self, raw: str) -> str:
        """Code from an answer; if the answer was cut off, keep the part that still parses."""
        code = extract_code(raw)
        return salvage_python(code) if self._truncated() else code

    # -------------------------
    # Generate tests
    # -------------------------
    def generate_tests(self, req_text: str) -> str:
        prompt = f"""
Write a SHORT pytest test file for the requirements below.

Rules:
- Between 3 and {MAX_TESTS} test functions. Each tests ONE behaviour with 1-4 assert statements.
- Derive expected values ONLY from the requirements: use the exact wording/format given there. Do not invent behaviour.
- Fixed inputs only. Deterministic: no randomness, no current time, no network.
- No loops and no near-identical copies of a test; use @pytest.mark.parametrize for several inputs.
- Never test that outputs "differ each time" or that equal inputs give different outputs.
- The implementation lives in the module `module` (src/module.py): `from module import ...`.
  If the requirements do not name the functions, choose clear names; import every tested name explicitly.

Shape of a good answer:
```python
import pytest
from module import add


def test_add_two_positive_numbers():
    assert add(2, 3) == 5


@pytest.mark.parametrize("a, b, expected", [(0, 0, 0), (-1, 1, 0)])
def test_add_edge_cases(a, b, expected):
    assert add(a, b) == expected
```

Return ONLY the test file in one python code block.

Requirements:
{req_text}
"""
        path = self.tests_dir / "test_generated.py"
        best_code, best_issues = "", None  # best attempt = fewest issues
        feedback = ""
        for attempt in range(self.MAX_TEST_ATTEMPTS):
            raw = self._llm(
                prompt + feedback,
                max_tokens=self.TESTS_MAX_TOKENS,
                repeat_penalty=1.05 + 0.05 * attempt,  # stronger against loops on every retry
            )
            code = self._extract(raw)
            cut_off = self._truncated()
            path.write_text(code)
            issues = self.refine_tests().issues + (["the answer was cut off, it is too long"] if cut_off else [])
            if best_issues is None or len(issues) < len(best_issues):
                best_code, best_issues = code, issues
            if not issues:
                break
            print(f"[LlamaProgrammer] tests rejected ({'; '.join(issues)}), attempt {attempt + 1}")
            feedback = (
                "\n\nYour previous test file was rejected:\n- "
                + "\n- ".join(issues)
                + "\nWrite a shorter, corrected file."
            )
        if best_issues:
            print(f"[LlamaProgrammer] WARNING: generated tests still have issues: {'; '.join(best_issues)}")
        path.write_text(best_code)

        self.state["tests_generated"] = True
        self.commit("[tests] generated")
        return best_code

    # -------------------------
    # Refine tests
    # -------------------------
    def refine_tests(self) -> TestRefinementResult:
        """Deterministic review of tests/test_generated.py (syntax, size, repetition, asserts, imports)."""
        issues = find_test_issues(self._read(self.tests_dir / "test_generated.py"))
        suggestions = ["Rewrite the tests: fewer, focused, no repetition."] if issues else []
        return TestRefinementResult(needs_more_refinement=bool(issues), issues=issues, suggestions=suggestions)

    # -------------------------
    # Generate initial code
    # -------------------------
    def generate_code(self, req_text: str) -> str:
        tests = self._read(self.tests_dir / "test_generated.py")
        tests_block = f"\nThe implementation must pass these tests:\n```python\n{tests}\n```\n" if tests else ""
        prompt = f"""
Write Python code that satisfies the following requirements.
Do NOT write tests. Only write the implementation.
{self.CODE_RULES}
Return ONLY the content of the file in one python code block.

Requirements:
{req_text}
{tests_block}"""
        code = self._write_module(self._extract(self._llm(prompt)), prompt)

        self.state["code_generated"] = True
        self.commit("[src] initial implementation")
        return code

    # -------------------------
    # Update code after failing tests
    # -------------------------
    def update_code(self, failing_output: str | None = None) -> str:
        current = self._read(self.src_dir / "module.py")
        tests = self._read(self.tests_dir / "test_generated.py")
        failing = (failing_output or "")[-self.MAX_LOG_CHARS :]
        prompt = f"""
The tests below fail against the current implementation.

Requirements:
{self.init_req}

Current module.py:
```python
{current}
```

Tests:
```python
{tests}
```

pytest output (tail):
{failing}

Provide a corrected full version of module.py that fixes the issues. Do not change the tests.
{self.CODE_RULES}
Return ONLY the full updated file content in one python code block.
"""
        new_code = self._write_module(self._extract(self._llm(prompt)), prompt)

        self.commit("[src] patch after failing tests")
        return new_code

    # -------------------------
    # Run tests
    # -------------------------
    def run_tests(self) -> bool:
        # tests import `module` from src/, which is not a package
        env = {
            **os.environ,
            # module.py is rewritten in place, possibly within the same second and with the same size:
            # a stale .pyc would then be considered valid and pytest would test the old code
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": os.pathsep.join(filter(None, [str(self.src_dir.resolve()), os.environ.get("PYTHONPATH")])),
        }
        result = subprocess.run(
            [sys.executable, "-m", "pytest", str(self.tests_dir.resolve())],  # cwd differs from a relative workspace
            cwd=self.workspace,
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )

        log_path = self.logs_dir / "pytest_last.log"
        log_path.write_text(result.stdout + "\n" + result.stderr)

        if result.returncode == 0:
            self.state["tests_passed"] = True
            return True

        return False

    def generate_api(self, req_text: str) -> str:
        # For this example, we skip separate API generation and do it in generate_code
        return self.generate_code(req_text)


# backwards compatible names
Phi3MiniBackend = LlamaCppBackend
Phi3MiniProgrammer = LlamaProgrammer


if __name__ == "__main__":
    # Example usage: python llm_programmer.py   (see the module docstring for setup)
    dir_base = Path(__file__).parent
    workspace = dir_base / "tests" / "ws"
    path_init_req = dir_base / "tests" / "test1_req.txt"
    assert path_init_req.exists(), f"Initial requirements file not found: {path_init_req}"
    init_req = path_init_req.read_text()

    model_config = ModelConfig(model_name="auto", temperature=0.2, max_tokens=2048)
    backend = LlamaCppBackend(model_config)
    programmer = LlamaProgrammer(workspace, backend, init_req)

    req_text = programmer.load_req(path_init_req)
    programmer.generate_tests(req_text)
    programmer.generate_code(req_text)

    MAX_ATTEMPTS = 5
    for attempt in range(MAX_ATTEMPTS):
        if programmer.run_tests():
            print("All tests passed! Code is ready.")
            break
        print(f"Tests failing, patch attempt {attempt + 1}/{MAX_ATTEMPTS}")
        programmer.update_code((programmer.logs_dir / "pytest_last.log").read_text())
    else:
        print(f"Tests still failing after {MAX_ATTEMPTS} attempts, see {programmer.logs_dir / 'pytest_last.log'}")
