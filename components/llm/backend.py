"""llama.cpp (GGUF) backend: finds or downloads a model that fits the machine and generates with it.

Setup (pick the line that matches your hardware):
    pip install huggingface-hub
    CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python    # Apple Silicon
    CMAKE_ARGS="-DGGML_CUDA=on"  pip install llama-cpp-python    # NVIDIA
    pip install llama-cpp-python                                  # CPU only
"""

import glob
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from components.llm.catalog import CODER_CATALOG, ModelSpec, select_models
from components.llm.hardware import detect_hardware
from components.llm.text import _FENCE, is_degenerate

MODELS_DIR = Path("./models")
SYSTEM_TOKENS_RESERVE = 120  # chat template + system prompt
DEFAULT_SYSTEM = "<backend default>"


@dataclass
class ModelConfig:
    model_name: str = "auto"  # "auto", a catalog key, or a path to a .gguf file
    temperature: float = 0.2  # code and JSON generation: low temperature is more reliable than 0.7
    max_tokens: int = 2048
    repeat_penalty: float = 1.05  # small models fall into repetition loops without it
    n_ctx: int = 4096  # prompt + answer; KV-cache memory grows linearly with it
    memory_budget_gb: float | None = None  # override the detected usable memory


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

    def __init__(
        self,
        model_config: ModelConfig,
        catalog: tuple[ModelSpec, ...] = CODER_CATALOG,
        system_prompt: str | None = None,
        extra_model_dirs: tuple[Path, ...] = (),
    ):
        self.catalog = catalog
        self.system_prompt = system_prompt
        self.extra_model_dirs = tuple(Path(d) for d in extra_model_dirs)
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

    def _find_local(self, spec: ModelSpec) -> Path | None:
        """Any known filename of the spec in the local model folder or the HF / llama.cpp caches."""
        names = {filename.lower() for _, filename in spec.sources}
        for d in [*self.extra_model_dirs, *self._local_dirs()]:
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
            except Exception as e:  # 404 / removed repo / network / gated: try the next source
                errors.append(f"{repo}/{filename}: {type(e).__name__}: {e}")
                print(f"[LlamaCppBackend] Source failed: {errors[-1]}")
        raise RuntimeError(f"All sources for '{spec.key}' failed:\n  " + "\n  ".join(errors))

    def _candidates(self, model_name: str) -> list[ModelSpec]:
        """Catalog entries for ``"auto"`` (in preference order) or for one model name."""
        if model_name == "auto":
            return select_models(self.hardware, self.n_ctx, self.catalog)
        wanted = model_name.lower()
        spec = next((m for m in self.catalog if m.key == wanted), None)
        if spec is None:  # old style names like "Phi-3-mini-4k-instruct-q4"
            spec = next((m for m in self.catalog if any(f.lower().startswith(wanted) for _, f in m.sources)), None)
        if spec is None:
            raise ValueError(
                f"Unknown model '{model_name}'. Use 'auto', a .gguf path or one of: {[m.key for m in self.catalog]}"
            )
        if spec.needs_at(self.n_ctx) > self.hardware.budget_gb:
            print(
                f"[LlamaCppBackend] WARNING: {spec.key} needs about {spec.needs_at(self.n_ctx):.1f} GB, "
                f"only {self.hardware.budget_gb:.1f} GB usable."
            )
        return [spec]

    def _resolve_model(self, model_name: str) -> tuple[Path, str]:
        # explicit file
        if model_name.lower().endswith(".gguf"):
            path = Path(model_name).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"GGUF file not found: {path}")
            return path, path.stem

        candidates = self._candidates(model_name)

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
            except Exception as e:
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
        system: str | None = DEFAULT_SYSTEM,
        stop_after_code: bool = True,
        response_format: dict | None = None,
        timeout: float | None = None,
    ) -> str:
        """Answer to ``prompt``. Streams, and with ``stop_after_code`` ends as soon as one code block is closed
        (models like to append explanations: tokens that cost time and that nobody reads) or when the answer is
        a repetition loop (``last_finish_reason`` is then ``"degenerate"``).

        ``system`` defaults to the backend's ``system_prompt`` (``None``: no system message). ``response_format``
        (``{"type": "json_object", "schema": ...}``) makes llama.cpp constrain the answer with a grammar.
        After ``timeout`` seconds the stream is stopped (``last_finish_reason`` is ``"timeout"``); the check runs
        between tokens, so it cannot interrupt the processing of the prompt."""
        if system == DEFAULT_SYSTEM:
            system = self.system_prompt
        constraint = {} if response_format is None else {"response_format": response_format}
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        stream = self._llm.create_chat_completion(
            messages=messages,
            max_tokens=min(max_tokens or self.max_tokens, self.max_tokens),
            temperature=self.temperature if temperature is None else temperature,
            repeat_penalty=self.repeat_penalty if repeat_penalty is None else repeat_penalty,
            seed=seed,
            stream=True,
            **constraint,
        )
        parts: list[str] = []
        finish = None
        deadline = None if timeout is None else time.monotonic() + timeout
        for chunk in stream:
            if deadline is not None and time.monotonic() > deadline:
                finish = "timeout"
                break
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
