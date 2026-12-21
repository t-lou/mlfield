"""Tests for model selection, download fallback and generation. No llama_cpp / network needed."""

from types import SimpleNamespace

import llm_programmer as lp
import pytest


def hw(backend, gb):
    return lp.Hardware(backend, gb)


# ---------------- hardware -> model ----------------
def test_budget_detection_cuda_4gb(monkeypatch):
    monkeypatch.setattr(lp, "_cuda_free_gb", lambda: 3.6)  # typical free VRAM on a 4 GB card
    h = lp.detect_hardware()
    assert h.backend == "cuda" and h.budget_gb == pytest.approx(3.24)


def test_budget_detection_8gb_mac(monkeypatch):
    monkeypatch.setattr(lp, "_cuda_free_gb", lambda: None)
    monkeypatch.setattr(lp, "_is_apple_silicon", lambda: True)
    monkeypatch.setattr(lp, "_system_ram_gb", lambda: 8.0)
    h = lp.detect_hardware()
    assert h.backend == "metal" and h.budget_gb == pytest.approx(5.2)


def test_budget_override(monkeypatch):
    monkeypatch.setattr(lp, "_cuda_free_gb", lambda: None)
    monkeypatch.setattr(lp, "_is_apple_silicon", lambda: False)
    assert lp.detect_hardware(2.5) == hw("cpu", 2.5)


@pytest.mark.parametrize(
    "backend, gb, expected",
    [
        ("cuda", 3.24, ["qwen2.5-coder-3b", "qwen2.5-coder-1.5b"]),  # 4 GB CUDA: Phi-3 (4k KV cache) must not be picked
        ("metal", 5.2, ["qwen2.5-coder-3b", "qwen3-4b-instruct-2507", "qwen2.5-coder-1.5b", "phi-3-mini"]),  # 8 GB Mac
        ("cuda", 3.5, ["qwen2.5-coder-3b", "qwen3-4b-instruct-2507", "qwen2.5-coder-1.5b"]),  # headless 4 GB card
        ("cpu", 2.0, ["qwen2.5-coder-1.5b"]),
        ("cpu", 0.5, ["qwen2.5-coder-1.5b"]),  # nothing fits -> smallest, with warning
    ],
)
def test_select_models(backend, gb, expected):
    assert [m.key for m in lp.select_models(hw(backend, gb))] == expected


def test_catalog_has_mirrors_for_every_model():
    assert all(len(m.sources) >= 2 for m in lp.MODEL_CATALOG)


# ---------------- extract_code ----------------
def test_extract_code_variants():
    assert lp.extract_code("Sure!\n```python\nx = 1\n```\nbye") == "x = 1\n"
    assert lp.extract_code("```py\na\n```\ntext\n```python\nlonger = 2\n```") == "longer = 2\n"
    assert lp.extract_code("x = 1\n") == "x = 1\n"
    assert lp.extract_code("```python\ndef f():\n    return 1") == "def f():\n    return 1\n"  # cut off


# ---------------- backend construction ----------------
class FakeLlama:
    instances = []  # noqa: RUF012

    def __init__(self, **kw):
        self.kw = kw
        self.calls = []
        FakeLlama.instances.append(self)

    answer = "```python\nx = 1\n```\nThis explanation should never be generated."

    def create_chat_completion(self, messages, max_tokens, temperature, repeat_penalty, seed=None, stream=False):
        self.calls.append((messages, max_tokens, temperature, repeat_penalty, seed, stream))
        self.consumed = 0

        def chunks():  # one chunk per line, as a streaming model would send
            for line in self.answer.splitlines(keepends=True):
                self.consumed += 1
                yield {"choices": [{"delta": {"content": line}, "finish_reason": None}]}
            yield {"choices": [{"delta": {}, "finish_reason": "stop"}]}

        return chunks()


def fake_llama_cpp(gpu=True):
    return SimpleNamespace(Llama=FakeLlama, llama_supports_gpu_offload=lambda: gpu)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(lp, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(lp.LlamaCppBackend, "_local_dirs", staticmethod(lambda: [tmp_path / "models"]))
    monkeypatch.setattr(lp, "_import_llama_cpp", lambda: fake_llama_cpp())
    monkeypatch.setattr(lp, "detect_hardware", lambda budget=None: hw("metal", 5.2))
    FakeLlama.instances.clear()
    return tmp_path


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return path


def test_local_file_beats_download_and_offloads(env, monkeypatch):
    local = touch(env / "models" / "Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf")  # a mirror's filename
    monkeypatch.setattr(lp, "_hf_download", lambda *a: pytest.fail("must not download"))
    b = lp.LlamaCppBackend(lp.ModelConfig())
    assert b.model_path == local and b.model_key == "qwen2.5-coder-1.5b"
    assert FakeLlama.instances[0].kw["n_gpu_layers"] == -1


def test_download_falls_back_over_mirrors_and_models(env, monkeypatch):
    tried = []

    def fake_download(repo, filename, local_dir):
        tried.append(repo)
        if repo.startswith("bartowski/Qwen2.5-Coder-1.5B"):  # only this mirror still exists
            return touch(local_dir / filename)
        raise RuntimeError("404 Not Found")

    monkeypatch.setattr(lp, "_hf_download", fake_download)
    b = lp.LlamaCppBackend(lp.ModelConfig())
    assert b.model_key == "qwen2.5-coder-1.5b"
    assert tried == [
        "Qwen/Qwen2.5-Coder-3B-Instruct-GGUF",
        "bartowski/Qwen2.5-Coder-3B-Instruct-GGUF",
        "unsloth/Qwen3-4B-Instruct-2507-GGUF",
        "lmstudio-community/Qwen3-4B-Instruct-2507-GGUF",
        "LocalScribe/Qwen3-4B-Instruct-2507-Q4_K_M",
        "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF",
        "bartowski/Qwen2.5-Coder-1.5B-Instruct-GGUF",
    ]


def test_all_sources_fail_lists_every_attempt(env, monkeypatch):
    def boom(repo, filename, local_dir):
        raise RuntimeError("gone")

    monkeypatch.setattr(lp, "_hf_download", boom)
    with pytest.raises(RuntimeError) as e:
        lp.LlamaCppBackend(lp.ModelConfig())
    assert "phi-3-mini" in str(e.value) and "microsoft/Phi-3-mini" in str(e.value)


def test_cpu_build_without_gpu_support_uses_no_offload(env, monkeypatch, capsys):
    monkeypatch.setattr(lp, "_import_llama_cpp", lambda: fake_llama_cpp(gpu=False))
    touch(env / "models" / "qwen2.5-coder-3b-instruct-q4_k_m.gguf")
    lp.LlamaCppBackend(lp.ModelConfig())
    assert FakeLlama.instances[0].kw["n_gpu_layers"] == 0
    assert "no GPU support" in capsys.readouterr().out


def test_explicit_path_catalog_key_and_legacy_name(env):
    f = touch(env / "my.gguf")
    assert lp.LlamaCppBackend(lp.ModelConfig(model_name=str(f))).model_path == f
    with pytest.raises(FileNotFoundError):
        lp.LlamaCppBackend(lp.ModelConfig(model_name=str(env / "nope.gguf")))
    with pytest.raises(ValueError):
        lp.LlamaCppBackend(lp.ModelConfig(model_name="gpt-17"))
    legacy = touch(env / "models" / "Phi-3-mini-4k-instruct-q4.gguf")
    assert lp.LlamaCppBackend(lp.ModelConfig(model_name="Phi-3-mini-4k-instruct-q4")).model_path == legacy


def test_generate_streams_stops_after_the_code_block_and_uses_system_prompt(env):
    touch(env / "models" / "qwen2.5-coder-3b-instruct-q4_k_m.gguf")
    b = lp.LlamaCppBackend(lp.ModelConfig(temperature=0.1, max_tokens=99999, n_ctx=4096))
    assert b.generate("hi", seed=7) == "```python\nx = 1\n```\n"  # the explanation after the block is not generated
    llama = FakeLlama.instances[0]
    messages, max_tokens, temperature, repeat_penalty, seed, stream = llama.calls[0]
    assert messages[0]["role"] == "system" and messages[1] == {"role": "user", "content": "hi"}
    assert (temperature, repeat_penalty, seed, stream, max_tokens) == (0.1, 1.05, 7, True, 2048)  # capped at n_ctx // 2
    assert llama.consumed == 3 and b.last_finish_reason == "stop"
    llama.answer = "```python\nx = 1\n```\ntail\n"
    assert b.generate("hi", stop_after_code=False).endswith("tail\n")


def test_generate_aborts_repetition_loops(env):
    touch(env / "models" / "qwen2.5-coder-3b-instruct-q4_k_m.gguf")
    b = lp.LlamaCppBackend(lp.ModelConfig())
    llama = FakeLlama.instances[0]
    llama.answer = "```python\n" + "assert greet('x') == 'Hi x'\n" * 50
    b.generate("hi")
    assert b.last_finish_reason == "degenerate" and llama.consumed < 15  # not 50 lines
    assert lp.is_degenerate("a\n" + "same line here\n" * 6) and not lp.is_degenerate("a\nb\nc\n")


def test_prompt_budget_leaves_room_for_the_answer(env):
    touch(env / "models" / "qwen2.5-coder-3b-instruct-q4_k_m.gguf")
    b = lp.LlamaCppBackend(lp.ModelConfig(n_ctx=4096, max_tokens=1024))
    assert b.prompt_char_budget(1024) == (4096 - 1024 - lp.SYSTEM_TOKENS_RESERVE) * 3
    assert b.prompt_char_budget(256) > b.prompt_char_budget(1024)


def test_qwen3_selectable_by_key(env):
    f = touch(env / "models" / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
    b = lp.LlamaCppBackend(lp.ModelConfig(model_name="qwen3-4b-instruct-2507"))
    assert b.model_path == f and b.model_key == "qwen3-4b-instruct-2507"


def test_defined_and_imported_names():
    assert lp.defined_names("import os.path\nX: int = 1\na, b = 1, 2\nclass C: ...\nasync def g(): ...") >= {
        "os",
        "X",
        "a",
        "b",
        "C",
        "g",
    }
    assert lp.defined_names("def (") is None
    assert lp.imported_names("from module import a, b as c\nfrom other import z\nfrom module import *") == {"a", "b"}


# ---------------- test-file quality gate (regression for the degenerate generated test) ----------------
GOOD_TESTS = "```python\nfrom module import greet\n\n\ndef test_greet():\n    assert greet('Max') == 'Hi Max'\n```"


def degenerate_tests(n=30):
    body = "\n".join(
        f"    # Test that the greeting is different each time\n    g{i} = greet(name, {i})\n    assert g != g{i}, 'x'"
        for i in range(n)
    )
    return f"from module import greet\n\n\ndef test_greet(name):\n    g = greet(name, 0)\n{body}\n"


def test_find_test_issues():
    assert lp.find_test_issues(GOOD_TESTS.split("```")[1].removeprefix("python\n")) == []
    assert any("repeated" in i for i in lp.find_test_issues(degenerate_tests()))
    assert any("syntax error" in i for i in lp.find_test_issues("def test_x(:\n"))
    assert any("no test functions" in i for i in lp.find_test_issues("from module import f\n"))
    assert any(
        "without any assert" in i for i in lp.find_test_issues("from module import f\n\n\ndef test_a():\n    f()\n")
    )
    assert any("no `from module" in i for i in lp.find_test_issues("def test_a():\n    assert True\n"))
    many = "from module import f\n" + "".join(f"\n\ndef test_{i}():\n    assert f({i}) == {i}\n" for i in range(20))
    assert any("at most" in i for i in lp.find_test_issues(many))
    assert (
        lp.find_test_issues(
            "from module import f\n\n\ndef test_r():\n    with pytest.raises(ValueError):\n        f(0)\n"
        )
        == []
    )


def test_salvage_python_drops_cut_off_tail():
    assert lp.salvage_python("a = 1\ndef f():\n    return 1\nb = 'unterminated") == "a = 1\ndef f():\n    return 1\n"
    assert lp.salvage_python("def (") == ""


