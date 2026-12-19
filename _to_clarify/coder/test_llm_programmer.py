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

    def create_chat_completion(self, messages, max_tokens, temperature, repeat_penalty):
        self.calls.append((messages, max_tokens, temperature, repeat_penalty))
        return {"choices": [{"message": {"content": "```python\nx = 1\n```"}}]}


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


def test_generate_uses_chat_api_and_config(env):
    touch(env / "models" / "qwen2.5-coder-3b-instruct-q4_k_m.gguf")
    b = lp.LlamaCppBackend(lp.ModelConfig(temperature=0.1, max_tokens=99999, n_ctx=4096))
    assert b.generate("hi") == "```python\nx = 1\n```"
    messages, max_tokens, temperature, repeat_penalty = FakeLlama.instances[0].calls[0]
    assert messages == [{"role": "user", "content": "hi"}] and temperature == 0.1 and repeat_penalty == 1.05
    assert max_tokens == 2048  # capped at n_ctx // 2


# ---------------- programmer ----------------
class StubBackend:
    def __init__(self, answers, finish=None):
        self.answers, self.finish, self.prompts, self.kw = list(answers), list(finish or []), [], []
        self.last_finish_reason = None

    def generate(self, prompt, **kw):
        self.prompts.append(prompt)
        self.kw.append(kw)
        self.last_finish_reason = self.finish.pop(0) if self.finish else None
        return self.answers.pop(0)


GOOD_TESTS = "```python\nfrom module import greet\n\n\ndef test_greet():\n    assert greet('Max') == 'Hi Max'\n```"


def test_programmer_flow_strips_fences_and_fixes_code(tmp_path):
    tests = "```python\nfrom module import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n```"
    bad = "Here:\n```python\ndef add(a, b):\n    return a - b\n```"
    good = "```python\ndef add(a, b):\n    return a + b\n```"
    backend = StubBackend([tests, bad, good])
    p = lp.LlamaProgrammer(str(tmp_path / "ws"), backend, "add numbers")
    p.generate_tests("req")
    p.generate_code("req")
    assert "```" not in (p.tests_dir / "test_generated.py").read_text()
    assert not p.run_tests()
    p.update_code((p.logs_dir / "pytest_last.log").read_text())
    update_prompt = backend.prompts[-1]
    assert "return a - b" in update_prompt and "def test_add" in update_prompt  # module + tests are in the prompt
    assert p.run_tests() and p.state["tests_passed"]


def test_run_tests_with_relative_workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = lp.LlamaProgrammer("./rel/ws", StubBackend([]), "")
    (p.tests_dir / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    assert p.run_tests()


def test_qwen3_selectable_by_key(env):
    f = touch(env / "models" / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
    b = lp.LlamaCppBackend(lp.ModelConfig(model_name="qwen3-4b-instruct-2507"))
    assert b.model_path == f and b.model_key == "qwen3-4b-instruct-2507"


def test_script_style_module_without_required_name_is_repaired(tmp_path):
    """Regression: model wrote a demo script (prints on import) instead of defining `greet`."""
    tests = "```python\nfrom module import greet\n\n\ndef test_greet():\n    assert greet('Max') == 'Hi Max'\n```"
    script = "```python\nprint('Good morning Max')\n```"
    fixed = "```python\ndef greet(name):\n    return f'Hi {name}'\n```"
    backend = StubBackend([tests, script, fixed])
    p = lp.LlamaProgrammer(str(tmp_path / "ws"), backend, "greet people")
    p.generate_tests("req")
    code = p.generate_code("req")
    assert "def greet" in code and len(backend.prompts) == 3
    assert "from module import greet" in backend.prompts[1]  # code generation sees the tests
    assert "does not define: greet" in backend.prompts[2]
    assert p.run_tests()


def test_still_invalid_after_repairs_is_written_and_reported(tmp_path, capsys):
    good_tests = "```python\nfrom module import f\n\n\ndef test_f():\n    assert f() == 1\n```"
    backend = StubBackend([good_tests] + ["```python\nx = 1\n```"] * 3)
    p = lp.LlamaProgrammer(str(tmp_path / "ws"), backend, "")
    p.generate_tests("r")
    p.generate_code("r")
    assert len(backend.prompts) == 1 + 1 + p.MAX_REPAIRS  # bounded
    assert "WARNING: module.py still invalid" in capsys.readouterr().out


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


def test_degenerate_tests_are_regenerated_with_feedback_and_stronger_penalty(tmp_path):
    backend = StubBackend(["```python\n" + degenerate_tests() + "```", GOOD_TESTS])
    p = lp.LlamaProgrammer(str(tmp_path / "ws"), backend, "")
    p.generate_tests("req")
    assert len(backend.prompts) == 2
    assert "was rejected" in backend.prompts[1] and "repeated" in backend.prompts[1]
    assert backend.kw[0]["max_tokens"] == p.TESTS_MAX_TOKENS
    assert backend.kw[1]["repeat_penalty"] > backend.kw[0]["repeat_penalty"]
    assert "def test_greet():" in (p.tests_dir / "test_generated.py").read_text()
    assert not p.refine_tests().needs_more_refinement


def test_cut_off_tests_trigger_retry(tmp_path):
    cut = "```python\nfrom module import greet\n\n\ndef test_a():\n    assert greet('x') == 'Hi x'\n\n\ndef test_b():\n    assert greet('"
    backend = StubBackend([cut, GOOD_TESTS], finish=["length", "stop"])
    p = lp.LlamaProgrammer(str(tmp_path / "ws"), backend, "")
    p.generate_tests("req")
    assert len(backend.prompts) == 2 and "cut off" in backend.prompts[1]


def test_unfixable_tests_keep_the_best_attempt_and_warn(tmp_path, capsys):
    backend = StubBackend(
        [
            "```python\n" + degenerate_tests(30) + "```",
            "```python\ndef (\n```",
            "```python\n" + degenerate_tests(5) + "```",
        ]
    )
    p = lp.LlamaProgrammer(str(tmp_path / "ws"), backend, "")
    p.generate_tests("req")
    assert len(backend.prompts) == p.MAX_TEST_ATTEMPTS
    assert "WARNING: generated tests still have issues" in capsys.readouterr().out
    assert (p.tests_dir / "test_generated.py").read_text().strip()  # best attempt is kept, never an empty file
