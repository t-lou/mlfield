"""Tests for model selection, download fallback and generation. No llama_cpp / network needed."""

from types import SimpleNamespace

import pytest

from components.llm import backend, catalog, hardware, text


def hw(backend_name, gb):
    return hardware.Hardware(backend_name, gb)


def test_budget_detection_cuda_4gb(monkeypatch):
    monkeypatch.setattr(hardware, "_cuda_free_gb", lambda: 3.6)  # typical free VRAM on a 4 GB card
    h = hardware.detect_hardware()
    assert h.backend == "cuda" and h.budget_gb == pytest.approx(3.24)


def test_budget_detection_8gb_mac(monkeypatch):
    monkeypatch.setattr(hardware, "_cuda_free_gb", lambda: None)
    monkeypatch.setattr(hardware, "_is_apple_silicon", lambda: True)
    monkeypatch.setattr(hardware, "_system_ram_gb", lambda: 8.0)
    h = hardware.detect_hardware()
    assert h.backend == "metal" and h.budget_gb == pytest.approx(5.2)


def test_budget_override(monkeypatch):
    monkeypatch.setattr(hardware, "_cuda_free_gb", lambda: None)
    monkeypatch.setattr(hardware, "_is_apple_silicon", lambda: False)
    assert hardware.detect_hardware(2.5) == hw("cpu", 2.5)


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
    assert [m.key for m in catalog.select_models(hw(backend, gb))] == expected


def test_catalog_has_mirrors_for_every_model():
    assert all(len(m.sources) >= 2 for m in catalog.CODER_CATALOG)


def test_extract_code_variants():
    assert text.extract_code("Sure!\n```python\nx = 1\n```\nbye") == "x = 1\n"
    assert text.extract_code("```py\na\n```\ntext\n```python\nlonger = 2\n```") == "longer = 2\n"
    assert text.extract_code("x = 1\n") == "x = 1\n"
    assert text.extract_code("```python\ndef f():\n    return 1") == "def f():\n    return 1\n"  # cut off


class FakeLlama:
    instances = []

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
    monkeypatch.setattr(backend, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(backend.LlamaCppBackend, "_local_dirs", staticmethod(lambda: [tmp_path / "models"]))
    monkeypatch.setattr(backend, "_import_llama_cpp", lambda: fake_llama_cpp())
    monkeypatch.setattr(backend, "detect_hardware", lambda budget=None: hw("metal", 5.2))
    FakeLlama.instances.clear()
    return tmp_path


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return path


def test_local_file_beats_download_and_offloads(env, monkeypatch):
    local = touch(env / "models" / "Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf")  # a mirror's filename
    monkeypatch.setattr(backend, "_hf_download", lambda *a: pytest.fail("must not download"))
    b = backend.LlamaCppBackend(backend.ModelConfig())
    assert b.model_path == local and b.model_key == "qwen2.5-coder-1.5b"
    assert FakeLlama.instances[0].kw["n_gpu_layers"] == -1


def test_download_falls_back_over_mirrors_and_models(env, monkeypatch):
    tried = []

    def fake_download(repo, filename, local_dir):
        tried.append(repo)
        if repo.startswith("bartowski/Qwen2.5-Coder-1.5B"):  # only this mirror still exists
            return touch(local_dir / filename)
        raise RuntimeError("404 Not Found")

    monkeypatch.setattr(backend, "_hf_download", fake_download)
    b = backend.LlamaCppBackend(backend.ModelConfig())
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

    monkeypatch.setattr(backend, "_hf_download", boom)
    with pytest.raises(RuntimeError) as e:
        backend.LlamaCppBackend(backend.ModelConfig())
    assert "phi-3-mini" in str(e.value) and "microsoft/Phi-3-mini" in str(e.value)


def test_cpu_build_without_gpu_support_uses_no_offload(env, monkeypatch, capsys):
    monkeypatch.setattr(backend, "_import_llama_cpp", lambda: fake_llama_cpp(gpu=False))
    touch(env / "models" / "qwen2.5-coder-3b-instruct-q4_k_m.gguf")
    backend.LlamaCppBackend(backend.ModelConfig())
    assert FakeLlama.instances[0].kw["n_gpu_layers"] == 0
    assert "no GPU support" in capsys.readouterr().out


def test_explicit_path_catalog_key_and_legacy_name(env):
    f = touch(env / "my.gguf")
    assert backend.LlamaCppBackend(backend.ModelConfig(model_name=str(f))).model_path == f
    with pytest.raises(FileNotFoundError):
        backend.LlamaCppBackend(backend.ModelConfig(model_name=str(env / "nope.gguf")))
    with pytest.raises(ValueError):
        backend.LlamaCppBackend(backend.ModelConfig(model_name="gpt-17"))
    legacy = touch(env / "models" / "Phi-3-mini-4k-instruct-q4.gguf")
    assert backend.LlamaCppBackend(backend.ModelConfig(model_name="Phi-3-mini-4k-instruct-q4")).model_path == legacy


def test_generate_streams_stops_after_the_code_block_and_uses_system_prompt(env):
    touch(env / "models" / "qwen2.5-coder-3b-instruct-q4_k_m.gguf")
    b = backend.LlamaCppBackend(
        backend.ModelConfig(temperature=0.1, max_tokens=99999, n_ctx=4096), system_prompt="be brief"
    )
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
    b = backend.LlamaCppBackend(backend.ModelConfig())
    llama = FakeLlama.instances[0]
    llama.answer = "```python\n" + "assert greet('x') == 'Hi x'\n" * 50
    b.generate("hi")
    assert b.last_finish_reason == "degenerate" and llama.consumed < 15  # not 50 lines
    assert text.is_degenerate("a\n" + "same line here\n" * 6) and not text.is_degenerate("a\nb\nc\n")


def test_prompt_budget_leaves_room_for_the_answer(env):
    touch(env / "models" / "qwen2.5-coder-3b-instruct-q4_k_m.gguf")
    b = backend.LlamaCppBackend(backend.ModelConfig(n_ctx=4096, max_tokens=1024))
    assert b.prompt_char_budget(1024) == (4096 - 1024 - backend.SYSTEM_TOKENS_RESERVE) * 3
    assert b.prompt_char_budget(256) > b.prompt_char_budget(1024)


def test_qwen3_selectable_by_key(env):
    f = touch(env / "models" / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
    b = backend.LlamaCppBackend(backend.ModelConfig(model_name="qwen3-4b-instruct-2507"))
    assert b.model_path == f and b.model_key == "qwen3-4b-instruct-2507"


def fake_run(stdout):
    return lambda *a, **kw: SimpleNamespace(stdout=stdout, returncode=0)


def test_vram_and_unified_memory_budgets():
    assert hardware.usable_vram_gb(3.6) == pytest.approx(3.24)  # small cards: 10 % margin
    assert hardware.usable_vram_gb(11.7) == pytest.approx(10.9)  # 12 GB card: fixed 0.8 GB reserve, not 1.2 GB
    assert hardware.usable_vram_gb(47.0) == pytest.approx(46.2)
    assert [hardware.metal_budget_gb(r) for r in (8, 16, 32)] == pytest.approx([5.2, 10.4, 20.8])
    assert [hardware.metal_budget_gb(r) for r in (48, 64)] == [36.0, 48.0]  # 3/4 from 48 GB on
    assert hardware.metal_budget_gb(64, wired_limit_gb=56) == 55.5  # a limit raised with iogpu.wired_limit_mb
    assert hardware.metal_budget_gb(16, wired_limit_gb=40) == 15.5  # never more than the RAM


def test_nvidia_smi_output_is_parsed_per_gpu(monkeypatch):
    out = "NVIDIA GeForce RTX 3060, 12288, 11800\nNVIDIA RTX A4000, 16376, 15000\n"
    monkeypatch.setattr(hardware.subprocess, "run", fake_run(out))
    devices = hardware._cuda_devices()
    assert [d[0] for d in devices] == ["NVIDIA GeForce RTX 3060", "NVIDIA RTX A4000"]
    assert devices[0][1:] == pytest.approx((12.0, 11800 / 1024))
    assert hardware._cuda_free_gb() == pytest.approx((11800 + 15000) / 1024)
    monkeypatch.setattr(hardware.subprocess, "run", lambda *a, **kw: (_ for _ in ()).throw(FileNotFoundError()))
    assert hardware._cuda_devices() == [] and hardware._cuda_free_gb() is None


def test_multi_gpu_budget_adds_up_and_report_lists_every_card(monkeypatch):
    monkeypatch.setattr(hardware, "_cuda_devices", lambda: [("A", 24.0, 23.0), ("B", 24.0, 22.0)])
    monkeypatch.setattr(hardware, "_cuda_free_gb", lambda: 45.0)
    h = hardware.detect_hardware()
    assert h.backend == "cuda" and h.name == "A + B" and h.total_gb == 48.0
    assert h.budget_gb == pytest.approx(hardware.usable_vram_gb(23) + hardware.usable_vram_gb(22))
    report = catalog.hardware_report(h)
    assert "GPU A: 24.0 GB total, 23.0 GB free" in report and "GPU B" in report
    assert (
        hardware.detect_hardware(30.0).budget_gb == 30.0 and hardware.detect_hardware(30.0).gpus
    )  # override keeps the details


def test_apple_silicon_budget_chip_and_free_ram(monkeypatch):
    monkeypatch.setattr(hardware, "_cuda_devices", list)
    monkeypatch.setattr(hardware, "_cuda_free_gb", lambda: None)
    monkeypatch.setattr(hardware, "_is_apple_silicon", lambda: True)
    monkeypatch.setattr(hardware, "_system_ram_gb", lambda: 48.0)
    monkeypatch.setattr(hardware, "_mac_wired_limit_gb", lambda: None)
    monkeypatch.setattr(hardware, "_mac_chip", lambda: "Apple M4 Max")
    monkeypatch.setattr(hardware, "_mac_ram_available_gb", lambda: 20.0)
    h = hardware.detect_hardware()
    assert (h.backend, h.budget_gb, h.name, h.total_gb, h.available_gb) == ("metal", 36.0, "Apple M4 Max", 48.0, 20.0)
    assert "only 20.0 GB of RAM are free" in catalog.hardware_report(h)  # less free than the budget: warn
    monkeypatch.setattr(hardware, "_mac_wired_limit_gb", lambda: 44.0)
    assert hardware.detect_hardware().budget_gb == 43.5


def test_vm_stat_and_wired_limit_parsing(monkeypatch):
    vm = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:      100000.\n"
        "Pages inactive:  50000.\nPages speculative: 10000.\nPages purgeable: 5000.\nPages wired down: 99999.\n"
    )
    monkeypatch.setattr(hardware.subprocess, "run", fake_run(vm))
    assert hardware._mac_ram_available_gb() == pytest.approx(165000 * 16384 / 2**30)
    monkeypatch.setattr(hardware.subprocess, "run", fake_run("0\n"))
    assert hardware._mac_wired_limit_gb() is None  # 0 = macOS default
    monkeypatch.setattr(hardware.subprocess, "run", fake_run("57344\n"))
    assert hardware._mac_wired_limit_gb() == 56.0


@pytest.mark.parametrize(
    "backend, gb, expected_first",
    [
        ("cuda", hardware.usable_vram_gb(11.7), "qwen2.5-coder-14b"),  # headless 12 GB card
        ("cuda", hardware.usable_vram_gb(10.2), "qwen2.5-coder-7b-q8"),  # 12 GB card with a desktop running
        ("metal", hardware.metal_budget_gb(16), "qwen2.5-coder-14b"),  # 16 GB Mac
        ("metal", hardware.metal_budget_gb(32), "qwen3-coder-30b-a3b"),
        ("cuda", hardware.usable_vram_gb(23.5), "qwen3-coder-30b-a3b"),  # 24 GB card
        ("cuda", hardware.usable_vram_gb(47.0), "qwen3-coder-30b-a3b-q8"),  # 48 GB card
        ("metal", hardware.metal_budget_gb(48), "qwen3-coder-30b-a3b-q8"),  # 48 GB Mac: 36 GB for the GPU
        ("metal", hardware.metal_budget_gb(64), "qwen3-coder-30b-a3b-q8"),
    ],
)
def test_memory_tiers_get_their_model(backend, gb, expected_first):
    assert catalog.select_models(hw(backend, gb))[0].key == expected_first


def test_the_32b_dense_model_is_the_fallback_of_the_moe_on_big_machines():
    keys = [m.key for m in catalog.select_models(hw("cuda", 46.2))]
    assert keys[:4] == ["qwen3-coder-30b-a3b-q8", "qwen2.5-coder-32b-q6", "qwen3-coder-30b-a3b", "qwen2.5-coder-32b"]


def test_context_length_changes_what_fits():
    spec = next(m for m in catalog.CODER_CATALOG if m.key == "qwen2.5-coder-14b")
    assert spec.needs_at(4096) == spec.needs_gb and spec.needs_at(8192) == pytest.approx(spec.needs_gb + spec.kv_gb_4k)
    assert spec.needs_at(2048) < spec.needs_gb
    budget = hardware.usable_vram_gb(11.7)  # 10.9 GB
    assert catalog.select_models(hw("cuda", budget), 4096)[0].key == "qwen2.5-coder-14b"
    assert catalog.select_models(hw("cuda", budget), 8192)[0].key == "qwen2.5-coder-7b-q8"  # 11.1 GB no longer fit
    assert catalog.max_context(spec, budget) == 4096 and catalog.max_context(spec, 5) == 0
    phi = next(m for m in catalog.CODER_CATALOG if m.key == "phi-3-mini")
    assert catalog.max_context(phi, 100) == 4096  # trained for 4k only


def test_proposals_and_report_for_a_12_gb_card():
    h = hw("cuda", hardware.usable_vram_gb(11.7))
    proposals = catalog.propose_models(h)
    assert [p.status for p in proposals].count("recommended") == 1
    best = next(p for p in proposals if p.status == "recommended")
    assert best.spec.key == "qwen2.5-coder-14b" and best.headroom_gb == pytest.approx(10.9 - 10.3)
    assert all(p.status == "too big" for p in proposals if p.needs_gb > 10.9)
    report = catalog.hardware_report(h)
    assert "qwen2.5-coder-14b" in report and "<- recommended" in report
    assert "Next step up: qwen3-coder-30b-a3b needs 9.1 GB more" in report  # 20.0 - 10.9


def test_catalog_numbers_are_consistent():
    keys = [m.key for m in catalog.CODER_CATALOG]
    assert len(keys) == len(set(keys))
    for m in catalog.CODER_CATALOG:
        overhead = m.needs_gb - m.file_gb - m.kv_gb_4k
        assert 0.2 <= overhead <= 1.6, (m.key, overhead)  # compute buffers and runtime, not a typo
        assert len({repo for repo, _ in m.sources}) == len(m.sources) >= 2


def test_download_is_refused_up_front_without_disk_space(env, monkeypatch):
    spec = next(m for m in catalog.CODER_CATALOG if m.key == "qwen3-coder-30b-a3b-q8")
    monkeypatch.setattr(backend, "_hf_download", lambda *a: pytest.fail("must not start a 30 GB download"))
    monkeypatch.setattr(backend.shutil, "disk_usage", lambda path: SimpleNamespace(free=10 * 2**30))
    with pytest.raises(RuntimeError, match="needs about 32 GB of disk, 10 GB are free"):
        backend.LlamaCppBackend._download(spec)
