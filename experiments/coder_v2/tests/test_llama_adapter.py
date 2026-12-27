"""The adapter between the agent and the shared llama.cpp backend, with llama.cpp itself replaced."""

from pathlib import Path

import pytest
from components.llm import backend
from experiments.coder_v2.config import ModelSettings
from experiments.coder_v2.model import LlamaModel, ModelError


class StubLlama:
    answer, calls, options = '{"ok": true}', [], {}

    def __init__(self, **options):
        StubLlama.options = options

    def create_chat_completion(self, **request):
        StubLlama.calls.append(request)
        if self.answer is None:
            raise RuntimeError("decode failed")
        return iter([{"choices": [{"delta": {"content": self.answer}, "finish_reason": "stop"}]}])

    def tokenize(self, data):
        return list(data[::4])


@pytest.fixture
def model(monkeypatch):
    stub = type(
        "llama_cpp",
        (),
        {"Llama": StubLlama, "llama_supports_gpu_offload": staticmethod(lambda: False)},
    )
    monkeypatch.setattr(backend, "_import_llama_cpp", lambda: stub)
    monkeypatch.setattr(
        backend.LlamaCppBackend,
        "_resolve_model",
        lambda self, name: (Path("m.gguf"), "stub"),
    )
    StubLlama.answer, StubLlama.calls = '{"ok": true}', []
    return LlamaModel(ModelSettings(n_ctx=4096, threads=2))


def test_request_and_reply(model):
    schema = {"type": "object"}
    reply = model.generate("hello", max_tokens=100, temperature=0.1, schema=schema, seed=3)
    assert reply.text == '{"ok": true}' and reply.finish == "stop" and reply.output_tokens
    request = StubLlama.calls[-1]
    assert request["response_format"] == {"type": "json_object", "schema": schema}
    assert request["max_tokens"] == 100 and request["seed"] == 3
    assert StubLlama.options["n_threads"] == 2
    assert 1000 <= model.context_chars(700) < 4096 * 4


def test_inference_errors_are_model_errors(model):
    StubLlama.answer = None
    with pytest.raises(ModelError):
        model.generate("hello", max_tokens=10, temperature=0.1)
