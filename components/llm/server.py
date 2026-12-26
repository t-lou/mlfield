"""Client for a local OpenAI-compatible server such as llama.cpp's ``llama-server`` (standard library only).

Same ``generate`` / ``last_finish_reason`` interface as ``LlamaCppBackend``, plus images for multimodal models:

    llama-server -m model.gguf --mmproj mmproj.gguf -c 8192 --port 8080 --jinja
"""

import base64
import json
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse


class ServerBackend:
    def __init__(
        self,
        url: str = "http://127.0.0.1:8080",
        model: str = "local",
        thinking: bool = False,
        timeout: float = 600.0,
        allow_remote: bool = False,
    ):
        host = urlparse(url).hostname or ""
        if not allow_remote and host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError(f"{url} is not on this machine; inference is meant to stay local")
        self.url = url.rstrip("/")
        self.model = model
        self.thinking = thinking
        self.timeout = timeout
        self.last_finish_reason = None

    def generate(
        self,
        prompt: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
        repeat_penalty: float | None = None,
        seed: int | None = None,
        system: str | None = None,
        stop_after_code: bool = False,  # accepted for interface compatibility
        response_format: dict | None = None,
        timeout: float | None = None,
        images: list[Path] | None = None,
    ) -> str:
        content = prompt
        if images:
            content = [{"type": "text", "text": prompt}]
            for image in images:
                data = base64.b64encode(Path(image).read_bytes()).decode("ascii")
                content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}})
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
        body = {"model": self.model, "messages": messages, "chat_template_kwargs": {"enable_thinking": self.thinking}}
        optional = {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "repeat_penalty": repeat_penalty,
            "seed": seed,
        }
        body.update({k: v for k, v in optional.items() if v is not None})
        if response_format and "schema" in response_format:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": response_format["schema"]},
            }
        request = urllib.request.Request(
            f"{self.url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.timeout) as reply:
                data = json.load(reply)
            choice = data["choices"][0]
            message = choice["message"]
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError) as e:
            raise RuntimeError(f"model server {self.url} failed: {e}") from e
        self.last_finish_reason = choice.get("finish_reason")
        # some server / template combinations put a grammar-constrained answer into the reasoning field
        return message.get("content") or message.get("reasoning_content") or ""
