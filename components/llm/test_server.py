"""The llama-server client against a local stand-in server, and the JSON extraction."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from components.llm.server import ServerBackend
from components.llm.text import extract_json


class Handler(BaseHTTPRequestHandler):
    seen: list = []

    def do_POST(self):
        Handler.seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        body = {"choices": [{"message": {"content": "", "reasoning_content": '{"a": 1}'}, "finish_reason": "stop"}]}
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def log_message(self, *_):
        pass


def test_request_shape_schema_thinking_and_images(tmp_path):
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    (tmp_path / "i.png").write_bytes(b"png")
    client = ServerBackend(f"http://127.0.0.1:{server.server_port}")
    answer = client.generate(
        "p", system="s", response_format={"type": "json_object", "schema": {"type": "object"}},
        images=[tmp_path / "i.png"],
    )  # fmt: skip
    server.shutdown()
    sent = Handler.seen[-1]
    assert answer == '{"a": 1}' and client.last_finish_reason == "stop"
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert sent["response_format"]["json_schema"]["schema"] == {"type": "object"}
    assert sent["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_remote_and_unreachable_servers():
    with pytest.raises(ValueError):
        ServerBackend("https://api.example.com")
    with pytest.raises(RuntimeError):
        ServerBackend("http://127.0.0.1:1", timeout=2).generate("p")


def test_extract_json():
    assert (
        extract_json('<think>{x}</think>```json\n{"a": "}{", "b": {"c": 1}}\n``` more {')
        == '{"a": "}{", "b": {"c": 1}}'
    )
    for bad in ("nothing", '{"a": 1'):
        with pytest.raises(ValueError):
            extract_json(bad)
