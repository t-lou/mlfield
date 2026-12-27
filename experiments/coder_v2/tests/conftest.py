import subprocess

import pytest
from experiments.coder_v2 import reporting
from experiments.coder_v2.config import Config


@pytest.fixture
def config(tmp_path):
    # the test machine may have no OS sandbox; the programs executed here are written by the tests themselves
    cfg = Config(state_dir=str(tmp_path / "runs"), allow_unsandboxed=True)
    cfg.budgets.command_timeout = 20
    return cfg


@pytest.fixture
def start(config):
    def _start(model, mode, **inputs):
        return reporting.start(config, model, mode, inputs, progress=lambda *_: None)

    return _start


@pytest.fixture
def make_project(tmp_path):
    def _make(files: dict[str, str], git: bool = False, name: str = "project"):
        root = tmp_path / name
        root.mkdir()
        for path, content in files.items():
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_text(content)
        if git:
            for argv in (["init", "-q"], ["add", "."], ["commit", "-qm", "start"]):
                subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *argv], cwd=root,
                               check=True)  # fmt: skip
        return root

    return _make
