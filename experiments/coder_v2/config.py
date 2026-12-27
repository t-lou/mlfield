"""Configuration: defaults, optionally overridden by a JSON file and command line flags."""

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass
class Budgets:
    """Limits of one run. They cover the whole task tree and survive a resume."""

    max_tool_actions: int = 20
    max_model_calls: int = 40
    max_patches: int = 5
    max_task_depth: int = 3
    max_subtasks: int = 10
    max_identical_failures: int = 2
    max_invalid_outputs: int = 3  # in a row
    max_seconds: float = 1800.0
    command_timeout: float = 30.0


@dataclass
class ModelSettings:
    model: str = "auto"  # "auto", a catalog key or a .gguf path (the file name carries the quantization)
    n_ctx: int = 8192
    temperature: float = 0.2
    repeat_penalty: float = 1.05
    threads: int | None = None
    gpu_layers: int | None = None  # None: offload everything when the build supports the GPU
    generation_timeout: float = 300.0


@dataclass
class Config:
    budgets: Budgets = field(default_factory=Budgets)
    model: ModelSettings = field(default_factory=ModelSettings)
    state_dir: str = "~/.coderv2/runs"  # outside the project: run data never mixes with its files
    # command id -> argv; "python" stands for the interpreter that runs the agent
    commands: dict[str, list[str]] = field(default_factory=dict)
    # acceptance checks: {"argv": [...], "expect_exit": 0, "stdout_contains": "..."}
    checks: list[dict] = field(default_factory=list)
    excluded_dirs: list[str] = field(
        default_factory=lambda: [
            ".git",
            ".venv",
            "venv",
            "__pycache__",
            "node_modules",
            ".pytest_cache",
            ".coderv2",
        ]
    )
    allow_unsandboxed: bool = False  # run code although no OS sandbox is available

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        def build(kind, values):
            unknown = set(values) - {f.name for f in fields(kind)}
            if unknown:
                raise ValueError(f"unknown {kind.__name__} setting(s): {', '.join(sorted(unknown))}")
            return kind(**values)

        data = dict(data)
        data["budgets"] = build(Budgets, data.get("budgets", {}))
        data["model"] = build(ModelSettings, data.get("model", {}))
        return build(cls, data)

    @classmethod
    def load(cls, path: Path | None) -> "Config":
        return cls.from_dict(json.loads(path.read_text())) if path else cls()
