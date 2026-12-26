"""Configuration of one run (YAML + ``section.key=value`` overrides). Defaults are chosen for an 8 GB Mac."""

from dataclasses import dataclass, field


@dataclass
class LLMConfig:
    backend: str = "llama_cpp"  # "llama_cpp", "server" (llama-server) or "scripted" (replay, for tests)
    model: str = "auto"  # "auto", a DESIGN_CATALOG key or a path to a .gguf file
    models_dir: str = "models"
    n_ctx: int = 8192
    max_tokens: int = 3000
    temperature: float = 0.3
    timeout: float = 600.0  # seconds per call
    server_url: str = "http://127.0.0.1:8080"
    vision_url: str | None = None  # llama-server with --mmproj; None: no visual review
    replies: str | None = None  # JSON file for the scripted backend


@dataclass
class LimitConfig:
    max_objects: int = 10  # distinct object types
    max_instances: int = 30
    max_variants: int = 3  # distinct geometry per object type
    max_depth: int = 2  # levels of component decomposition
    max_components: int = 16  # per object
    max_faces_component: int = 40_000
    max_faces_scene: int = 600_000
    max_llm_calls: int = 120
    max_seconds: float = 3600.0


@dataclass
class RoundConfig:
    retries: int = 2  # repeated calls after an invalid answer
    plan_reviews: int = 1
    repairs: int = 2  # per component
    critiques: int = 1  # text review rounds per object
    visual: int = 1  # visual review rounds (needs vision_url)


@dataclass
class RenderConfig:
    width: int = 800
    height: int = 500
    shadows: bool = True
    object_previews: bool = False
    blender: str = "auto"  # "auto": use it if found; "off"; "require"
    blender_engine: str = "cycles"  # "cycles" or "eevee"
    blender_samples: int = 24


@dataclass
class SceneConfig:
    seed: int = 0
    quality: int = 3  # 1 structure, 2 + detail and review, 3 + bevels and visual refinement
    output_dir: str = "runs/scene_generation"
    log_level: str = "INFO"
    llm: LLMConfig = field(default_factory=LLMConfig)
    limits: LimitConfig = field(default_factory=LimitConfig)
    rounds: RoundConfig = field(default_factory=RoundConfig)
    render: RenderConfig = field(default_factory=RenderConfig)

    def __post_init__(self):
        if self.quality not in (1, 2, 3):
            raise ValueError("quality must be 1, 2 or 3")
        if self.llm.backend not in ("llama_cpp", "server", "scripted"):
            raise ValueError(f"unknown llm.backend {self.llm.backend!r}")
        if self.render.blender is False:  # YAML reads a bare ``off`` as false
            self.render.blender = "off"
        if self.render.blender not in ("auto", "off", "require"):
            raise ValueError("render.blender must be auto, off or require")
