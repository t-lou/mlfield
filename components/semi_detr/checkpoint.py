"""Load the detector of a Semi-DETR / MixPL training checkpoint for inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from components.detection.detr import DetrVariant, infer_arch_options
from components.semi_detr.detr_adapter import DeTrAdapter
from components.utils.checkpoint_io import load_checkpoint
from components.utils.logger import logger


@dataclass
class LoadedDetector:
    net: DeTrAdapter  # on CPU, in eval mode
    role: str  # "teacher" or "student"
    iteration: int
    variant: str
    config: dict  # the run's config.yaml, {} if there is none


def read_run_config(checkpoint: Path, config: Path | None = None) -> dict:
    """``config``, or the ``config.yaml`` the training run wrote next to its checkpoints."""
    path = config or checkpoint.parent / "config.yaml"
    if not path.exists():
        if config is not None:
            raise FileNotFoundError(path)
        logger.warning("No %s: using command line values and defaults", path)
        return {}
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _infer_variant(state: dict) -> str:
    queries, dim = state["decoder.query_embed.weight"].shape
    matches = [v.name for v in DetrVariant if (v.num_queries, v.embed_dim) == (queries, dim)]
    if len(matches) != 1:
        raise ValueError(f"Cannot identify the DeTr variant from {queries} queries of width {dim}")
    return matches[0]


def load_detector(
    checkpoint: str | Path, role: str = "auto", config: str | Path | None = None, deformable_impl: str = "kernels"
) -> LoadedDetector:
    """``role="auto"`` picks what the trainer evaluates: the EMA teacher once it exists, else the student.

    Variant and class count are read from the weights, so no config file is required for them.
    ``deformable_impl`` ("kernels" or "torch") selects the sampling of a deformable detector; it is not stored in
    the weights and there is no automatic fallback (see ``components.vit.deformable_attention``).
    """
    if role not in ("auto", "teacher", "student"):
        raise ValueError(f"role must be auto, teacher or student, got {role!r}")
    checkpoint = Path(checkpoint)
    data = load_checkpoint(checkpoint, mmap=True)  # leaves the optimizer state on disk
    if not isinstance(data, dict) or "model" not in data or "teacher_ready" not in data:
        raise ValueError(f"{checkpoint} is not a Semi-DETR / MixPL training checkpoint")
    teacher_ready = bool(data["teacher_ready"])
    if role == "auto":
        role = "teacher" if teacher_ready else "student"
    elif role == "teacher" and not teacher_ready:
        raise ValueError(f"{checkpoint} is from burn-in: its teacher is not initialized; use the student")

    prefix = f"{role}.detr."
    state = {k.removeprefix(prefix): v for k, v in data["model"].items() if k.startswith(prefix)}
    if not state:
        raise ValueError(f"{checkpoint} has no {prefix}* weights")
    variant = _infer_variant(state)
    arch_options = infer_arch_options(state, DetrVariant[variant].num_heads)
    net = DeTrAdapter.from_variant(
        variant, state["head.class_head.weight"].shape[0] - 1, deformable_impl=deformable_impl, **arch_options
    )
    net.detr.load_state_dict(state)
    net.eval()
    run_config = read_run_config(checkpoint, None if config is None else Path(config))
    return LoadedDetector(net, role, int(data.get("it", 0)), variant, run_config)


def validate_resume_architecture(cfg) -> None:
    """Resuming needs the same detector architecture as the checkpoint's run config (when there is one)."""
    if not cfg.resume:
        return
    saved = read_run_config(Path(cfg.resume))
    for name, default in (("detr_attention", "standard"),):
        if saved and saved.get(name, default) != getattr(cfg, name):
            raise ValueError(
                f"Resume requires {name}={saved.get(name, default)!r} as in the checkpoint's run config, "
                f"got {getattr(cfg, name)!r}"
            )


def validate_training_config(cfg, checkpoint: dict, path: str | Path) -> None:
    """Prevent accidentally resuming with different supervised targets or loss."""
    saved = checkpoint.get("training_config")
    if saved is None:
        saved = read_run_config(Path(path))
    for name, default in (("detr_loss_recipe", "legacy"), ("exclude_crowd", False)):
        if saved.get(name, default) != getattr(cfg, name):
            raise ValueError(
                f"Resume requires {name}={saved.get(name, default)!r} as in the checkpoint, "
                f"got {getattr(cfg, name)!r}; start a fresh run"
            )


def validate_resume_training_config(cfg) -> None:
    if cfg.resume:
        validate_training_config(cfg, load_checkpoint(cfg.resume, mmap=True), cfg.resume)
