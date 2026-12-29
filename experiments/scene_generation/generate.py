"""Command line of the scene generator. Run from the repository root:

python -m experiments.scene_generation.generate generate --prompt "..." --output runs/scene1
python -m experiments.scene_generation.generate blender  --run runs/scene1     # (re)build the .blend
python -m experiments.scene_generation.generate hardware
"""

import argparse
import faulthandler
import shutil
import sys
from pathlib import Path

from components.geometry.blender import export_bundle
from components.llm import backend as llama
from components.llm.catalog import DESIGN_CATALOG, hardware_report
from components.llm.hardware import detect_hardware
from components.llm.server import ServerBackend
from components.utils.config import load_config
from components.utils.logger import logger
from components.utils.run import setup_run
from experiments.scene_generation.config import SceneConfig
from experiments.scene_generation.llm import BudgetExceeded, ScriptedBackend
from experiments.scene_generation.pipeline import Pipeline

DEFAULT_CONFIG = Path(__file__).with_name("scene_config.yaml")


def make_backends(cfg: SceneConfig):
    vision = ServerBackend(cfg.llm.vision_url, timeout=cfg.llm.timeout) if cfg.llm.vision_url else None
    if cfg.llm.backend == "scripted":
        if not cfg.llm.replies:
            raise ValueError("the scripted backend needs llm.replies=<file>")
        return ScriptedBackend.from_file(cfg.llm.replies), vision
    if cfg.llm.backend == "server":
        return ServerBackend(cfg.llm.server_url, timeout=cfg.llm.timeout), vision
    llama.MODELS_DIR = Path(cfg.llm.models_dir)
    model_config = llama.ModelConfig(
        model_name=cfg.llm.model,
        temperature=cfg.llm.temperature,
        max_tokens=cfg.llm.max_tokens,
        n_ctx=cfg.llm.n_ctx,
    )
    return llama.LlamaCppBackend(model_config, catalog=DESIGN_CATALOG), vision


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Text to editable 3D scene with a local model")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("generate", help="create or resume a scene")
    run.add_argument("--prompt", help="scene description (or --prompt-file; omit to resume a run)")
    run.add_argument("--prompt-file", type=Path)
    run.add_argument("--output", type=Path, help="run directory, or a .blend path (the run goes next to it)")
    run.add_argument("--model", help="'auto', a catalog key or a .gguf path")
    run.add_argument("--backend", choices=("llama_cpp", "server", "scripted"))
    run.add_argument("--server-url")
    run.add_argument("--vision-url", help="llama-server with --mmproj for the visual review")
    run.add_argument("--replies", help="scripted backend: JSON file of answers")
    run.add_argument("--seed", type=int)
    run.add_argument("--quality", type=int, choices=(1, 2, 3))
    run.add_argument("--plan-reviews", type=int)
    run.add_argument("--environment", choices=("auto", "studio", "ground", "indoor"))
    run.add_argument("--width", type=int)
    run.add_argument("--height", type=int)
    run.add_argument("--log-level")
    run.add_argument("--shell", action="append", metavar="NAME", help="build this object from its outline")
    run.add_argument("--regenerate", action="append", default=[], metavar="OBJECT")
    run.add_argument("--path-config", type=Path, default=DEFAULT_CONFIG)
    run.add_argument("--set", action="append", default=[], metavar="section.key=value", dest="overrides")
    export = sub.add_parser("blender", help="build .blend (and .glb) from a finished run")
    export.add_argument("--run", type=Path, required=True)
    export.add_argument("--glb", action="store_true")
    export.add_argument("--no-render", action="store_true")
    export.add_argument("--engine", choices=("cycles", "eevee"), default="cycles")
    hw = sub.add_parser("hardware", help="detected memory and the models that fit")
    hw.add_argument("--n-ctx", type=int, default=8192)
    return parser


def config_from(args) -> SceneConfig:
    cfg = load_config(args.path_config, SceneConfig, args.overrides)
    flags = {
        ("llm", "model"): args.model,
        ("llm", "backend"): args.backend,
        ("llm", "server_url"): args.server_url,
        ("llm", "vision_url"): args.vision_url,
        ("llm", "replies"): args.replies,
        ("rounds", "plan_reviews"): args.plan_reviews,
        ("", "environment"): args.environment,
        ("render", "width"): args.width,
        ("render", "height"): args.height,
        ("", "seed"): args.seed,
        ("", "quality"): args.quality,
        ("", "log_level"): args.log_level,
        ("", "shell_objects"): args.shell,
    }
    for (section, key), value in flags.items():
        if value is not None:
            setattr(getattr(cfg, section) if section else cfg, key, value)
    cfg.__post_init__()
    return cfg


def _export_blend(args) -> int:
    """The 'blender' command: write the .blend of a finished run."""
    try:
        export_bundle(
            args.run / "bundle",
            args.run / "scene.blend",
            render=None if args.no_render else args.run / "preview_blender.png",
            glb=args.run / "scene.glb" if args.glb else None,
            engine=args.engine,
        )
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1
    print(f"written: {args.run / 'scene.blend'}")
    return 0


def _print_report(report: dict, out: Path) -> None:
    measured = report["measured"]
    print(
        f"[{report['status']}] {sum(measured['instances_placed'].values())} objects, {measured['triangles']} triangles, "
        f"{len(measured['hard_relations']['violated'])}/{measured['hard_relations']['total']} hard relations violated, "
        f"{report['model_calls']} model calls -> {out}"
    )
    for note in report["notes"]:
        print(f"  note: {note}")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "hardware":
        print(hardware_report(detect_hardware(), args.n_ctx, DESIGN_CATALOG))
        return 0
    if args.command == "blender":
        return _export_blend(args)

    cfg = config_from(args)
    blend = args.output if args.output and args.output.suffix == ".blend" else None
    out = blend.with_suffix("") if blend else args.output or Path(cfg.output_dir)
    description = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt
    stored = out / "description.txt"
    if not description:
        if not stored.exists():
            print("--prompt or --prompt-file is required for a new run", file=sys.stderr)
            return 2
        description = stored.read_text(encoding="utf-8")
    if blend:
        cfg.render.blender = "require"
    setup_run("scene_generation", out / "logs", cfg, level=cfg.log_level)
    try:
        backend, vision = make_backends(cfg)
        pipeline = Pipeline(cfg, out, backend, vision)
        for target in args.regenerate:
            pipeline.store.forget(target)
        report = pipeline.run(description.strip())
    except (RuntimeError, ValueError, FileNotFoundError, ImportError, BudgetExceeded) as e:
        logger.error("Generation failed: %s", e)
        return 1
    if blend:
        if not (out / "scene.blend").is_file():
            logger.error("No .blend was written (see %s); the other outputs are in %s", out / "logs", out)
            return 1
        shutil.copy(out / "scene.blend", blend)
    _print_report(report, out)
    return 0 if report["status"] == "passed" else 3


if __name__ == "__main__":
    faulthandler.enable()
    sys.exit(main())
