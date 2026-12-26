"""The API to Blender: find it and run ``blender_scene.py`` on a scene bundle in a separate process."""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).with_name("blender_scene.py")
MAC_APP = Path("/Applications/Blender.app/Contents/MacOS/Blender")


def find_blender() -> list[str] | None:
    """Command prefix that runs a Python script in Blender, or None.

    Order: ``$BLENDER_PATH``, ``blender`` on the PATH, the macOS application, the ``bpy`` module of this interpreter.
    """
    for candidate in (os.environ.get("BLENDER_PATH"), shutil.which("blender"), str(MAC_APP)):
        if candidate and Path(candidate).is_file():
            return [candidate, "--background", "--factory-startup", "--python-exit-code", "1", "--python"]
    if importlib.util.find_spec("bpy") is not None:
        return [sys.executable]
    return None


def export_bundle(
    bundle_dir: Path,
    blend: Path,
    render: Path | None = None,
    glb: Path | None = None,
    engine: str = "cycles",
    samples: int = 24,
    size: tuple[int, int] = (800, 500),
    timeout: float = 900.0,
    log: Path | None = None,
) -> None:
    """Raises RuntimeError with the end of Blender's output if the files were not written."""
    command = find_blender()
    if command is None:
        raise RuntimeError("Blender not found: install it, set BLENDER_PATH or `pip install bpy`")
    args = [str(bundle_dir), "--blend", str(blend), "--engine", engine, "--samples", str(samples)]
    args += ["--width", str(size[0]), "--height", str(size[1])]
    for flag, path in (("--render", render), ("--glb", glb)):
        if path is not None:
            args += [flag, str(path)]
    outputs = [p for p in (blend, render, glb) if p is not None]
    for p in outputs:
        Path(p).unlink(missing_ok=True)  # success is judged by the files, not by the exit code
    try:
        done = subprocess.run([*command, str(SCRIPT), "--", *args], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"Blender did not finish within {timeout:.0f}s") from e
    output = done.stdout + done.stderr
    if log is not None:
        Path(log).write_text(output, encoding="utf-8")
    missing = [str(p) for p in outputs if not Path(p).is_file()]
    if done.returncode or missing:
        raise RuntimeError(f"Blender failed (exit {done.returncode}, missing {missing}):\n{output[-2000:]}")
