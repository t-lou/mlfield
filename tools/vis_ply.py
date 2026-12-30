#!/usr/bin/env python3
"""PLY viewer using PyVista. Supports binary little-endian PLY XYZ/RGB/faces.

Examples:
  python vis_ply.py model.ply
  python vis_ply.py model.ply --mode points --point-size 3
  python vis_ply.py model.ply --attribute z --cmap turbo
  python vis_ply.py model.ply --screenshot out.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pyvista as pv


def positive_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a number") from exc
    if not np.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and greater than zero")
    return number


def scalar_range(value: str) -> tuple[float, float]:
    try:
        a, b = map(float, value.split(","))
        if not (np.isfinite(a) and np.isfinite(b) and a < b):
            raise ValueError
        return a, b
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected MIN,MAX with MIN < MAX") from exc


def load_ply(path: Path) -> pv.PolyData:
    if not path.is_file():
        raise FileNotFoundError(path)
    mesh = pv.read(str(path))
    if not isinstance(mesh, pv.PolyData):
        raise ValueError("expected a PLY PolyData mesh")
    if mesh.n_points == 0:
        raise ValueError("PLY contains no vertices")
    if not np.isfinite(mesh.points).all():
        raise ValueError("PLY contains non-finite coordinates")
    return mesh


def find_rgb(mesh: pv.PolyData) -> np.ndarray | None:
    """Find RGB channels loaded as separate fields or a 3-channel array."""
    data = mesh.point_data
    lookup = {name.lower(): name for name in data}
    for names in (("red", "green", "blue"), ("r", "g", "b")):
        if all(name in lookup for name in names):
            rgb = np.column_stack([np.asarray(data[lookup[n]]) for n in names])
            return np.ascontiguousarray(np.clip(rgb, 0, 255), dtype=np.uint8)
    for name in ("rgb", "rgba", "colors", "color"):
        if name in lookup:
            rgb = np.asarray(data[lookup[name]])
            if rgb.ndim == 2 and rgb.shape[1] in (3, 4):
                return np.ascontiguousarray(np.clip(rgb[:, :3], 0, 255), dtype=np.uint8)
    return None


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="View colored PLY meshes with PyVista")
    ap.add_argument("file", nargs="?", type=Path, help="PLY file (file dialog if omitted)")
    ap.add_argument("--mode", choices=("surface", "points", "wireframe"), default="surface")
    ap.add_argument("--attribute", default="rgb", help="rgb, z, or a point-data field (default: rgb)")
    ap.add_argument("--point-size", type=positive_float, default=2.0)
    ap.add_argument("--cmap", default="turbo")
    ap.add_argument("--background", default="black")
    ap.add_argument("--no-axes", action="store_true")
    ap.add_argument("--show-edges", action="store_true")
    ap.add_argument("--scalar-range", type=scalar_range, metavar="MIN,MAX")
    ap.add_argument("--screenshot", type=Path, help="render off-screen and save PNG")
    return ap.parse_args()


def select_file() -> Path | None:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    try:
        filename = filedialog.askopenfilename(
            title="Open PLY file", filetypes=[("PLY files", "*.ply"), ("All files", "*")]
        )
    finally:
        root.destroy()
    return Path(filename) if filename else None


def _color_arguments(mesh, args) -> tuple[dict, str]:
    """(keyword arguments of add_mesh, label of the coloring)"""
    rgb = find_rgb(mesh)
    attr = args.attribute
    if attr.lower() == "rgb" and rgb is not None:
        mesh.point_data["viewer_rgb"] = rgb
        color_kwargs = dict(scalars="viewer_rgb", rgb=True, show_scalar_bar=False)
        color_label = "RGB"
    else:
        if attr.lower() == "rgb":
            print("RGB channels unavailable; falling back to z", file=sys.stderr)
            attr = "z"
        if attr.lower() == "z":
            mesh.point_data["viewer_z"] = mesh.points[:, 2]
            attr = "viewer_z"
        if attr not in mesh.point_data:
            raise ValueError(f"point attribute {attr!r} not found; available: {list(mesh.point_data.keys())}")
        values = np.asarray(mesh.point_data[attr])
        if values.ndim != 1 or not np.isfinite(values).any():
            raise ValueError(f"attribute {attr!r} must be a scalar array with finite values")
        color_kwargs = dict(
            scalars=attr,
            cmap=args.cmap,
            show_scalar_bar=True,
            scalar_bar_args={"title": "z" if attr == "viewer_z" else attr},
        )
        if args.scalar_range is not None:
            color_kwargs["clim"] = args.scalar_range
        color_label = "z" if attr == "viewer_z" else attr
    return color_kwargs, color_label


def _plot(path, mesh, args, style: str, color_kwargs: dict, color_label: str) -> None:
    plotter = pv.Plotter(off_screen=args.screenshot is not None)
    try:
        plotter.set_background(args.background)
        plotter.add_mesh(
            mesh,
            style=style,
            point_size=args.point_size,
            render_points_as_spheres=False,
            show_edges=args.show_edges,
            **color_kwargs,
        )
        if not args.no_axes:
            plotter.add_axes()
        plotter.reset_camera()
        print(f"{path}: {mesh.n_points:,} vertices, {mesh.n_faces_strict:,} faces; mode={style}; color={color_label}")
        if args.screenshot:
            args.screenshot.parent.mkdir(parents=True, exist_ok=True)
            plotter.show(screenshot=str(args.screenshot))
            print(f"saved screenshot: {args.screenshot}")
        else:
            plotter.show(title="PLY Viewer")
    finally:
        plotter.close()


def main() -> int:
    args = parse_args()
    try:
        path = args.file if args.file is not None else select_file()
        if path is None:
            print("no PLY selected", file=sys.stderr)
            return 1
        mesh = load_ply(path)
        color_kwargs, color_label = _color_arguments(mesh, args)
        style = args.mode
        if mesh.n_cells == 0 and style != "points":
            print("no faces found; displaying points", file=sys.stderr)
            style = "points"
        _plot(path, mesh, args, style, color_kwargs, color_label)
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
