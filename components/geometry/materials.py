"""Procedural surface color, evaluated on points. The same parameters drive the Blender node trees."""

from dataclasses import dataclass

import numpy as np

from components.geometry.noise import fbm, value_noise

PATTERNS = ("solid", "noise", "grain", "bricks", "cells", "stripes")


@dataclass
class Material:
    name: str
    color: tuple = (0.6, 0.6, 0.6)  # sRGB 0..1
    color2: tuple = (0.45, 0.45, 0.45)
    roughness: float = 0.7
    metallic: float = 0.0
    pattern: str = "noise"
    scale: float = 0.3  # size of one pattern feature in meters
    bump: float = 0.3  # 0..1
    opacity: float = 1.0
    emission: float = 0.0


def pattern_value(points: np.ndarray, material: Material, seed: int = 0) -> np.ndarray:
    """Blend factor in [0, 1] between ``color`` and ``color2`` for object-space points."""
    s = max(material.scale, 1e-3)
    p = np.asarray(points, dtype=np.float64) / s
    if material.pattern == "solid":
        return np.zeros(len(p))
    if material.pattern == "noise":
        return np.clip((fbm(p, seed) - 0.5) * 2.2 + 0.5, 0, 1)
    if material.pattern == "grain":  # long streaks along X and Z, thin across
        warp = fbm(p * 0.5, seed + 3) * 2.0
        streak = value_noise(np.c_[p[:, 0] * 0.3, p[:, 1] * 4 + warp, p[:, 2] * 4 + warp], seed)
        return np.clip((streak - 0.5) * 2.0 + 0.5, 0, 1)
    if material.pattern == "stripes":
        return (np.sin(2 * np.pi * (p[:, 0] + p[:, 1] + p[:, 2])) > 0).astype(float)
    if material.pattern == "bricks":
        row = np.floor(p[:, 2] * 2)
        u = p[:, 0] + p[:, 1] + 0.5 * np.mod(row, 2)
        mortar = (np.mod(p[:, 2] * 2, 1) < 0.12) | (np.mod(u, 1) < 0.06)
        return np.where(mortar, 1.0, 0.35 * value_noise(np.c_[np.floor(u), row, row * 0], seed))
    if material.pattern == "cells":
        cell = np.floor(p + 0.6 * np.c_[fbm(p, seed + 1), fbm(p, seed + 2), fbm(p, seed + 3)]).astype(np.int64)
        return value_noise(cell.astype(float) * 7.31, seed)
    raise ValueError(f"unknown pattern {material.pattern!r}")


def surface_color(points: np.ndarray, material: Material, seed: int = 0) -> np.ndarray:
    t = pattern_value(points, material, seed)[:, None]
    return np.clip(np.asarray(material.color) * (1 - t) + np.asarray(material.color2) * t, 0, 1)
