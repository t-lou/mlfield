"""Seeded value noise, vectorized over points. Used for surface displacement and procedural color."""

import numpy as np


def _hash(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, seed: int) -> np.ndarray:
    h = (ix * 374761393 + iy * 668265263 + iz * 2147483647 + seed * 2246822519) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFFFF) / float(0xFFFFFF)


def value_noise(points: np.ndarray, seed: int = 0) -> np.ndarray:
    """Noise in [0, 1] at ``points`` (N, 3); one feature per unit length."""
    p = np.asarray(points, dtype=np.float64)
    i = np.floor(p).astype(np.int64)
    t = p - i
    t = t * t * (3 - 2 * t)
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (
                    (t[:, 0] if dx else 1 - t[:, 0])
                    * (t[:, 1] if dy else 1 - t[:, 1])
                    * (t[:, 2] if dz else 1 - t[:, 2])
                )
                out = out + w * _hash(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, seed)
    return out


def fbm(points: np.ndarray, seed: int = 0, octaves: int = 3) -> np.ndarray:
    total, amplitude, norm = 0.0, 1.0, 0.0
    for octave in range(octaves):
        total = total + amplitude * value_noise(np.asarray(points) * 2**octave, seed + octave)
        norm += amplitude
        amplitude *= 0.5
    return total / norm
