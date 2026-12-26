"""Weak and strong augmentation of FixMatch (arXiv:2001.07685, section 2.3 and tables 12 / 13).

* weak: horizontal flip (50 %) and a shift of up to 12.5 % (reflection padding);
* strong: the weak geometry, then RandAugment or CTAugment (two random operations), then Cutout.

``RandAugment`` draws every magnitude uniformly from the ranges of table 12. ``CTAugment`` learns per magnitude
which values keep the model's prediction close to the label (rates updated from probe images, see ``update``).
Its rates are one shared-memory tensor, so ``DataLoader`` workers sample from what the trainer has learned.

Randomness comes from ``random``, which torch seeds per ``DataLoader`` worker.
"""

import random
from functools import lru_cache

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

_GRAY = (127, 127, 127)
_ENHANCERS = {
    "brightness": ImageEnhance.Brightness,
    "color": ImageEnhance.Color,
    "contrast": ImageEnhance.Contrast,
    "sharpness": ImageEnhance.Sharpness,
}


@lru_cache(maxsize=None)
def _reflected(length: int, pad: int) -> np.ndarray:
    """Source index of every position of an axis of ``length`` padded by ``pad`` with reflection."""
    return np.pad(np.arange(length), pad, mode="reflect")


def weak_augment(image: np.ndarray, flip: bool = True, shift: float = 0.125) -> np.ndarray:
    """uint8 ``(H, W, 3)``: flip with probability 1/2 (``flip=False`` for digits), then shift by up to ``shift``."""
    mirrored = flip and random.random() < 0.5
    height, width = image.shape[:2]
    pad_y, pad_x = round(height * shift), round(width * shift)
    top, left = random.randint(0, 2 * pad_y), random.randint(0, 2 * pad_x)
    # indexing instead of building the padded image: about 5x faster than np.pad on 32 px
    rows = _reflected(height, pad_y)[top : top + height]
    columns = _reflected(width, pad_x)[left : left + width]
    if mirrored:
        columns = width - 1 - columns
    return image.take(rows, axis=0).take(columns, axis=1)


def cutout(image: Image.Image, level: float) -> Image.Image:
    """Gray square with a random centre; its side grows with ``level`` in [0, 1] up to half of the shorter side."""
    width, height = image.size
    size = 1 + int(level * min(width, height) * 0.499)
    x, y = random.randrange(width), random.randrange(height)
    box = (
        max(0, x - size // 2),
        max(0, y - size // 2),
        min(width, x - size // 2 + size),
        min(height, y - size // 2 + size),
    )
    image = image.copy()
    image.paste(_GRAY, box)
    return image


def _affine(image, a=1.0, b=0.0, c=0.0, d=0.0, e=1.0, f=0.0):
    return image.transform(image.size, Image.Transform.AFFINE, (a, b, c, d, e, f))


# ---------------------------------------------------------------------------------------------------------------
# RandAugment (table 12): name -> operation on (image, u) with u ~ U(0, 1)
# ---------------------------------------------------------------------------------------------------------------


def _signed(u: float, limit: float) -> float:
    return (2 * u - 1) * limit


RANDAUGMENT_OPS = {
    "autocontrast": lambda x, u: ImageOps.autocontrast(x),
    "brightness": lambda x, u: _ENHANCERS["brightness"](x).enhance(0.05 + 0.9 * u),
    "color": lambda x, u: _ENHANCERS["color"](x).enhance(0.05 + 0.9 * u),
    "contrast": lambda x, u: _ENHANCERS["contrast"](x).enhance(0.05 + 0.9 * u),
    "equalize": lambda x, u: ImageOps.equalize(x),
    "identity": lambda x, u: x,
    "posterize": lambda x, u: ImageOps.posterize(x, 4 + min(4, int(u * 5))),
    "rotate": lambda x, u: x.rotate(_signed(u, 30)),
    "sharpness": lambda x, u: _ENHANCERS["sharpness"](x).enhance(0.05 + 0.9 * u),
    "shear_x": lambda x, u: _affine(x, b=_signed(u, 0.3)),
    "shear_y": lambda x, u: _affine(x, d=_signed(u, 0.3)),
    "solarize": lambda x, u: ImageOps.solarize(x, int(u * 256)),
    "translate_x": lambda x, u: _affine(x, c=_signed(u, 0.3) * x.size[0]),
    "translate_y": lambda x, u: _affine(x, f=_signed(u, 0.3) * x.size[1]),
}


class RandAugment:
    def __init__(self, num_ops: int = 2):
        self.num_ops = num_ops

    def __call__(self, image: Image.Image) -> Image.Image:
        for op in random.choices(list(RANDAUGMENT_OPS.values()), k=self.num_ops):
            image = op(image, random.random())
        return cutout(image, random.random())


# ---------------------------------------------------------------------------------------------------------------
# CTAugment (table 13, magnitudes mapped as in the authors' code)
# ---------------------------------------------------------------------------------------------------------------

_RESAMPLE = tuple(
    getattr(Image.Resampling, name) for name in ("LANCZOS", "BICUBIC", "BILINEAR", "BOX", "HAMMING", "NEAREST")
)


def _blend(transform):
    return lambda x, level: Image.blend(x, transform(x), level)


def _enhance(name):
    return lambda x, level: _ENHANCERS[name](x).enhance(0.1 + 1.9 * level)


def _rescale(image, scale, method):
    width, height = image.size
    margin = scale * 0.25
    box = (width * margin, height * margin, width * (1 - margin), height * (1 - margin))
    return image.crop(tuple(map(round, box))).resize((width, height), _RESAMPLE[int(method * 5.99)])


# name -> (bins of each magnitude, operation on (image, *magnitudes in [0, 1]))
CTA_OPS = {
    "autocontrast": ((17,), _blend(ImageOps.autocontrast)),
    "blur": ((17,), _blend(lambda x: x.filter(ImageFilter.BLUR))),
    "brightness": ((17,), _enhance("brightness")),
    "color": ((17,), _enhance("color")),
    "contrast": ((17,), _enhance("contrast")),
    "equalize": ((17,), _blend(ImageOps.equalize)),
    "identity": ((), lambda x: x),
    "invert": ((17,), _blend(ImageOps.invert)),
    "posterize": ((8,), lambda x, level: ImageOps.posterize(x, 1 + int(level * 7.999))),
    "rescale": ((17, 6), _rescale),
    "rotate": ((17,), lambda x, level: x.rotate(round(_signed(level, 45)))),
    "sharpness": ((17,), _enhance("sharpness")),
    "shear_x": ((17,), lambda x, level: _affine(x, b=_signed(level, 0.3))),
    "shear_y": ((17,), lambda x, level: _affine(x, d=_signed(level, 0.3))),
    "smooth": ((17,), _blend(lambda x: x.filter(ImageFilter.SMOOTH))),
    "solarize": ((17,), lambda x, level: ImageOps.solarize(x, int(level * 255.999))),
    "translate_x": ((17,), lambda x, level: _affine(x, c=_signed(level, 0.3) * x.size[0])),
    "translate_y": ((17,), lambda x, level: _affine(x, f=_signed(level, 0.3) * x.size[1])),
}


class CTAugment:
    """A policy is a list of ``(op, magnitudes)``; the last entry is always Cutout, with its own learned level."""

    def __init__(self, depth: int = 2, threshold: float = 0.8, decay: float = 0.99):
        self.depth, self.threshold, self.decay = depth, threshold, decay
        self.rows, self.bins = {}, []
        for name, (bins, _) in [*CTA_OPS.items(), ("cutout", ((17,), None))]:
            self.rows[name] = range(len(self.bins), len(self.bins) + len(bins))
            self.bins.extend(bins)
        self.names = list(self.rows)
        self.rates = torch.ones(len(self.bins), max(self.bins)).share_memory_()
        # policies travel through the DataLoader as fixed-size tensors: (op index, magnitude 1, magnitude 2)
        self.policy_shape = (depth + 1, 3)

    def probabilities(self, row: int) -> np.ndarray:
        # numpy on the shared memory: scalar and tiny-array tensor operations are several times slower
        p = self.rates.numpy()[row, : self.bins[row]] + np.float32(1 - self.decay)
        p /= p.max()
        p[p < self.threshold] = 0
        return p

    def policy(self, probe: bool) -> list:
        """``probe``: uniform magnitudes (to measure them); otherwise sampled from the learned rates."""
        chosen = [random.choice(self.names[:-1]) for _ in range(self.depth)] + ["cutout"]
        policy = []
        for name in chosen:
            magnitudes = []
            for row in self.rows[name]:
                if probe:
                    magnitudes.append(random.random())
                else:
                    index = random.choices(range(self.bins[row]), weights=self.probabilities(row).tolist())[0]
                    magnitudes.append((index + random.random()) / self.bins[row])
            policy.append((name, magnitudes))
        return policy

    def apply(self, image: Image.Image, policy: list) -> Image.Image:
        for name, magnitudes in policy:
            image = cutout(image, *magnitudes) if name == "cutout" else CTA_OPS[name][1](image, *magnitudes)
        return image

    def __call__(self, image: Image.Image) -> Image.Image:
        return self.apply(image, self.policy(probe=False))

    def encode(self, policy: list) -> torch.Tensor:
        out = torch.zeros(self.policy_shape, dtype=torch.float64)
        for i, (name, magnitudes) in enumerate(policy):
            out[i, 0] = self.names.index(name)
            out[i, 1 : 1 + len(magnitudes)] = torch.tensor(magnitudes, dtype=torch.float64)
        return out

    def update(self, policies: torch.Tensor, closeness: torch.Tensor) -> None:
        """Move the rates of the used magnitudes towards ``closeness`` = 1 - 0.5 * |prediction - one-hot|_1."""
        rates = self.rates.numpy()  # a view: the DataLoader workers see the writes
        for policy, value in zip(policies.tolist(), closeness.tolist(), strict=True):
            for op, *magnitudes in policy:
                for row, magnitude in zip(self.rows[self.names[int(op)]], magnitudes):
                    index = int(magnitude * self.bins[row] * 0.999)
                    rates[row, index] = rates[row, index] * self.decay + value * (1 - self.decay)
