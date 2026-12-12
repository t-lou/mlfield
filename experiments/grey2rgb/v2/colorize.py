"""Colorize images with a v1 or v2 checkpoint: python -m experiments.grey2rgb.v2.colorize --checkpoint ... --input dir --output out

The inference path is the v1 one (``colorize_image``): the model contract did not change, so the same script
runs both versions and their outputs can be compared on the same folder.
"""

import argparse
from pathlib import Path

import torch
from components.utils.logger import configure_logger, logger
from components.utils.train_utils import get_device
from PIL import Image
from torch import nn

from experiments.grey2rgb.v1.colorize import EXTS, colorize_image

from .checkpoint import load_model


class _Bf16(nn.Module):
    """Runs the model under bfloat16 autocast, returns float32 (faster and lighter on GPUs; tiny numeric differences)."""

    def __init__(self, model: nn.Module, device: torch.device):
        super().__init__()
        self.model, self.device = model, device

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            return self.model(x).float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help="image file or folder")
    parser.add_argument("--output", required=True, help="output folder")
    parser.add_argument("--size", type=int, help="shorter side used for color prediction")
    parser.add_argument("--amp", choices=["off", "bf16"], default="off")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    configure_logger("colorization v2 inference", log_dir=output)
    device = get_device()
    model, cfg = load_model(args.checkpoint, device)
    if args.amp == "bf16":
        model = _Bf16(model, device)
    source = Path(args.input)
    root = source if source.is_dir() else source.parent
    paths = sorted(p for p in source.rglob("*") if p.suffix.lower() in EXTS) if source.is_dir() else [source]
    for path in paths:
        target = (Path(args.output) / path.relative_to(root)).with_suffix(".png")
        if target.resolve() == path.resolve():
            raise ValueError(f"Refusing to overwrite the input: {path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(path) as image:
            colorize_image(model, image, device, args.size or cfg.data.image_size, cfg.data.gray_mode).save(target)
    logger.info(f"Colorized {len(paths)} image(s) into {args.output}")


if __name__ == "__main__":
    main()
