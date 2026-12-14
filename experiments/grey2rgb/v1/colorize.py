"""Colorize images: python -m experiments.grey2rgb.v1.colorize --checkpoint best.pt --input dir --output out"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from components.colorization.color import AB_SCALE, grayscale_to_l, normalize_l
from components.utils.color_space import lab_to_rgb
from components.utils.logger import configure_logger, logger
from components.utils.train_utils import get_device
from PIL import Image, ImageOps
from torchvision.transforms import functional as TF

from .checkpoint import load_model

EXTS = {".jpg", ".jpeg", ".png"}


@torch.inference_mode()
def colorize_image(model, image: Image.Image, device: torch.device, size: int, gray_mode: str = "luma") -> Image.Image:
    """Predict color at the training scale, then merge with full-resolution luminance."""
    gray = TF.to_tensor(ImageOps.exif_transpose(image).convert("L")).unsqueeze(0).to(device)
    full_l = grayscale_to_l(gray, gray_mode)
    h, w = full_l.shape[-2:]
    scale = size / min(h, w)
    small = F.interpolate(
        full_l, size=(round(h * scale), round(w * scale)), mode="bilinear", align_corners=False, antialias=True
    )
    ab = model(normalize_l(small)) * AB_SCALE
    ab = F.interpolate(ab, size=(h, w), mode="bilinear", align_corners=False)
    return TF.to_pil_image(lab_to_rgb(torch.cat((full_l, ab), dim=1))[0].cpu())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help="image file or folder")
    parser.add_argument("--output", required=True, help="output folder")
    parser.add_argument("--size", type=int, help="shorter side used for color prediction")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    configure_logger("colorization inference", log_dir=output)
    device = get_device()
    model, cfg = load_model(args.checkpoint, device)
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
