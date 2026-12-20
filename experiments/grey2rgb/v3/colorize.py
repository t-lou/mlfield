"""Several colorizations per image plus an uncertainty map.

python -m experiments.grey2rgb.v3.colorize --checkpoint best.pt --input dir --output out --num-samples 4
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from components.colorization.color import AB_SCALE, grayscale_to_l, normalize_l
from components.utils.color_space import lab_to_rgb
from components.utils.diversity_metrics import uncertainty_map
from components.utils.logger import configure_logger, logger
from components.utils.sample_vis import heatmap
from components.utils.train_utils import autocast, get_device
from PIL import Image, ImageOps
from torchvision.transforms import functional as TF

from experiments.grey2rgb.v1.colorize import EXTS

from .checkpoint import load_model
from .engine import UNCERTAINTY_VMAX
from .model import FlowColorizer


@torch.inference_mode()
def colorize_samples(
    model: FlowColorizer,
    image: Image.Image,
    device: torch.device,
    size: int,
    gray_mode: str,
    num_samples: int,
    seed: int = 0,
    parallel: int = 1,
    amp: str = "off",
):
    """Like v1 ``colorize_image``, for several samples: the input is prepared once and shared.

    Returns (iterator of PIL images, uncertainty heatmap). Full-resolution results are built one at a time.
    """
    gray = TF.to_tensor(ImageOps.exif_transpose(image).convert("L")).unsqueeze(0).to(device)
    full_l = grayscale_to_l(gray, gray_mode)
    h, w = full_l.shape[-2:]
    scale = size / min(h, w)
    small = F.interpolate(
        full_l, size=(round(h * scale), round(w * scale)), mode="bilinear", align_corners=False, antialias=True
    )
    with autocast(device, amp):
        samples = model.sample(normalize_l(small), num_samples, seed, parallel)
    samples = samples[:, 0].float() * AB_SCALE  # (N, 2, h, w)

    def upsample(x):
        return F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)

    images = (TF.to_pil_image(lab_to_rgb(torch.cat((full_l, upsample(ab[None])), dim=1))[0].cpu()) for ab in samples)
    spread = heatmap(upsample(uncertainty_map(samples[:, None])[None])[0], UNCERTAINTY_VMAX)[0]
    return images, TF.to_pil_image(spread.cpu())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="v3 checkpoint")
    parser.add_argument("--input", required=True, help="image file or folder")
    parser.add_argument("--output", required=True, help="output folder")
    parser.add_argument("--size", type=int, help="shorter side used for color prediction")
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--steps", type=int, help="sampler steps")
    parser.add_argument("--bin-guidance", type=float, help="color_bins checkpoints: 0 = pure flow ... 1 = bin colors")
    parser.add_argument("--cfg", type=float, help="classifier-free guidance scale (needs flow.cond_dropout > 0)")
    parser.add_argument("--teacher-checkpoint", help="teacher weights for model.semantic_input (replaces stored path)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--parallel", type=int, help="samples per forward pass (default: all on GPU, 1 on CPU)")
    default_amp = "bf16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "off"
    parser.add_argument("--amp", choices=["off", "bf16"], default=default_amp)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    configure_logger("colorization v3 inference", log_dir=output)
    device = get_device()
    model, cfg = load_model(args.checkpoint, device, teacher_checkpoint=args.teacher_checkpoint)
    if not isinstance(model, FlowColorizer):
        parser.error("not a v3 checkpoint: use v2.colorize")
    if args.steps:
        model.cfg.sample_steps = args.steps
    if args.bin_guidance is not None:
        if model.bins is None:
            parser.error("--bin-guidance needs a checkpoint trained with loss.kind=color_bins")
        model.cfg.bin_guidance = args.bin_guidance
    if args.cfg is not None:
        if getattr(model.net, "null_emb", None) is None:
            parser.error("--cfg needs a checkpoint trained with flow.cond_dropout > 0")
        model.cfg.guidance_scale = args.cfg
    num_samples = args.num_samples or cfg.flow.num_samples
    source = Path(args.input)
    root = source if source.is_dir() else source.parent
    paths = sorted(p for p in source.rglob("*") if p.suffix.lower() in EXTS) if source.is_dir() else [source]
    for path in paths:
        target = output / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(path) as image:
            images, spread = colorize_samples(
                model,
                image,
                device,
                args.size or cfg.data.image_size,
                cfg.data.gray_mode,
                num_samples,
                args.seed,
                args.parallel or (num_samples if device.type == "cuda" else 1),
                args.amp,
            )
        for i, result in enumerate(images):
            sample_path = target.with_name(f"{target.stem}_s{i}.png")
            if sample_path.resolve() == path.resolve():
                raise ValueError(f"Refusing to overwrite the input: {path}")
            result.save(sample_path)
        spread.save(target.with_name(f"{target.stem}_uncertainty.png"))
    logger.info(f"Colorized {len(paths)} image(s), {num_samples} samples each, into {output}")


if __name__ == "__main__":
    main()
