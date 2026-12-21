"""Export an iTracker experiment checkpoint to ONNX."""

import argparse
from pathlib import Path

import torch
from components.utils.onnx_export import export_onnx

from .checkpoint import load_model

INPUTS = ("face", "left_eye", "right_eye", "face_grid")


def export_checkpoint(checkpoint: str | Path, output: str | Path) -> Path:
    if Path(checkpoint).resolve() == Path(output).resolve():
        raise ValueError("Checkpoint and ONNX output must be different files")
    model, cfg = load_model(checkpoint, torch.device("cpu"))
    size, grid = cfg.data.image_size, cfg.data.grid_size
    image = torch.zeros((1, 3, size, size), dtype=torch.uint8)
    sample = (image, image.clone(), image.clone(), torch.zeros((1, grid, grid), dtype=torch.float32))
    return export_onnx(
        model,
        sample,
        output,
        INPUTS,
        ("gaze",),
        metadata={"format": "itracker-gaze-v1", "arch": cfg.arch, "image_size": str(size), "grid_size": str(grid)},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True, help="Destination ONNX file")
    args = parser.parse_args()
    print(f"Exported {export_checkpoint(args.checkpoint, args.output)}")


if __name__ == "__main__":
    main()
