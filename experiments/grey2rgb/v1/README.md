# Image colorization, Version 1 (CNN baseline)

> Frozen reference version. Overview of all versions: [`../README.md`](../README.md). Successor: [`../v2`](../v2/README.md).

Status: **proof of concept**. Smoke-tested only; no real training run, no quality numbers yet.

## Setup
Copy `components/` and `experiments/` into your project root. The code uses your existing
`components.dataset.image_only_dataset` and `components.utils.logger`
(`logger`, `configure_logger`), plus `torch`, `torchvision`, `numpy`, `Pillow`.
Run everything from the project root.

## Usage
```bash
# train (folders, .zip and .tar can be mixed)
python -m experiments.grey2rgb.v1.train --preset small \
    --data /data/photos /data/more.tar --output-dir runs/exp1

# use a config file and override single values
python -m experiments.grey2rgb.v1.train --config experiments/grey2rgb/v1/configs/base.json \
    --data /data/photos --set data.batch_size=16 train.lr=1e-4

# resume (config comes from the checkpoint)
python -m experiments.grey2rgb.v1.train --resume runs/exp1/last.pt

# evaluate on held-out data
python -m experiments.grey2rgb.v1.evaluate --checkpoint runs/exp1/best.pt --data /data/test

# colorize
python -m experiments.grey2rgb.v1.colorize --checkpoint runs/exp1/best.pt --input gray/ --output out/
```
First check on a new setup: overfit a few images
(`--preset tiny --set data.max_val_images=8 train.max_steps=500 train.warmup_steps=50 train.val_every=100`).

For grayscale files, use `data.gray_mode=luma` when they were produced by a standard RGB-to-grayscale
conversion such as `PIL.convert("L")`. Use `data.gray_mode=lab` when their pixel values encode L* linearly
(0–100 mapped to 0–255). Inference reads this setting from the checkpoint.

## Design
| Topic | Choice | Reason |
|---|---|---|
| Color space | CIELAB: input L, predict ab | luminance is given, only 2 channels to learn |
| Model | Residual U-Net, GroupNorm, SiLU | stable at any batch size |
| Global context | self-attention at 1/16 resolution | consistent color across large regions; `model.attention_blocks=0` disables it |
| Loss | chroma-weighted Smooth L1 + ab gradient | counters dull colors and bleeding |
| Gray source images | excluded from the loss | they would teach "predict gray" |
| Schedule | step-based, warmup + cosine, EMA | independent of dataset size |

### Grayscale definition
`data.gray_mode=lab` (default) uses CIE L* as the gray image, so luminance is reconstructed
exactly. If your gray inputs come from `PIL.convert("L")` or similar (BT.601), train with
`data.gray_mode=luma`.

## Outputs of a run
`config.json`, `metrics.jsonl`, `previews/step_*.png` (rows: input, prediction, ground truth),
`last.pt` (resume), `best.pt` (lowest validation delta E).

## Metrics
`delta_e` (CIE76), `ab_mae`, `ab_acc_10`, `psnr`, `ssim`, `colorfulness` vs `colorfulness_target`.
`gray_delta_e` / `gray_psnr` are the no-color baseline: a useful model must beat them.
Pixel metrics penalize plausible but different colors (a blue car predicted red), so
also look at the previews.

## Reproducibility
- Seed, config and weights are stored with each run.
- Train/val split hashes the sample key. For folders the key is the path, so keep paths
  identical (including how you spell the root) across machines.
- Sample order and augmentation depend only on (seed, step), so resume continues the sequence.
- `train.deterministic=true` requests deterministic kernels (slower, not guaranteed bit-exact).
- `evaluate` uses a center crop, like validation.

## Layout
Reusable, no knowledge of colorization (`components/` never imports from `experiments/`):

| File | Content |
|---|---|
| `components/cnn/blocks.py` | `ResBlock`, `SpatialAttention`, `group_norm` |
| `components/cnn/res_unet.py`, `res_unet_config.py` | `ResUNet` with any input/output channels |
| `components/dataset/crop_dataset.py` | resize, seeded crops, hash split, resumable sampler |
| `components/utils/color_space.py` | sRGB <-> CIELAB |
| `components/utils/image_metrics.py` | PSNR, SSIM, colorfulness |
| `components/utils/checkpoint_io.py` | atomic save, safe load |
| `components/utils/train_utils.py` | seed, AMP, LR schedule, weight decay groups, EMA |

Specific to this version (`experiments/grey2rgb/v1/`): `config`, `color` (L/ab task definition),
`model` (registry), `losses`, `metrics`, `data`, `engine`, `checkpoint`, `trainer`,
`train` / `evaluate` / `colorize` CLIs, `configs/`.

## Known limits and next steps
- Regression predicts an average color for ambiguous objects, so expect muted results there.
  Next candidate: classification over quantized ab bins, or a perceptual loss.
- Single GPU only (no DDP).
- Future architectures: register in `experiments/grey2rgb/v1/model.py::MODELS` (L in, ab/110 out). Multimodal hints would
  extend that signature.
