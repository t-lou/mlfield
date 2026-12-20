# grey2rgb: grayscale-to-color reconstruction, all versions

Every version lives in its own folder and stays runnable. A version is frozen once the next one exists;
a newer version may import from an older one (v2 reuses the v1 data pipeline, color-space contract and metrics)
but never the other way round.

| Version | Folder | Idea | Status |
|---|---|---|---|
| **v1** | [`v1/`](v1/README.md) | Residual U-Net (CNN), bottleneck self-attention, regression loss on Lab `ab` | working baseline, smoke-tested, no quality numbers yet |
| **v2** | [`v2/`](v2/README.md) | Hybrid: CNN encoder + **global context module** (transformer + scene tokens) + CNN decoder with global-to-local fusion; semantic/perceptual losses, luminance augmentation, optional self-supervised pretraining | **code complete and tested on CPU with synthetic data; no quality results yet** (see [`v2/README.md`](v2/README.md#status)) |
| **v3** | [`v3/`](v3/README.md) | Generative: conditional flow matching on `ab` with the v2 hybrid network; several colorizations + uncertainty; optional `color_bins` head, semantic teacher, and research measures (gray-feature input, REPA, classifier-free guidance, x-prediction, colorfulness loss; `v3/configs/strong.yaml`) | implemented, tested on CPU with synthetic data, no quality results |

## Run a version

```bash
# v1 (unchanged behaviour, only the module path moved)
python -m experiments.grey2rgb.v1.train --preset small --data /data/photos --output-dir runs/v1

# v2
python -m experiments.grey2rgb.v2.train --preset small --data /data/photos --output-dir runs/v2 \
    --config experiments/grey2rgb/v2/configs/full.yaml --set semantic.checkpoint=/path/to/dino

# the v2 evaluate/colorize CLIs also load v1 checkpoints: same code, same data order, comparable numbers
python -m experiments.grey2rgb.v2.evaluate --checkpoint runs/v1/best.pt --data /data/test --ood art=/data/ood/art
python -m experiments.grey2rgb.v2.evaluate --checkpoint runs/v2/best.pt --data /data/test --ood art=/data/ood/art
```

## Optional: color-bin loss and scale augmentation (v1, v2 and v3, off by default)

```bash
--set loss.kind=color_bins                  # classification over ab colors with rare colors up-weighted
--set data.crop_scale_min=0.6               # random-scale training crops (also usable with v3)
```

`color_bins` replaces `smooth_l1_beta`, `chroma_weight` and `gradient_weight`. It predicts at 1/4 resolution
(`loss.bin_stride`), and `loss.temperature` sets how saturated the decoded color is. The first run estimates the
color frequencies and stores them as `color_prior.pt` in the output folder. Loss values are not comparable with
regression runs; compare the validation metrics. Neither option has been evaluated on real data.

In v3 the same switch adds the classifier as an auxiliary head of the flow network (and `flow.bin_guidance` lets the
sampler use it); further measures against weak results: [`v3/README.md`](v3/README.md#measures-from-recent-research-all-optional), see [`v3/README.md`](v3/README.md#color-bins-and-the-semantic-teacher-both-optional-off-by-default).

Augmentations that change colors (hue / saturation jitter, RandAugment color ops) or blend images (MixUp) are
deliberately not offered: they change or wash out the target.

## v1 vs v2 at a glance

| | v1 | v2 |
|---|---|---|
| Task contract | normalized L in, `ab / 110` out | **identical** (`model(x)` returns `ab` only; `return_aux` is an optional extra) |
| Local path | ResUNet encoder/decoder | same blocks and layer names, plus a full-resolution **refine** stage that sees the raw input again |
| Global path | 2 self-attention blocks at 1/16, depthwise-conv position | `GlobalContextModule`: transformer blocks at 1/16 plus **learned scene tokens** that read and write the whole map |
| Global to local | none (decoder only sees the bottleneck through upsampling) | **`SceneFusion`** at the coarse decoder stages: cross-attention to scene tokens + FiLM |
| Loss | chroma-weighted Smooth L1 + ab gradient | v1 loss **plus** semantic perceptual loss and scene distillation (frozen SSL ViT from `components/vit`, training only) |
| Training | step-based, EMA, warmup-cosine | same, plus warm start from v1, staged unfreezing, luminance augmentation, optional masked-luminance pretraining |
| Evaluation | delta E, ab MAE, PSNR, SSIM, colorfulness | v1 metrics **plus** `gross_error`, `sem_dist`, named OOD sets, per-image output, paired comparison |
| Data pipeline, split, sampler | v1 | **the same code** (same validation images, same resume behaviour) |
| Inference cost | CNN + 2 attention blocks | + context blocks (tokens grow with image size) + scene fusion |

Details: [`v2/README.md`](v2/README.md), [`docs/migration_v1_to_v2.md`](docs/migration_v1_to_v2.md),
[`docs/v2_evaluation_plan.md`](docs/v2_evaluation_plan.md).

## Layout

```
experiments/grey2rgb/
  README.md                  this overview
  docs/                      migration notes, evaluation + ablation plan (cross-version)
  notes/kickoff.md           original planning notes and the prompts for v1..v4
  v1/                        frozen CNN baseline (config, model, losses, trainer, CLIs, tests)
  v2/                        hybrid CNN + global context (same file roles as v1, plus the files below)
    teacher.py augment.py pretrain.py compare.py ablations.py configs/
  v3/                        conditional flow matching (config, model, losses, trainer, CLIs)
components/cnn/              reusable: blocks.py, res_unet*.py (v1), global_context.py, context_unet*.py (v2), time_unet*.py (v3)
components/generative/       reusable: flow_matching.py (v3)
components/utils/            includes diversity_metrics.py, sample_vis.py (v3)
```

## Version policy

1. A new version gets a new folder (`v3/`), copied structure, its own `config.py` and `model.py`.
2. A finished version is not edited, except for fixes that keep its results reproducible.
3. Shared code in `components/` is only added to, never changed in a way that alters an older version.
4. Checkpoints carry their config; v2 configs have `"version": 2`, v1 configs have no such key, which is how
   `v2.checkpoint.load_model` tells them apart.
5. Cross-version comparisons use the same evaluation code (`v2.evaluate`, `v2.compare`), never numbers
   copied between differently computed reports.
