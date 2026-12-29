# Image colorization, Version 2 (hybrid CNN + global context)

> Overview of all versions: [`../README.md`](../README.md). Baseline: [`../v1`](../v1/README.md).

## Status

**Runs end to end on CPU with synthetic data; no quality results yet.** The code is covered by unit and
end-to-end tests (see [Tests](#tests)), but it has not been run on a GPU, with AMP or `torch.compile`, on real
photographs, or with a real pretrained teacher. Every results table in
[`../docs/v2_evaluation_plan.md`](../docs/v2_evaluation_plan.md) is empty on purpose.
Note that v1 already contains two bottleneck attention blocks, so the v2 hypothesis is *not* "add attention" but
"give global scene understanding a dedicated, multi-scale, supervised path".

## Hypothesis

Many colorization errors come from insufficient local evidence (grass vs. a green-gray wall, sky vs. water).
A model needs scene-level knowledge, and it must reach the high-resolution decoder where color boundaries are
drawn, not only the 1/16 bottleneck. Local reasoning (edges, textures, exact luminance) stays CNN territory.

## Architecture

```
L (B,1,H,W)
  |  stem
  v
[encoder stage -> down] x4 ---- skips ----------------------------------------+
  |                                                                            |
  v                                                                            |
middle (ResBlock)                                                              |
  |                                                                            |
  v                                                                            |
GlobalContextModule @ 1/16   patch tokens: self-attention + MLP                |
  |   per block: scene tokens read the map -> reason -> patch tokens read back |
  |-----------> scene tokens (K x C) --------------------+                     |
  v                                  +-> semantic head -> distillation loss    |
after_context (ResBlock)             |   (training only)                       |
  |                                  v                                         |
[up -> decoder stage (+skip) -> SceneFusion] ...  cross-attention + FiLM <-----+
  |  SceneFusion only at the first `fusion_stages` (coarse) decoder stages
  v
refine @ full resolution  (re-reads the raw L, residual ResBlocks)
  |
  v
head -> tanh -> ab / 110
```

| Brief item | Choice |
|---|---|
| Local reasoning preserved | encoder, decoder, skips, norms, block types and layer names identical to v1; v1 weights load |
| Local reasoning strengthened | `refine`: full-resolution residual stage that sees the raw input again (sharper color edges, less bleeding) |
| Global reasoning introduced | `GlobalContextModule`: transformer blocks + scene tokens (Perceiver-style read/write), O(HW x K) instead of attention at high resolution |
| Hierarchical attention | scene tokens are queried by decoder stages at 1/8 and 1/4 (`SceneFusion`), so global context is used where boundaries are drawn |
| Redesigned fusion | gated by construction: every new residual branch ends in a zero-initialized layer, so a warm-started v1 CNN is reproduced exactly at step 0 |
| Redesigned loss | + semantic perceptual loss, + scene distillation (below) |
| Training strategy | warm start from v1, stage-wise unfreezing, discounted LR for warm-started weights |
| Self-supervised pretraining | optional masked-luminance modeling (`pretrain.py`), L only |
| Perceptual objective | DINO (or MAE / I-JEPA) feature cosine distance, reusing `components/distillation/teacher_models.py`; LPIPS from the kickoff notes is not used (extra dependency, DINO is already in the repo) |
| Not done (per brief) | no pure ViT, no diffusion, no change to the L/ab contract or the data pipeline |

### Losses

`total = v1 (smooth L1 on ab + gradient)`
`      + perceptual_weight * (1 - cos(T(pred RGB), T(true RGB)))`
`      + distill_weight    * (1 - cos(semantic_head(context(L)), T(true RGB)))`

`T` is a frozen self-supervised ViT. It always sees color images. The distillation term forces the gray-only
network to infer what the *color* image contains; the perceptual term penalizes colors that change the scene's
semantics even when the pixel error is small. `T` is not needed at inference. Both terms skip near-gray training
images, like v1.

### Luminance augmentation

Gamma, contrast, noise, slight blur and tonal quantization on the input L only (targets untouched), seeded by
`(seed, step)`. It targets the out-of-distribution gap (old scans, low contrast, compression). Hue augmentation
is deliberately absent: it would destroy semantic color priors.

### Training recipe

| Stage | Command | What it does |
|---|---|---|
| A (optional) | `v2.pretrain` | masked luminance reconstruction trains encoder + context from L alone |
| B | `v2.train --init-from <v1 or pretrain ckpt>` | `train.freeze_init_steps` steps with only new modules trainable, then everything, warm-started weights at `train.init_lr_mult` |
| C | `v2.evaluate` | in-distribution + named OOD sets, per-image metrics |

## Usage

```bash
# v2 from scratch, architecture only (v1 recipe)
python -m experiments.grey2rgb.v2.train --preset small --data /data/photos --output-dir runs/v2_arch

# full recipe
python -m experiments.grey2rgb.v2.train --preset small --data /data/photos --output-dir runs/v2_full \
    --config experiments/grey2rgb/v2/configs/full.yaml --set semantic.checkpoint=/path/to/dino

# warm start from v1
python -m experiments.grey2rgb.v2.train --preset small --data /data/photos --init-from runs/v1/best.pt \
    --config experiments/grey2rgb/v2/configs/full.yaml --set semantic.checkpoint=/path/to/dino \
    train.freeze_init_steps=2000 train.init_lr_mult=0.3

# optional stage A, then use its last.pt as --init-from
python -m experiments.grey2rgb.v2.pretrain --preset small --data /data/photos /data/gray_archive

python -m experiments.grey2rgb.v2.colorize --checkpoint runs/v2_full/best.pt --input gray/ --output out/
python -m experiments.grey2rgb.v2.ablations --list
```

`colorize` uses the checkpoint's `data.gray_mode` when interpreting grayscale pixels; see the [v1 grayscale input
notes](../v1/README.md#grayscale-definition) for the expected encodings.

## New config keys

| Key | Default | Meaning |
|---|---|---|
| `model.name` | `ctxunet` | `resunet` = the v1 architecture under the v2 recipe |
| `model.context_depth` / `context_heads` / `context_mlp_ratio` | 4 / 8 / 4.0 (preset) | transformer blocks at the bottleneck; 0 = no global module |
| `model.scene_tokens` | 16 (preset) | learned summary tokens; 0 = plain transformer, no decoder fusion |
| `model.fusion_stages` | 2 | coarse decoder stages that query the scene tokens |
| `model.refine_blocks` | 2 | full-resolution residual blocks; 0 = off |
| `model.memory_efficient` | true | recompute GroupNorm+SiLU in backward (identical results, fewer saved activations) |
| `model.fused_upsample` | true | decoder up-convolution evaluated at low resolution (identical results, less compute and memory) |
| `semantic.*` | teacher `none` | frozen SSL teacher (`dino`, `dino-v2`, `mae`, `ijepa`), checkpoint, variant, input size, `recompute_grad` (teacher recomputed in backward: less memory, more time), `random_init` (control: random frozen weights) |
| `loss.perceptual_weight` / `distill_weight` | 0.0 | 0 keeps the v1 loss exactly |
| `augment.*` | off | luminance augmentation |
| `pretrain.*` | | masked-luminance stage A |
| `train.init_from`, `freeze_init_steps`, `init_lr_mult`, `best_metric` | none, 0, 1.0, `delta_e` | warm start and model selection |
| `train.channels_last` | false | NHWC memory format (intended for GPUs with AMP; not measured on a GPU) |

All v1 keys (`data.*`, `train.*`, `loss.smooth_l1_beta`, ...) are unchanged. With defaults, `ctxunet` + v1 loss
is "architecture only".

## Tests

```bash
python -m pytest components/cnn experiments/grey2rgb -q      # about 15 s on CPU
```

`components/cnn/test_context_unet.py` checks the modules: identity at initialization, v1 weights reproduce the
v1 output exactly inside `ContextUNet`, every new parameter eventually receives gradient, any input size,
`patch_size=2`, scene-token scale invariance. `v2/test_grey2rgb_v2.py` checks config validation, augmentation
determinism, loss terms, metrics, v1/v2 checkpoint dispatch, warm start (including freezing), a trainer run
with all features plus resume, the real `SemanticTeacher` with a tiny DINO checkpoint, masked-luminance
pretraining, `evaluate` / `compare` / `colorize` / `ablations` CLIs. These tests prove that the code runs and
that the migration claims hold; they say nothing about colorization quality.

## Cost and performance

Parameters (measured, same presets as v1): tiny 9.3M -> 14.9M, small 33.9M -> 55.1M, base 60.3M -> 119.0M
(x1.6 to x2.0). A better v2 could therefore be "just more capacity"; the ablation `res_param_matched`
(v1 widened to ~53M) exists to tell.

Measured with `python -m experiments.grey2rgb.v2.benchmark` (small preset, batch 8, 128 px crops, random weights,
**CPU with 2 threads, no GPU**, best of 2 runs; times vary by about +-5% between runs):

| Configuration (percentages vs. "v2 before") | saved activations | peak memory | train step | inference 256 px | inference 512 px |
|---|---|---|---|---|---|
| v1 | 1424 MB | 3761 MB | 3303 ms | 507 ms | 2064 ms |
| v2 before optimization | 1969 MB | 5009 MB | 4202 ms | 645 ms | 2450 ms |
| **v2 now (defaults)** | **1425 MB (-28%)** | **3913 MB (-22%)** | 3993 ms (-5%) | 610 ms (-5%) | 2393 ms (-2%) |
| v2 now + `model.activation_checkpointing=true` | 583 MB (-70%) | 2379 MB (-53%) | 5082 ms (+21%) | 599 ms | 2585 ms |
| v2 now + `train.channels_last=true` (CPU) | 1425 MB | 3947 MB | 4963 ms (+18%) | 725 ms | 2933 ms |
| v2 before, bf16 autocast | 1044 MB | 3208 MB | 1975 ms | 385 ms | 1606 ms |
| v2 now, bf16 autocast | 767 MB (-27%) | 2727 MB (-15%) | 1942 ms (-2%) | 395 ms | 1593 ms |

Reading it:
- The default optimizations (`memory_efficient`, `fused_upsample`) reduce memory by about a quarter at identical
  results and leave v2 at the memory level of v1 despite 1.6x the parameters. The speed gain on this CPU is
  within the noise; do not expect more than a few percent.
- Whole-stage checkpointing (`model.activation_checkpointing`) is the lever when memory is the limit: 59% fewer
  saved activations than the new defaults (1425 -> 583 MB) for about +27% step time (3993 -> 5082 ms).
- `train.channels_last` was slower on CPU. It is meant for GPUs with AMP, where it is usually faster; it has not
  been measured on a GPU, so benchmark it there before enabling.
- bf16 autocast gave a 2x speedup on this CPU (hardware dependent); on CUDA the trainer already uses AMP.
- Not measured, because no GPU was available: GPU step time, fused AdamW and the removal of per-step host
  syncs in the trainer (the effect is on GPU throughput), `torch.compile`.

What changed for performance (all with identical results, covered by tests):
- `EfficientResBlock`: GroupNorm + SiLU are recomputed in backward instead of stored (same state-dict keys).
- `UpsampleConv`: the decoder's "upsample x2, then 3x3 conv" is computed at low resolution (exact folding into
  four 2x2 kernels, same weights, no upsampled feature map kept for backward).
- Trainer: no host synchronization per step (loss accumulated on the device; the non-finite check happens at
  the next log, validation or save step), fused AdamW on CUDA, validation metrics accumulated on the device.
- Opt-in: `semantic.recompute_grad` (teacher activations of the perceptual loss: 367 MB less per 8 images for a
  ViT-S at 224 px, about +50% time on the teacher part), `train.channels_last`, `colorize --amp bf16`.

## Known risks and limits

- Context blocks use full attention at 1/16: for the 256 px training crops that is 256 tokens, but tokens grow
  with the square of the inference size (`colorize --size`). Large inference sizes need windowing or tiling.
- `teacher.py` reaches the gradient path of the teacher through `extract_features.__wrapped__` (tested with a
  real in-house DINO teacher). A public `grad` flag in `components/distillation/teacher_models.py` would be cleaner.
- The teacher sees 224 px images (patch grid ~14x14); the student's context grid is 16x16 and is resized to match.
- `sem_dist` uses the same kind of teacher as the training loss, so evaluating with a *different* teacher family
  than the one used for training avoids grading the model on its own objective.
- Distillation and the perceptual loss do not make colors less ambiguous; they bias towards plausible scenes.
  Multi-modality (several valid colorizations) is the v3 topic.
- `evaluate --teacher` builds the teacher at the default 224 px input; there is no CLI flag for another size yet.
- The `semantic_dim` head and `aux` output are only present for `ctxunet` with `loss.distill_weight > 0`.
