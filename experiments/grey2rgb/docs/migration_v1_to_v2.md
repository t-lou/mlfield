# Migration notes: v1 -> v2

## What stays the same (nothing to migrate)

- Data pipeline, validation split, sampler, crop/resize, `gray_mode`: v2 calls the v1 code. The same
  `data.*` settings give the same validation images, so v1 and v2 runs are comparable image by image.
- Model contract: normalized L in, `ab / 110` out. `v1.colorize.colorize_image` runs v2 models unchanged.
- Color space, metrics (`delta_e`, `ab_mae`, `ab_acc_10`, `psnr`, `ssim`, `colorfulness`), previews, run outputs
  (`config.json`, `metrics.jsonl`, `previews/`, `last.pt`, `best.pt`), checkpoint format, resume behaviour.
- `train.*` and `data.*` option names, `--set section.key=value`, `--preset tiny|small|base`.

## What changed

| Area | v1 | v2 |
|---|---|---|
| Module path | `experiments.grey2rgb.train` | `experiments.grey2rgb.v1.train` (v1, moved) / `experiments.grey2rgb.v2.train` |
| Default output dir | `runs/grey2rgb` | v2: `runs/grey2rgb_v2` |
| Model config | `model.attention_blocks`, `attention_heads` | v2 ignores those; use `model.context_depth`, `context_heads`, `scene_tokens`, `fusion_stages`, `refine_blocks` |
| Config file | no version key | `"version": 2`, extra sections `semantic`, `augment`, `pretrain` |
| Best checkpoint | lowest `delta_e` | lowest `train.best_metric` (default `delta_e`) |
| Evaluate CLI | single set | `--data` (in-distribution) + `--ood NAME=PATH`; writes `report.json` and `per_image.json` |

The v1 move is the only change to v1: files were relocated into `v1/`, module paths in docstrings and the
README were updated, no logic was touched. Old command lines need `.v1` inserted (`experiments.grey2rgb.v1.train`).
`v1/README.md` mentions `experiments/grey2rgb/v1/configs/base.json`; that folder was not part of the
uploaded repository, so it is not created.

## Checkpoint compatibility

| From -> to | Works | How |
|---|---|---|
| v1 checkpoint -> `v2.evaluate` / `v2.colorize` | yes | `v2.checkpoint.load_model` detects the missing `version` key and rebuilds the v1 model |
| v2 checkpoint -> `v1.*` CLIs | no | v1 does not know the v2 config sections |
| v1 weights -> v2 training | yes, partially | `train.init_from` / `--init-from` |
| v2 pretrain -> v2 training | yes | same flag; the one-channel head is skipped by the shape check |

### Warm start from v1

`ContextUNet` keeps the v1 names and shapes for `stem`, `encoder`, `down`, `middle.0`, `up`, `decoder`, `head`.
`load_pretrained` copies every tensor with matching name and shape and logs `loaded / new / ignored`:

- loaded: the whole v1 CNN (uses the EMA weights),
- new: `context.*`, `after_context.*`, `fuse.*`, `refine*`, `semantic.*`; all identity at initialization,
  so step 0 of v2 computes the same function as v1 **minus** v1's bottleneck attention blocks
  (`test_v1_weights_reproduce_v1_function` verifies this against a v1 model without attention),
- ignored: v1's `middle.1..` (bottleneck attention). These are not transferred; the new context module
  replaces them.

Recommended: `train.freeze_init_steps=2000` (new modules adapt first), then `train.init_lr_mult=0.3` for the
warm-started weights. The ablation `ctx_full_warm_v1` measures whether this beats training from scratch.

## Behaviour to be aware of

- Performance options do not change checkpoints or results: `model.memory_efficient` and `model.fused_upsample`
  keep the state-dict keys and shapes (checkpoints from before this change load unchanged; the keys are not in
  old configs and default to on). The non-finite-loss check now fires at the next log/validation/save step
  instead of the very step it occurs.

- With default loss weights (0) and `augment.enabled=false`, v2 trains with exactly the v1 objective.
  Turning on the semantic terms requires a teacher checkpoint (`semantic.teacher`, `semantic.checkpoint`);
  config validation fails early otherwise.
- `semantic.teacher` loads a frozen ViT, adds memory and time per step (one forward on the true image,
  a second differentiable one for the perceptual loss).
- Warm-started parameters are frozen with `requires_grad_(False)` during `freeze_init_steps`. With
  `train.compile=true` the change of trainable parameters triggers one recompilation.
- If a warm start loads *every* parameter (same architecture), `freeze_init_steps` is ignored with a warning;
  otherwise nothing would be trainable.
- Augmentation changes only the model input; validation never uses it.

## Adding v3

Copy the v2 file roles into `v3/`, import data/color/metrics from `v1` or `v2`, register the model in
`v3/model.py`, extend `checkpoint.load_model` to dispatch on `config["version"]`.
