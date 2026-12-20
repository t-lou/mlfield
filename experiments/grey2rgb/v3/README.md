# Image colorization, Version 3 (generative: conditional flow matching)

> Overview of all versions: [`../README.md`](../README.md). Previous: [`../v2`](../v2/README.md).

## Status

Implemented and unit-tested on CPU (`test_grey2rgb_v3.py`: config, sampler, losses, training with resume, warm
start, evaluate / colorize CLIs). **No training on real data, no GPU run, no quality or performance numbers.**
The additions below (color bins, semantic teacher, and the research measures) are options, **all off by default**, so
old configs and checkpoints behave as before. The first v3 training runs were disappointing; the measures under
"Measures from recent research" target the likely causes. Whether they fix it is **not measured yet**: the sandbox
had no real data and no GPU, and the papers report their gains for other settings (see the caveats there).

## Idea

v1/v2 predict one `ab` map per gray image and regress toward an average, which desaturates ambiguous objects.
v3 learns the *distribution* `p(ab | L)`: different noise gives different, spatially coherent colorizations.

```
training:   x1 = ab / 110 * data_scale,  x0 ~ N(0, 1),  t in (0, 1)
            x_t = (1 - t) x0 + t x1
            net([x_t, L], t)  ->  x1 - x0          (MSE)

sampling:   x0 ~ N(0, 1)  --- integrate net from t=0 to t=1 (Heun / Euler) --->  ab
```

The network is the v2 hybrid (CNN encoder, global context + scene tokens, CNN decoder) with time FiLM layers.

## Design choices

| Option (kickoff notes) | Decision |
|---|---|
| Conditional flow matching / diffusion on `ab` | **chosen**: one MSE loss, coherent samples, no auxiliary model, reuses the v2 network |
| Per-pixel distribution head (quantized ab, mixtures) | not chosen: independent per-pixel sampling gives speckled colors |
| Conditional VAE | not chosen: needs KL balancing and tends to ignore the latent |
| Latent diffusion | not chosen: needs a second model (autoencoder); `ab` is already low-frequency and small |

### Color bins and the semantic teacher (both optional, off by default)

The v2 runs (report1) say: without a teacher v1/v2 plateau early, with DINO colors appear but look like an old
photo (orange / grey), with `color_bins` they are richer but sometimes wrong (blue clothes). v3 offers the same two
switches, adapted to a velocity model:

| Switch | What it does in v3 |
|---|---|
| `--set loss.kind=color_bins` | A color-bin classifier (auxiliary head, 1/`bin_stride` resolution) is trained on the **same network** with the v1/v2 loss (rebalanced soft cross-entropy on the clean `ab`, same `color_prior.pt`). Total loss = flow + `loss.bin_weight` x cross-entropy. At sampling time `flow.bin_guidance` g mixes the velocity with the one that heads for the sharpened bin color: `v = (1-g) v_flow + g (x1_bins - x_t) / (1 - t)`. g = 0 is the plain flow, g = 1 ends exactly on the bin color (vivid, almost no diversity). |
| `--set semantic.teacher=dino-v2 semantic.checkpoint=... loss.perceptual_weight=1.0` | v2's perceptual loss on the clean-image estimate `x_t + (1 - t) v`, weighted by `t ** loss.perceptual_time_power`. Training only; adds one teacher forward/backward per step. `evaluate --teacher` reports `sem_dist`. |

`loss.*` names and defaults for the bins are the v1/v2 ones (`bin_size`, `bin_stride`, `rebalance`, `temperature`,
`prior_images`), so the same `--set` line works in all three versions. `best.pt` is always selected by the pure
`flow_loss`, which does not contain the optional terms. `bin_weight` (0.2) and `perceptual_weight` are starting
points, not tuned values.

`bin_guidance` needs no retraining: sweep it on one checkpoint (one folder per value, so `v2.compare` can pair them):

```bash
for g in 0 0.25 0.5 0.75 1; do
  python -m experiments.grey2rgb.v3.evaluate --checkpoint runs/v3_bins/best.pt --data /data/test \
      --bin-guidance $g --output-dir runs/v3_bins/eval_g$g
done
```

## Measures from recent research (all optional)

Why the plain v3 is weak, in the order I consider it likely: (1) it has no semantic knowledge at all. v2's own
report says the DINO teacher was the biggest lever, and v3 as first built dropped it from the *input* side; a small
U-Net trained from scratch on gray images has to learn "what is in the scene" from the flow loss alone, which
plateaus early. (2) A conditional model is sampled at its average-ish behavior, which looks dull; (3) the velocity
loss does not care about colorfulness.

| Block | Switch | Source | What it does |
|---|---|---|---|
| A. Semantic input | `model.semantic_input=true` (+ `semantic.teacher/.checkpoint`) | colorization with DINOv2 features as guidance, [arXiv 2509.14685](https://arxiv.org/abs/2509.14685); same idea as v2's teacher, but as *input* | Frozen-teacher patch features of the **gray** image (`lab_to_rgb(L, 0, 0)`) enter at the bottleneck: `GroupNorm(1)` then a zero-initialized 1x1 conv, resized to the bottleneck grid. Starts as a no-op, so warm starts stay valid. **The teacher is needed again at inference** (`--teacher-checkpoint`). |
| B. REPA alignment | `loss.repa_weight` (0.5), `loss.repa_gamma` (0.7), `loss.repa_stop_step` | REPA [2410.06940](https://arxiv.org/abs/2410.06940), iREPA [2512.10794](https://arxiv.org/abs/2512.10794), HASTE | The bottleneck features (also of *noisy* inputs) are projected by one 3x3 conv (iREPA) and aligned (1 - cos) with the teacher's features of the true **color** image, whose tokens are spatially normalized (`(z - gamma * mean_hw) / std_hw`). `repa_stop_step` switches it off later: REPA mainly speeds up early training and can hurt later. Training only; no inference cost. |
| C. Classifier-free guidance | `flow.cond_dropout` (0.1), `flow.guidance_scale` (1.5), `--cfg` | classifier-free guidance, as used by colorization diffusion models, e.g. [2505.15812](https://arxiv.org/abs/2505.15812), [2404.16678](https://arxiv.org/abs/2404.16678) | `cond_dropout` of the samples are trained without the image (L blanked, no features, a learned null embedding added to the time embedding). Sampling: `v = v_null + w (v_cond - v_null)`; w > 1 pushes away from the "average colorization" of the null model: more vivid, less diverse. **w is free after training** (`--cfg`), costs 2x forward passes. |
| D. x-prediction | `flow.prediction=x`, `flow.x_floor` (0.05) | JiT "Back to Basics" [2511.13720](https://arxiv.org/abs/2511.13720) | The network outputs the clean `ab`; `v = (x_hat - x_t) / max(1 - t, x_floor)`. The loss is still the velocity MSE (so `flow_loss` stays comparable), the target is a smoother, lower-dimensional object. |
| E. Colorfulness | `loss.colorfulness_weight` (0.3), `loss.colorfulness_mode` | DDColor [2212.11613](https://arxiv.org/abs/2212.11613) | Hasler-Suesstrunk colorfulness of the decoded clean estimate. `deficit` (default): `relu(CF_true - CF_est) / 100`, only punishes estimates duller than the truth. `absolute`: DDColor's own `1 - CF/100`, also rewards oversaturation. Weighted like the perceptual loss by `t ** perceptual_time_power`. |

Together with the existing color bins and perceptual loss: `configs/strong.yaml` (fill in the teacher checkpoint).

```bash
python -m experiments.grey2rgb.v3.train --path-config experiments/grey2rgb/v3/configs/strong.yaml \
    --preset small --data /data/photos --output-dir runs/v3_strong
python -m experiments.grey2rgb.v3.evaluate --checkpoint runs/v3_strong/best.pt --data /data/test \
    --teacher-checkpoint /path/to/dino --cfg 1.5 --bin-guidance 0.5 --output-dir runs/v3_strong/eval
```

Details worth knowing:

- Unconditional samples (`cond_dropout`) only count for the flow loss. Bin, perceptual, REPA and colorfulness terms
  skip them, since they judge the colorization *of this image*.
- `best.pt` is still selected by the pure conditional `flow_loss` (with `prediction=x` it is the same velocity
  quantity), so runs with different measures stay comparable.
- The trainer sets `model.cond_dim` / `model.repa_dim` from the teacher; they are stored in the checkpoint config.
  `evaluate` / `colorize` rebuild the teacher from the stored `semantic` section; `--teacher-checkpoint` replaces
  the stored weights path (e.g. on another machine) and a feature-size mismatch is an error.
- Guidance and the bin guidance combine: CFG acts on the flow velocity, the bin estimate comes from the conditional
  branch.

### Ablation ladder

Same data, preset and `train.max_steps`; each rung adds one block (revert any block with one `--set`):

```bash
T="semantic.teacher=dino-v2 semantic.checkpoint=/path/to/dino"
python -m ...v3.train ... --output-dir runs/r0_flow
python -m ...v3.train ... --output-dir runs/r1_bins   --set loss.kind=color_bins
python -m ...v3.train ... --output-dir runs/r2_input  --set loss.kind=color_bins $T model.semantic_input=true
python -m ...v3.train ... --output-dir runs/r3_repa   --set loss.kind=color_bins $T model.semantic_input=true loss.repa_weight=0.5 loss.repa_stop_step=40000
python -m ...v3.train ... --output-dir runs/r4_cfg    --set <r3> flow.cond_dropout=0.1 flow.guidance_scale=1.5
python -m ...v3.train ... --output-dir runs/r5_color  --set <r4> loss.colorfulness_weight=0.3
python -m ...v3.train ... --output-dir runs/r6_x      --set <r5> flow.prediction=x      # = configs/strong.yaml (+ perceptual 0.1)
# guidance sweeps need no new training:
for w in 1 1.5 2 3; do python -m ...v3.evaluate --checkpoint runs/r6_x/best.pt --cfg $w ... --output-dir runs/r6_x/eval_cfg$w; done
```

If the budget allows only two runs, take r0 and `strong.yaml`; if the strong one is worse, r2 (semantic input) is the
most likely single winner, and `prediction=x` the most likely to hurt.

### Honest caveats

- None of this was trained or measured here. Unit tests cover the mechanics (starts as a no-op, CFG formula, masking,
  early stop, checkpoint round trip, CLIs), not the quality.
- REPA / iREPA numbers (e.g. FID 19.06 to 16.96 for SiT-XL/2, 100K steps) are for ImageNet latent transformers; the
  gain shrinks with long training. A small conv U-Net on colorization may behave differently, hence the early stop.
- JiT's argument for x-prediction concerns high-dimensional pixel patches; for a conv U-Net on 2 channels it is an
  experiment, not a known win. It is the last rung on purpose.
- The colorfulness loss can make colors vivid but not *correct* (v2's blue clothes). The `deficit` mode limits
  oversaturation; it does not fix wrong semantics, that is the job of A and B.
- Guidance values above about 2 usually trade diversity and sometimes artifacts for saturation: choose by the
  previews and `delta_e_best` / `diversity_ab`, not by `delta_e` alone.

Kept from earlier versions: L input, data pipeline and split, augmentation, metrics, trainer behaviour (EMA,
resume, warm start). `FlowColorizer(x)` returns one `ab` sample, so the L -> ab contract still holds.

Not carried over: the scene distillation loss of v2 (needs the context head; the perceptual loss is available, see above).
Cost: sampling needs about `2 * sample_steps` forward passes per sample (Heun), far slower than v2.

## Usage

```bash
python -m experiments.grey2rgb.v3.train --preset small --data /data/photos --output-dir runs/v3

# warm start from v2 (L filters kept; noisy-ab input channels, output conv and time layers start fresh)
python -m experiments.grey2rgb.v3.train --preset small --data /data/photos --init-from runs/v2/best.pt \
    --output-dir runs/v3_warm

python -m experiments.grey2rgb.v3.colorize --checkpoint runs/v3/best.pt --input gray/ --output out/ --num-samples 4

# comparison with v2: evaluate both with the v3 script, then the v2 compare tool
python -m experiments.grey2rgb.v3.evaluate --checkpoint runs/v2/best.pt --data /data/test --output-dir runs/v2/eval
python -m experiments.grey2rgb.v3.evaluate --checkpoint runs/v3/best.pt --data /data/test --output-dir runs/v3/eval
python -m experiments.grey2rgb.v2.compare --run v2=runs/v2/eval v3=runs/v3/eval
```

## Comparing v1, v2 and v3

All three are evaluated by the same script and sampled data order, so the reports are comparable. Suggested runs
(same `--data`, `train.max_steps`, preset; only the lines below differ):

```bash
T="semantic.teacher=dino-v2 semantic.checkpoint=/path/to/dino"
python -m experiments.grey2rgb.v3.train --preset small --data D --output-dir runs/v3_flow
python -m experiments.grey2rgb.v3.train --preset small --data D --output-dir runs/v3_bins  --set loss.kind=color_bins
python -m experiments.grey2rgb.v3.train --preset small --data D --output-dir runs/v3_dino  --set $T loss.perceptual_weight=1.0
python -m experiments.grey2rgb.v3.train --preset small --data D --output-dir runs/v3_both  --set $T loss.perceptual_weight=1.0 loss.kind=color_bins
# then evaluate every run (v1/v2 checkpoints too) with v3.evaluate --teacher dino-v2 ... and use v2.compare
```

Read `delta_e_best` / `delta_e_ensemble` and the previews together with `delta_e`: a sampler is judged on the
distribution it draws, and the mean ab error of an average color can look better than a vivid, plausible one.

## Runtime and memory

Sampling dominates: `samples x (2 x steps - 1)` forward passes per image with Heun (156 at the defaults).

| Lever | Effect |
|---|---|
| `flow.sample_steps`, `--steps` | runtime is proportional; the effect on quality has not been measured |
| `flow.val_sample_steps` (10) | validation during training only; `best.pt` uses `flow_loss` |
| `--parallel` (colorize: all samples on GPU, otherwise 1) | samples per forward pass: memory up, better GPU use |
| `--amp bf16` (colorize default on GPUs that support it) | less memory, usually faster |
| `model.activation_checkpointing=true` | much less training memory, slower step |
| `model.semantic_input` | + one teacher forward per image at inference and in training (no gradient) |
| `flow.guidance_scale` != 1 | sampling needs 2x the forward passes (conditional + null batch) |
| `loss.repa_weight`, `loss.colorfulness_weight` | REPA: one teacher forward on the color target (shared with the perceptual loss); colorfulness: negligible |
| `loss.kind=color_bins` | + logits `(B, ~300, H/4, W/4)` in training; the sampler decodes them every step (cheap next to the network) |
| `semantic.teacher`, `loss.perceptual_weight` | + one teacher forward/backward per step; `semantic.recompute_grad=true` trades time for memory |

Inference loads checkpoints memory-mapped. Measured numbers and the changes behind them: next section.

## Measuring and reducing runtime and memory

```bash
python -m experiments.grey2rgb.v3.benchmark --matrix --preset small --batch-size 8 --image-size 96   # table
python -m experiments.grey2rgb.v3.benchmark --scenario train --preset small --set <overrides>       # one scenario
```

One scenario per process (own peak memory), synthetic images, no data needed. Scenarios that use the semantic
teacher use a random ViT-S/16 at 224 px as stand-in (timing only). **Run it on the GPU you train on**: the numbers
below are from a 2-core CPU without GPU (preset `small`, 96 px, batch 8), so they show shares and memory, not GPU
speed.

Where the time goes (CPU, fp32, plain config; the shares are what carries over):

| Part | Finding |
|---|---|
| Training step | network forward + backward; with teacher losses one ViT pass each for the gray input, the color target and (with gradient) the prediction: with a ViT-S/224 stand-in the teacher is about 40 % of the step |
| Validation | sampling is 92 % of it (`val_sample_batches` x `num_samples` x `2 x val_sample_steps - 1` network passes), one validation costs about 75 training steps at the defaults; the metrics only 8 % |
| Network | evenly spread over stages (no single hot spot): decoder 38 %, encoder 28 %, refine 9 %, context 8 % |
| Memory, training | parameters + gradients + AdamW state + EMA are 5 copies of the weights (56M parameters: 1.1 GB); activations saved for backward were 816 MB, 70 % of them at full resolution |

Changes (all give identical results, see the tests):

| Change | Effect (measured) | Why it is exact |
|---|---|---|
| `EfficientResBlock` keeps two feature maps per block instead of four (`components/cnn/efficient_blocks.py`; also used by v1/v2) | saved activations 816 to 579 MB (-29 %); peak training memory 1.81 to 1.50 GB above baseline (-17 %), 1.80 to 1.56 GB (-13 %) with teacher, REPA and perceptual loss; step time unchanged | forward is the same expression; backward recomputes only norm and SiLU (as before) and calls the convolution's backward directly; outputs equal, gradients equal (fp32 and bf16 autocast, frozen parameters, channels-last) |
| Sampling keeps autocast's low-precision weight copies for the whole run (`cached_autocast_weights`) | about 3 % on this CPU (noise level), more for small batches; the cost is one bf16 copy of the weights while sampling | the same casts, done once: samples are bit-identical |
| Sampler builds the doubled CFG batch (image, features, null flags) once instead of in every step | removes a host-to-device copy per step on GPU; not measurable on CPU | same tensors |
| Validation / evaluation computes the teacher features of the target once per batch instead of once per sample | 3 of 8 teacher passes less per batch with 4 samples (about 3 % of a validation with the teacher) | same values |
| `gray_features` convert Lab to RGB in float32 outside autocast | no speed change; fixes a rounding of the gray values under bf16 and a failure of the teacher's resize on CPU with bf16 | float32 is what the fp32 path computed already |

Not changed, because it would change results or cannot be verified without a GPU: sampler steps, solver, precision,
`torch.compile`, channels-last. Levers you can pull without touching quality, in order of effect: `--parallel`
(samples per forward pass, better GPU use), `flow.val_sample_batches` / `flow.val_sample_steps` (validation only,
`best.pt` uses `flow_loss`), `val_every`, `semantic.recompute_grad=true` (teacher activations are about a third of the
saved memory with the perceptual loss), `model.activation_checkpointing`.

Sampling cost per image is `num_samples x (2 x steps - 1)` network passes, doubled by `flow.guidance_scale != 1`.

## Metrics

| Metric | Meaning |
|---|---|
| `delta_e`, `colorfulness`, ... | mean over samples: quality of one draw, comparable with v1/v2 |
| `delta_e_best` | closest of the N samples to the truth |
| `delta_e_ensemble` | error of the averaged sample |
| `diversity_ab` | mean distance between samples (higher = more varied, not automatically better) |
| `uncertainty_ab` | mean per-pixel spread across samples |
| `flow_loss` | validation velocity MSE with fixed noise; selects `best.pt` (never includes the optional terms) |
| `repa`, `colorfulness` (train log) | the new loss terms, of the last logged step |
| `sem_dist` | with a teacher: feature distance between sample and truth (as in v2) |

Previews have the columns: input, sample 1..N, uncertainty (blue low, red high), ground truth.
