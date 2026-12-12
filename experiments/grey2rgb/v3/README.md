# Image colorization, Version 3 (generative: conditional flow matching)

> Overview of all versions: [`../README.md`](../README.md). Previous: [`../v2`](../v2/README.md).

## Status

Basic implementation. No unit tests, no training on real data, no GPU run, no quality or performance numbers.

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

Kept from earlier versions: L input, data pipeline and split, augmentation, metrics, trainer behaviour (EMA,
resume, warm start). `FlowColorizer(x)` returns one `ab` sample, so the L -> ab contract still holds.

Not carried over: perceptual and distillation losses (the network predicts a velocity, not an image).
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

## Runtime and memory

Sampling dominates: `samples x (2 x steps - 1)` forward passes per image with Heun (156 at the defaults).

| Lever | Effect |
|---|---|
| `flow.sample_steps`, `--steps` | runtime is proportional; the effect on quality has not been measured |
| `flow.val_sample_steps` (10) | validation during training only; `best.pt` uses `flow_loss` |
| `--parallel` (colorize: all samples on GPU, otherwise 1) | samples per forward pass: memory up, better GPU use |
| `--amp bf16` (colorize default on GPUs that support it) | less memory, usually faster |
| `model.activation_checkpointing=true` | much less training memory, slower step |

Inference loads checkpoints memory-mapped.

## Metrics

| Metric | Meaning |
|---|---|
| `delta_e`, `colorfulness`, ... | mean over samples: quality of one draw, comparable with v1/v2 |
| `delta_e_best` | closest of the N samples to the truth |
| `delta_e_ensemble` | error of the averaged sample |
| `diversity_ab` | mean distance between samples (higher = more varied, not automatically better) |
| `uncertainty_ab` | mean per-pixel spread across samples |
| `flow_loss` | validation velocity MSE with fixed noise; selects `best.pt` |

Previews have the columns: input, sample 1..N, uncertainty (blue low, red high), ground truth.
