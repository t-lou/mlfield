# v2 evaluation plan: comparison with v1 and ablations

**Status: planned, not executed. Every result cell below is intentionally empty.** No numbers have been produced
for v1 or v2 yet; nothing here should be read as a result.

## Success criteria (fixed before running)

From the v2 brief: *demonstrably better semantic color reasoning and improved visual quality on
out-of-distribution (OOD) images.* Operationalized:

1. On OOD sets, v2 improves `gross_error` and `sem_dist` over v1 with a paired-bootstrap 95% CI that excludes 0,
   on at least half of the OOD sets.
2. On in-distribution data, `delta_e` does not get significantly worse.
3. The in-to-OOD gap of `delta_e` (printed by `compare.py`) shrinks.
4. In a blind side-by-side on a fixed OOD panel, v2 is preferred more often than v1.

If 1 and 3 fail while 2 holds, the architecture is not buying robustness and the extra cost is not justified.

## Protocol

Same data, same validation split (v1 data code), same step budget, same preset, seeds 42/43/44, EMA weights.

```bash
# 1. train (one command per variant and seed; nothing is executed by the script)
python -m experiments.grey2rgb.v1.train --preset small --data $TRAIN --output-dir runs/v1_s42 --set train.seed=42 train.max_steps=100000
python -m experiments.grey2rgb.v2.ablations --data $TRAIN --teacher-checkpoint $DINO --seeds 42 43 44

# 2. evaluate every checkpoint with the same script (works for v1 and v2 checkpoints)
python -m experiments.grey2rgb.v2.evaluate --checkpoint runs/v1_s42/best.pt --data $TEST \
    --ood art=$OOD/art archive=$OOD/archive stylized=$OOD/stylized \
    --teacher mae --teacher-checkpoint $MAE --output-dir runs/v1_s42/eval

# 3. compare (baseline first)
python -m experiments.grey2rgb.v2.compare --run v1=runs/v1_s42/eval v2=runs/ablations/ctx_full_s42/eval
```

Use a teacher family for `--teacher` evaluation that differs from the training teacher (train with DINO,
measure `sem_dist` with MAE or I-JEPA), otherwise v2 is graded on its own objective.

Suggested OOD sets (no overlap with training sources): paintings/illustrations, scanned historical photographs
converted to L, stylized or synthetic renders, a domain far from the training photos (e.g. aerial or macro).
Truly gray archival images have no ground truth: use them only for the qualitative panel.

## Metrics

| Metric | Meaning | Better |
|---|---|---|
| `delta_e` | CIE76 mean over pixels | lower |
| `gross_error` | fraction of pixels with delta E > 20 (wrong colors, not plausible alternatives) | lower |
| `sem_dist` | 1 - cosine of SSL-teacher features, prediction vs truth ("same scene?") | lower |
| `ab_acc_10`, `ab_mae` | accuracy within 10 ab units / mean abs error | higher / lower |
| `psnr`, `ssim` | on RGB after gamut clipping | higher |
| `colorfulness` vs `colorfulness_target` | desaturation check | close to target |
| `gray_*` | no-color baseline; a useful model beats it | |

Pixel metrics punish plausible but different colors; that is why `gross_error`, `sem_dist` and the qualitative
panel carry the decision.

## Comparison with v1 (to fill)

| set | metric | v1 | v2 (`ctx_full`) | delta | 95% CI | verdict |
|---|---|---|---|---|---|---|
| in_dist | delta_e | | | | | |
| in_dist | gross_error | | | | | |
| in_dist | sem_dist | | | | | |
| OOD (each) | delta_e | | | | | |
| OOD (each) | gross_error | | | | | |
| OOD (each) | sem_dist | | | | | |
| OOD (each) | colorfulness / target | | | | | |
| cost | parameters (v1 33.9M vs v2 55.1M, small), ms/image and peak train memory on the target GPU (`v2.benchmark`; CPU numbers are in `v2/README.md`) | | | | | |

## Ablations

Reference: `ctx_full`. Commands: `python -m experiments.grey2rgb.v2.ablations --list`.

| Variant | Isolates | in-dist delta_e | OOD gross_error | OOD sem_dist | Conclusion |
|---|---|---|---|---|---|
| v1 | baseline | | | | |
| `res_v2recipe` | recipe without new architecture | | | | |
| `res_param_matched` | capacity: v1 widened to ~v2 size (small preset: 53M vs 55M) | | | | |
| `ctx_arch_only` | architecture without new recipe | | | | |
| `ctx_depth0` | local strengthening (refine) alone | | | | |
| `ctx_no_scene` | scene tokens and decoder fusion | | | | |
| `ctx_bottleneck_only` | hierarchical injection | | | | |
| `ctx_no_refine` | refine stage | | | | |
| `ctx_depth2` / `ctx_depth8` | context capacity | | | | |
| `ctx_perceptual` | perceptual loss | | | | |
| `ctx_distill` | scene distillation | | | | |
| `ctx_aug` | luminance augmentation | | | | |
| `ctx_full` | everything | | | | |
| `ctx_full_random_teacher` | SSL knowledge vs. extra supervision (random frozen teacher) | | | | |
| `ctx_full_warm_v1` | warm start from v1 | | | | |
| `ctx_full_pretrain` | masked-luminance pretraining | | | | |

Reading the table: v2 has 1.6x to 2.0x the parameters of v1 (measured), so `res_param_matched` is the fair
baseline for the architecture claim. `res_v2recipe` vs `ctx_arch_only` separates recipe from architecture; if `res_v2recipe`
already reaches `ctx_full`, the transformer is not the cause of the gain and v2 should be simplified.
Report mean and spread over the three seeds; differences smaller than the seed spread are not conclusions.
