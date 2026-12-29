# DETR

DETR and frozen-DINO DETR (`components.detection.detr`) with COCO evaluation, inference and a speed benchmark.
Part of [`supervised_baselines`](../README.md); run the scripts from the repository root as files, like
[`semi_detr`](../../semi_detr): `python experiments/supervised_baselines/detr/detr.py ...`.

`detr` and `detr_dino` take their options from `DetrTrainConfig` / `DetrDinoTrainConfig`
(`components/detection/detr_train_config.py`): every field is a flag, `--path-config` names a YAML file (default
`experiments/supervised_baselines/detr/default_detr.yaml` / `default_detr_dino.yaml`, created with the defaults if
missing) and flags override the file. The run directory (`--output-dir`) gets a log and a `config.yaml` snapshot.
Booleans are `--augment` / `--no-augment`; the former negative flags became `--no-eval-teacher` (`eval_teacher`),
`--no-box-refine`, `--no-aux-loss` and, for `detr_dino`, `--no-amp` (was `--disable-amp`).

| Entry point | Purpose |
| --- | --- |
| `detr` | train DETR (`--recipe improved` by default) |
| `detr_dino` | train DETR on a frozen DINO backbone |
| `detr_eval` | COCO mAP / AP50 of a checkpoint |
| `detr_inference` | draw and export detections |
| `benchmark_speed` | training / inference speed |

## Evaluation, recipes and augmentation

Both DETR trainers (`experiments.supervised_baselines.detr.detr` and `experiments.supervised_baselines.detr.detr_dino`)
report COCO mAP (IoU 0.50:0.95) and AP50 every epoch by default, alongside loss
and the separately named foreground-rate proxy. Metrics are fractions, not
percentages. COCO evaluation runs an additional validation pass without a
distillation teacher; frozen-DINO still uses its required backbone. Set
`--eval-map-every N` to change the interval, or `0` to disable AP. New checkpoints
save input resolution, category IDs, and `coco_metrics`, `val_ap`, `val_ap50`.
AP reporting itself does not change model weights.
Already-running processes must be restarted/resumed to pick up the new code.

New DETR runs default to `improved`: AdamW at 2e-4, no-object class weight 0.1,
coordinate-summed box L1 (weight 5), GIoU (weight 2), and gradient clipping at 0.1.
The old default combined SGD with full-weight background classification and
coordinate-mean L1, which weakened box regression by 4x relative to the intended
coordinate sum. It can reduce total loss while learning mostly background.
Validation now logs CE/L1/GIoU separately, unweighted foreground/background CE,
and matched-query classification accuracy, and saves them as `val_diagnostics`.
Matched accuracy includes the no-object prediction; it is not AP or precision.
Raw DETR and YOLO losses have different definitions/scales and are not comparable.

An omitted `--recipe` preserves the saved recipe on resume, including legacy
checkpoints without recipe metadata. Explicitly changing recipes while resuming
is rejected rather than loading SGD state into AdamW. To use the corrected
recipe after a legacy run, start fresh in a separate directory:

```bash
python experiments/supervised_baselines/detr/detr.py --recipe improved --output-dir detr_corrected
```

Fresh runs refuse to overwrite a directory containing epoch checkpoints.
Both DETR trainers support `--augment` (opt-in, as in YOLO). It applies the shared
YOLO detection recipe before ImageNet normalization: 50% random resized crop
(scale 0.8-1.0, ratio 0.9-1.1), mild affine (5 degrees, 5% translation, scale
0.9-1.1, probability 0.7), 50% horizontal flip, 50% color jitter, and 15% additive
noise (standard deviation 0.02). Images and boxes share geometric transforms;
invalid/out-of-frame boxes are removed together with their labels and crowd
flags, and areas are recomputed from the transformed boxes. Output remains the
fixed square training resolution. Validation, COCO evaluation and inference are
never augmented. Distillation teachers and frozen DINO consume the same
augmented images as the detector, with their existing input normalization.
Do not use image-only SSL crops or classification MixUp/CutMix directly on DETR
targets; they require corresponding box handling.

```bash
python experiments/supervised_baselines/detr/detr.py --augment --output-dir detr_augmented
python experiments/supervised_baselines/detr/detr_dino.py --augment --output-dir detr_dino_augmented
```

Checkpoints record `augmentation`; when resuming, pass `--augment` again to keep
it enabled. Omitting the flag retains the previous unaugmented behavior.
Use `--recipe legacy` only to reproduce older runs. The shared criterion defaults
and MixPL training are unchanged; MixPL still selects its loss recipe explicitly.
Neither a longer schedule nor pretrained initialization is a substitute for
fixing the background/localization loss imbalance. Validation AP must still be
measured in a fresh full run; a small training-set overfit test is not a forecast
of COCO validation AP.

```bash
python experiments/supervised_baselines/detr/detr_eval.py --checkpoint detr_checkpoints/epoch_100.pth \
    --data-root data/kaggle/coco/coco2017 --output metrics.json
python experiments/supervised_baselines/detr/detr_inference.py --checkpoint detr_checkpoints/epoch_100.pth \
    -i input.jpg -o detections.png --json-output detections.json \
    --data-root data/kaggle/coco/coco2017 --conf-threshold 0.5
```

These tools also accept MixPL/Semi-DETR checkpoints (automatically selecting the
EMA teacher after burn-in) and frozen-DINO checkpoints. Frozen-DINO needs its
original backbone; `--backbone-checkpoint` overrides the saved location.
Old standalone checkpoints default to 640px with a warning; supply
`--image-size` if they used a different resolution. Category names are optional
for inference (`--data-root`); without them, numeric category IDs are displayed.
Old checkpoints without a saved mapping assume sorted annotation category IDs.
Inference uses original-image XYXY coordinates, confidence filtering and no NMS.
COCO evaluation uses all predictions, independent of the visualization threshold.

Tests: `python -m pytest experiments/supervised_baselines/detr`. Notes live in `notes/`.
