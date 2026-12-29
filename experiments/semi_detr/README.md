# Semi-DETR

Semi-supervised DETR with an EMA teacher and pseudo labels (`components/semi_detr`), using the fixed-resolution DETR of
`components/detection/detr.py`. Run from the repository root.

| Entry point | Purpose |
| --- | --- |
| `train.py` | training with burn-in, EMA teacher and COCO val2017 mAP (`--eval-interval`, `--eval-batch-size`) |
| `eval_semi_detr_pseudo.py` | quality of the teacher's pseudo labels against ground truth (`--score-thr`, `--sweep`) |
| `export_semi_detr.py` | export a checkpoint |
| `smoke_test.py` | quick end-to-end check on small inputs |

The trainer, COCO evaluation and model / dataset builders are in `components/semi_detr` (`trainer.py`, `evaluation.py`,
`builders.py`), shared with `mixed_pl` and `efficient_teacher`.

```bash
python experiments/semi_detr/train.py --data-root ./data/coco --labeled-ratio 0.1
python experiments/semi_detr/train.py --data-root ./data/coco --labeled-ratio 0.1 --burn-in-iters 120000 --total-iters 120000  # supervised baseline
python experiments/semi_detr/train.py --data-root ./data/coco --unlabeled-root ./data/unlabeled
```

* A `--labeled-ratio` strictly between 0 and 1 (default 0.1) splits the COCO train split once with `--split-seed`
  (default 42). Keep annotation file and split options unchanged when resuming or comparing runs.
* After burn-in the logs show pseudo labels per image and their mean teacher confidence (confidence is not accuracy).
* Evaluation needs `pycocotools` and `annotations/instances_val2017.json`. Large detection batches with worker
  prefetching need a higher open-file limit (`ulimit -Sn 65536`).
* Loss options (defaults keep the legacy behavior): `--detr-loss-recipe improved` (background weight 0.1, coordinate-summed
  L1) and `--exclude-crowd true` (COCO crowd boxes are not matched; unmatched queries over them stay background). They
  can also be set in a YAML file passed with `--path-config`; `mixed_pl` uses the same `detr_loss_recipe`.
* The same split, evaluation and checkpoint code is used by [`mixed_pl`](../mixed_pl) and
  [`efficient_teacher`](../efficient_teacher). DETR-specific recipes are in
  [`supervised_baselines/detr`](../supervised_baselines/detr/README.md).

## Semi-DETR 20% baseline

`experiments/semi_detr/semi_detr_20.yaml` runs a supervised-only baseline on
the original 20% split, in a new output directory. It uses the improved DETR
loss (background weight 0.1 and coordinate-summed L1) and excludes COCO crowd
boxes from supervised matching. Unmatched queries over crowd regions are still
treated as background. Standard attention has no auxiliary decoder losses.
Other configurations retain the legacy loss and crowd handling by default.

```bash
python -m experiments.semi_detr.train --path-config experiments/semi_detr/semi_detr_20.yaml
```

Compare validation AP and pseudo-label precision before starting a semi-supervised
run. A selected baseline checkpoint can be resumed in a separate output directory
with `--resume`, `--burn-in-iters` set to its iteration, and a larger `--total-iters`;
the EMA teacher will initialize from the student. Keep the loss recipe, crowd
handling and data split unchanged. New checkpoints record the loss and crowd
settings and reject incompatible resumes; old checkpoints use their run config
or legacy defaults.

Tests: `python -m pytest experiments/semi_detr components/semi_detr`.
