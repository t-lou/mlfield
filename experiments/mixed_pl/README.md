# MixPL

Mixed pseudo labels for semi-supervised detection (arXiv:2312.07006) on the fixed-resolution DETR. Run from the
repository root; data splitting, external unlabeled folders, checkpointing and COCO val2017 mAP are shared with
[`semi_detr`](../semi_detr).

| Entry point | Purpose |
| --- | --- |
| `train.py` | training; `--method mixpl` (default), `mean-teacher` or `supervised` |
| `eval_mixed_pl_pseudo.py` | quality of the pseudo labels |
| `export_mixed_pl.py` | export a checkpoint |
| `model.py` | detector wrapper used by the trainer |

```bash
python experiments/mixed_pl/train.py --path-config experiments/mixed_pl/mixed_pl_10.yaml --method mixpl
python experiments/mixed_pl/train.py --path-config experiments/mixed_pl/mixed_pl_10.yaml --method supervised
python experiments/mixed_pl/train.py --path-config experiments/mixed_pl/mixed_pl_10.yaml --method mean-teacher
```

* `mixpl`: pseudo Mixup with the previous iteration's strong views (50:50), four-image pseudo Mosaic at the input
  resolution, and category-frequency resampling of the labeled images (`--resample-power`, 0 disables it).
* For comparable runs use the same labeled ratio, split seed, training seed, budget and detector in all methods.
* This is not the paper's DINO / multiscale recipe; the logged pseudo-label counts describe the raw teacher predictions
  before mixing.

Tests: `python -m pytest experiments/mixed_pl`.
