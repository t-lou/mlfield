# Efficient Teacher

Efficient Teacher (arXiv:2302.07577) for semi-supervised object detection on the in-house YOLOv8 detector
(`components/efficient_teacher`, `components/cnn/yolo.py`). Run from the repository root.

| Entry point | Purpose |
| --- | --- |
| `train.py` | training; data split and COCO evaluation are shared with [`semi_detr`](../semi_detr) |
| `evaluation.py` | COCO-style validation of the student / teacher |

```bash
python experiments/efficient_teacher/train.py --labeled-ratio 0.1
python experiments/efficient_teacher/train.py --labeled-ratio 0.1 --burn-in-iters 120000
python experiments/efficient_teacher/train.py --labeled-ratio 1.0 --unlabeled-root ./data/unlabeled
```

* Without `--unlabeled-root` the COCO train split is divided once by `--labeled-ratio` and `--split-seed`.
* A supervised baseline on the same subset: set `--burn-in-iters` equal to `--total-iters`.
* `--init-checkpoint` starts from a checkpoint of [`supervised_baselines/yolo`](../supervised_baselines/yolo). It must
  have been trained on the labeled subset only; a model trained on all of COCO train has seen the "unlabeled" labels.

Status: first draft. Tests: `python -m pytest experiments/efficient_teacher`.
