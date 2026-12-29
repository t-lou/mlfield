# Multi-task YOLO

Does learning more tasks help or hurt each other? YOLOv8 detection, optionally with instance segmentation and
person pose on the same backbone and neck. Part of [`supervised_baselines`](../README.md).

```bash
for tasks in "det" "det seg" "det pose" "det seg pose"; do
  python experiments/supervised_baselines/yolo_multitask/train.py \
    --tasks "$tasks" --output-dir "runs/mt_${tasks// /_}"
done
```

Data: COCO 2017 with `instances_*.json` and, for `pose`, `person_keypoints_*.json`. Like `semi_detr`, the options are
the fields of `YOLOMultiTaskConfig` (`components/detection/yolo_multitask_config.py`): `--path-config` names a YAML file
(default `experiments/supervised_baselines/yolo_multitask/default_yolo_multitask.yaml`, created with the defaults if
missing), flags override it, and the run directory gets a `config.yaml` snapshot and a log. Booleans are
`--amp` / `--no-amp`; `--resume` continues from the latest `epoch_<n>.pth` in `--output-dir`.

## Model (`components/detection/yolo_multitask.py`)

| Task | Added to the detector | 640 px, variant s |
| --- | --- | --- |
| `det` | nothing (same modules and state-dict keys as `YOLOv8`) | 8.75 M, 17.9 GFLOPs |
| `seg` | 32 prototype masks at stride 4, 32 coefficients per cell | +0.82 M, +11.4 GFLOPs |
| `pose` | 17 x (x, y, visibility) per cell, supervised on persons only | +0.52 M, +1.7 GFLOPs |

`det` is always on: the other two are predicted per detection.

## Comparing runs

* For one seed, every task set starts from the same detector weights, sees the same batches and uses the same
  detection loss. Extra heads are gradient-clipped on their own.
* Compare `validation.bbox.ap` in `training_report.json` across the four runs; `segm` and `keypoints` show whether the
  extra tasks help each other (`det seg` vs `det seg pose`, `det pose` vs `det seg pose`).
* Use at least 2-3 seeds (`--seed`): the expected differences can be as small as seed noise.
* The loss weights (`--mask-weight 7.5`, `--kpt-weight 12`, `--kpt-vis-weight 1`, YOLOv8 gains) are part of the
  result. "Task X hurts detection" may only mean its weight is too high.
* AP comes from pycocotools (`bbox`, `segm`, `keypoints`), so it is not the same number as the AP of `yolo/`.

## Limits

* No augmentation: `yolo_transform` only handles boxes. Without it, long runs overfit.
* No teacher distillation, no inference / drawing script.
* Images are resized to a square; crowd boxes train the detector as positives (as in `yolo/`), but are ignored by
  the mask and keypoint losses.
* Mask AP costs time: about 0.2 s of CPU per validation image. Use `--eval-ap-interval` / `--max-val-images`.

Tested on CPU with synthetic COCO-format data (`test_multitask.py`), not on real COCO or a GPU.
