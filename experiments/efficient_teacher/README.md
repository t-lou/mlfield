# Efficient Teacher

Efficient Teacher (arXiv:2302.07577) for semi-supervised object detection, with two detectors
(`components/efficient_teacher`). Run from the repository root.

| `--model` | Detector | Pseudo labels |
| --- | --- | --- |
| `fast_rcnn` (default) | Faster R-CNN, ResNet-FPN of [`supervised_baselines/fast_rcnn`](../supervised_baselines/fast_rcnn) | detections of the EMA teacher; reliable ones are ground truth, uncertain ones are ignore regions |
| `yolo` | in-house YOLOv8 (`components/cnn/yolo.py`) | objectness / class scores, as in the paper |

The paper is built on the one-stage YOLOv5. The Faster R-CNN variant is an adaptation in the style of Unbiased Teacher
and Soft Teacher that keeps the Pseudo Label Assigner of Efficient Teacher: score >= `tau_high` is reliable,
`tau_low` <= score < `tau_high` is uncertain, below is background. For the two-stage head an uncertain box is an
*ignore region*: proposals and anchors that overlap it and would be trained as background are skipped, so unlabeled
objects are not suppressed. Scores are softmax class probabilities there, so `tau_low` / `tau_high` do not transfer
from the YOLO runs. By default the unlabeled images train only the classification and objectness losses
(`--unsup-box-loss` adds the box regression on reliable boxes).

| Entry point | Purpose |
| --- | --- |
| `train.py` | training; data split and COCO evaluation are shared with [`semi_detr`](../semi_detr) |
| `evaluation.py` | COCO-style validation of the teacher (`APEvaluator` for YOLO, `RCNNEvaluator` for Faster R-CNN) |

```bash
python experiments/efficient_teacher/train.py --labeled-ratio 0.1
python experiments/efficient_teacher/train.py --labeled-ratio 0.1 --model yolo
python experiments/efficient_teacher/train.py --labeled-ratio 0.1 --burn-in-iters 120000
python experiments/efficient_teacher/train.py --labeled-ratio 1.0 --unlabeled-root ./data/unlabeled
```

* Without `--unlabeled-root` the COCO train split is divided once by `--labeled-ratio` and `--split-seed`.
* A supervised baseline on the same subset: set `--burn-in-iters` equal to `--total-iters`.
* Fields that depend on the detector (`weight_decay`, `nms_iou_threshold`, batch sizes) are `null` in the config and
  take the value of `--model`; set them explicitly to override.
* Faster R-CNN starts from ImageNet weights (`--pretrained-backbone`, downloaded by torchvision; `--backbone-checkpoint`
  takes a [`classifier`](../supervised_baselines/classifier) run instead). Without any pretrained weights all ResNet
  stages are trained.
* `--init-checkpoint` starts from a checkpoint of the matching supervised script
  ([`fast_rcnn`](../supervised_baselines/fast_rcnn) or [`yolo`](../supervised_baselines/yolo)). It must have been
  trained on the labeled subset only; a model trained on all of COCO train has seen the "unlabeled" labels.
* Checkpoints hold the EMA teacher as `model_state_dict` (the evaluated network) and the student as
  `student_state_dict`.

Status: first draft. Tests: `python -m pytest experiments/efficient_teacher`.
