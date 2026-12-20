# supervised_baselines

Supervised detectors and an image classifier for testing augmentations, distillation and teacher-student methods.
Run everything as modules from the repository root (see the top-level README), e.g.
`python -m experiments.supervised_baselines.yolo.yolo --help`.

| Folder | Model | Entry points |
| --- | --- | --- |
| `yolo/` | YOLOv8 (`components.cnn.yolo`), optional ViT-teacher distillation (MAE, DINO, I-JEPA) | `yolo`, `yolo_inference`, `report_yolo`, `compare_yolo_epchos` |
| `detr/` | DETR and frozen-DINO DETR (`components.vit.detr`) | `detr`, `detr_dino`, `detr_eval`, `detr_inference`, `benchmark_speed` |
| `fast_rcnn/` | Faster R-CNN, ResNet-FPN (torchvision parts) | `fast_rcnn` (trainer), `fast_rcnn_model` (`build_fast_rcnn`, `predict`, `load_fast_rcnn`) |
| `classifier/` | torchvision classifiers and DeiT | `classifier` (trainer), `classifier_model` (`build_classifier`, `preprocess`, `load_classifier`) |

* Detectors report COCO-style AP / AP50 with `yolo.average_precision`, so `yolo`, `fast_rcnn` and the
  `efficient_teacher` YOLO runs compare with each other (not official COCO crowd/area evaluation).
  DETR uses its own COCO evaluator, see the top-level README.
* `fast_rcnn` is Faster R-CNN: a Fast R-CNN box head on proposals of a learned RPN. Fast R-CNN proper needs
  externally computed proposals (Selective Search), which this repository does not have.
* `fast_rcnn` and `classifier` save `epoch_<n>.pth` with the model config, so `load_fast_rcnn` / `load_classifier` can
  rebuild them as teachers without extra arguments. Fresh runs refuse a `--save-dir` with epoch checkpoints; use
  `--resume` to continue.
* `classifier` reads `train/` plus `val/` or `test/` class-folder splits; nested roots are supported, including
  `data/cifar10` and `data/cifar-100-dataset-original`.
* Notes live in `yolo/notes` and `detr/notes`.

Tests: `python -m pytest experiments/supervised_baselines`.
