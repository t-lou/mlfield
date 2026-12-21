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
  `data/cifar10` and `data/cifar-100-dataset-original`. The split search is a bounded folder-only walk (it never
  lists class folders, so ImageNet-sized roots are fast and a CIFAR-100 class called `train` is no split), and hidden
  entries (`.ipynb_checkpoints`, `__MACOSX`, `._*`, `.DS_Store`) are ignored instead of becoming classes or crashing PIL.
* `classifier --cache {auto,on,off}` (default `auto`): small datasets whose images share one size (CIFAR) are decoded
  once into a uint8 tensor (`--cache-max-mb`, default 4096) and augmented in batches on the training device (random
  resized crop + flip, evaluation resize + center crop), instead of per-image PIL work in worker processes. On a CPU
  `auto` does this only for `--image-size` up to 64. On 2 CPU cores with synthetic 32x32 PNGs the loader went from about
  10k to about 100k images/s after the first epoch; GPU speed was not measured. The batched crop is an approximation of
  torchvision's (crop clamped to the image, mild 2x2 averaging when shrinking); `--cache off` restores the exact PIL path.
* Notes live in `yolo/notes` and `detr/notes`.

Tests: `python -m pytest experiments/supervised_baselines`.
