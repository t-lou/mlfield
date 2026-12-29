# supervised_baselines

Supervised detectors and an image classifier for testing augmentations, distillation and teacher-student methods.
Run from the repository root (see the top-level README). All trainers (`yolo`, `fast_rcnn`, `classifier`, `detr`, `detr_v2`, `yolo_multitask`) run as files with a config dataclass
and YAML file, like `semi_detr`, e.g. `python experiments/supervised_baselines/yolo/yolo.py --help`. Every field is a flag
(`--output-dir`; booleans also `--no-amp`) and a key of the file given by `--path-config` (flags win; a missing file is
written with the defaults). The configs live in `components/definitions/baseline_train_config.py`. Renamed flags:
`--save-dir` -> `--output-dir`, `--disable-amp` -> `--no-amp`, `--no-eval-ap` / `--no-eval-teacher` unchanged.

| Folder | Model | Entry points |
| --- | --- | --- |
| `yolo/` | YOLOv8 (`components.detection.yolo`), optional ViT-teacher distillation (MAE, DINO, I-JEPA) | `yolo`, `yolo_inference`, `report_yolo`, `compare_yolo_epchos` |
| `yolo_multitask/` | YOLOv8 with optional instance segmentation and person pose heads | `train` |
| `detr/` | DETR and frozen-DINO DETR (`components.detection.detr`) | `detr`, `detr_dino`, `detr_eval`, `detr_inference`, `benchmark_speed` |
| `detr_v2/` | DETR with optional mask and keypoint heads ([details](detr_v2/README.md)) | `detr_v2` |
| `fast_rcnn/` | Faster R-CNN, ResNet-FPN (torchvision parts) | `fast_rcnn`; model in `components.detection.fast_rcnn` (`build_fast_rcnn`, `predict`, `load_fast_rcnn`) |
| `classifier/` | torchvision classifiers, DeiT and small-image Wide ResNets (`wrn_28_2`, `wrn_28_8`, `wrn_37_2`) | `classifier`, `capacity`; model in `components.classification.classifier_model` (`build_classifier`, `preprocess`, `load_classifier`) |

* Detectors report COCO-style AP / AP50 with `components.detection.metrics.average_precision`, so `yolo`, `fast_rcnn` and the
  `efficient_teacher` runs compare with each other (not official COCO crowd/area evaluation).
  DETR uses its own COCO evaluator, see [`detr/README.md`](detr/README.md).
* `fast_rcnn` is Faster R-CNN: a Fast R-CNN box head on proposals of a learned RPN. Fast R-CNN proper needs
  externally computed proposals (Selective Search), which this repository does not have.
* `fast_rcnn` and `classifier` save `epoch_<n>.pth` with the model config, so `load_fast_rcnn` / `load_classifier` can
  rebuild them as teachers without extra arguments. Fresh runs refuse an `--output-dir` with epoch checkpoints; use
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
* `fast_rcnn --backbone-checkpoint <classifier epoch_n.pth>` starts the ResNet body from a `classifier` run (EMA weights
  if the run kept them; the architecture must match `--backbone`). BatchNorm is frozen then, as with
  `--pretrained-backbone`; the FPN and heads start random. Rebuilding the detector from its own checkpoint does not need
  the classifier file. A backbone trained at 32 px (CIFAR) transfers poorly to 640 px detection; train it at a larger
  `--image-size` if it is meant for detection.
* The classifier builds torchvision ViT / MaxViT for the configured `--image-size` and returns plain logits for
  Inception / GoogLeNet (no auxiliary heads); resuming with `--ema-decay` newly enabled starts the average from the
  resumed weights.
* Transformer versus CNN at equal capacity: `--arch deit_tiny|small|base` (attention) and `--arch convnet_tiny|small|base`
  (ConvNeXt with `--width-mult` and a `--patch-size` stem) share the recipe, drop path 0.1 and optimizer groups.
  `--match-capacity-of deit_small [--match-metric params|flops] [--reference-patch-size N]` solves the CNN width for the
  chosen metric and logs the achieved ratios; the width is stored in the checkpoint config. Parameters and FLOPs cannot
  both match: at 224 px a CNN with the parameters of DeiT-S/B has about 0.8x its FLOPs (0.73x for DeiT-Ti), and at 32 px
  with a 2 px CNN stem against a 4 px DeiT patch only about 0.2x. Pick the metric you want to control, and look at the table
  first: `python -m experiments.supervised_baselines.classifier.capacity --reference deit_small --image-size 32
  --num-classes 10 --reference-patch-size 4 --patch-size 2`. The total stride of a `convnet_*` is `8 * patch-size`.
* Per-model details: [`yolo/`](yolo/README.md), [`yolo_multitask/`](yolo_multitask/README.md), [`detr/`](detr/README.md). Notes live in `yolo/notes` and `detr/notes`.

## Quick use

`fast_rcnn` is the RPN-based successor of Fast R-CNN (Fast R-CNN proper needs external proposals). Both new trainers
save `epoch_<n>.pth`, refuse to continue in a used `--output-dir` unless `--resume` is given, and reload as teachers:

```bash
python experiments/supervised_baselines/fast_rcnn/fast_rcnn.py --data-root data/kaggle/coco/coco2017 --augment
python experiments/supervised_baselines/classifier/classifier.py --data-root data/imagenet --arch resnet50
```

```python
from components.detection.fast_rcnn import load_fast_rcnn, predict
from components.classification.classifier_model import load_classifier, preprocess

detector, _ = load_fast_rcnn("frcnn_runs/a/epoch_12.pth", "cuda")
pseudo_labels = predict(detector, images_in_0_1, score_threshold=0.7)  # [(boxes XYXY, scores, 0-based labels)]
classifier, _ = load_classifier("runs/classifier/epoch_100.pth", "cuda")  # EMA weights if the run kept them
logits = classifier(preprocess(images_uint8))
```

Semi-supervised training of the same classifiers: [`../fixmatch/`](../fixmatch/README.md).

Tests: `python -m pytest experiments/supervised_baselines`.
