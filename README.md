# **mlfield**

My private playground and notes collection for ML.

---

## 🚀 **Overview**

**mlfield** is a modular, experimental ML repository designed for:

- **Fast iteration** on diverse ML experiments and research ideas
- **Modular structure** with clean separation of components, experiments, and utilities
- **Reproducible environments** via containerized dev setup (Docker + VS Code devcontainers)
- **Rich documentation** with research notes, logs, and conceptual writeups
- **Multiple ML domains** including autonomous driving, self‑supervised learning (SSL), vision transformers, and point cloud processing

It's intentionally lightweight and flexible—a notebook for iterating on ML research.

---

## 📁 **Repository Structure**

```
mlfield/
│
├── .devcontainer/      # Docker setup & VS Code devcontainer config
│
├── components/         # Reusable ML building blocks
│   ├── augmentation/   # Shared image augmentation and preprocessing pipelines
│   ├── dataset/        # Dataset loaders (A2D2, COCO, image-only)
│   ├── definitions/    # Config classes and hyperparameter definitions
│   ├── mmperc/         # Multi-modal perception model (backbone, encoder, decoder, losses)
│   ├── utils/          # Common utilities (calibration, BEV, logging, config)
│   └── vit/            # Vision transformer models (DINO, iJEPA, MAE)
│
├── experiments/        # Active experiments and training scripts
│   ├── image_dino/     # DINO vision transformer experiments
│   ├── image_jepa/     # iJEPA self-supervised learning
│   ├── image_mae/      # Masked autoencoder experiments
│   ├── mmperc/         # Multi-modal perception training
│   └── supervised_baselines/  # YOLO, DETR, Faster R-CNN and image classifier baselines
│
├── notes/              # Research notes, design sketches, learnings
│   ├── ssl/            # Self-supervised learning notes
│   ├── mtl/            # Multi-task learning insights
│   └── (domain-specific folders)
│
├── tools/              # Standalone CLI utilities
│   ├── gpu_monitor.py
│   ├── clean_every_n.py
│   └── (checkpoint & environment helpers)
│
└── _to_clarify/        # Legacy code pending cleanup or migration
```

Each folder is self‑contained with its own scripts, notebooks, configs, and logs.

Image-only center-crop and random-crop pipelines live in
`components.augmentation.image_transforms`; DINO, YOLO, and luminance augmentation
recipes live alongside them in `components.augmentation`. Shared Lab colorization
preprocessing is in `components.colorization.color`. The recipes retain their
experiment-specific interpolation, normalization, and target handling.

---

## 🛠️ **Getting Started**

### **Option 1: Docker Container (Recommended)**

```bash
git clone https://github.com/t-lou/mlfield
cd mlfield
bash .devcontainer/launch.sh
```

Alternatively, open with VS Code's "Dev Containers" extension for a seamless IDE experience.

**Custom base image (optional):**
If you prefer to build the CUDA base image from scratch:

```bash
bash .devcontainer/create_base_container.sh  # creates mlfield_cuda_base:latest
docker tag mlfield_cuda_base:latest tlou/mlfield_cuda_base:latest
```

### **Option 2: Local Environment**

If PyTorch and dependencies are already installed locally:

```bash
cd mlfield
source .envrc  # Load environment variables for import paths
```

### **Running Experiments**

The repository root (`.`) is the Python import root. Source `.envrc` to add it to
`PYTHONPATH`, or run commands with the repository root as the working directory.
Run project scripts as modules so package imports use that root; import failures
are intentionally left visible rather than hidden by per-script path fallbacks.

Use one of these patterns:

```bash
# From the repository root:
python3 -m experiments.image_dino.dino
```

### Supervised Baselines

`experiments/supervised_baselines` holds the supervised detectors and the image classifier that the augmentation,
distillation and teacher-student experiments are measured against. Every model has its own folder with trainer,
tests and notes:

```
experiments/supervised_baselines/
├── yolo/          # YOLOv8 with optional ViT-teacher distillation, inference, experiment reports
├── detr/          # DETR / frozen-DINO DETR, COCO evaluation, inference, speed benchmark
├── fast_rcnn/     # Faster R-CNN (ResNet-FPN): fast_rcnn_model.py (model, predict) and fast_rcnn.py (trainer)
├── classifier/    # torchvision / DeiT classifiers: classifier_model.py and classifier.py (trainer)
└── training_utils.py   # epoch_<n>.pth conventions shared by the trainers
```

`fast_rcnn` is the RPN-based successor of Fast R-CNN (Fast R-CNN proper needs external proposals). Both new trainers
save `epoch_<n>.pth`, refuse to continue in a used `--save-dir` unless `--resume` is given, and reload as teachers:

```bash
python -m experiments.supervised_baselines.fast_rcnn.fast_rcnn --data-root data/kaggle/coco/coco2017 --augment
python -m experiments.supervised_baselines.classifier.classifier --data-root data/imagenet --arch resnet50
```

```python
from experiments.supervised_baselines.fast_rcnn.fast_rcnn_model import load_fast_rcnn, predict
from experiments.supervised_baselines.classifier.classifier_model import load_classifier, preprocess

detector, _ = load_fast_rcnn("frcnn_runs/a/epoch_12.pth", "cuda")
pseudo_labels = predict(detector, images_in_0_1, score_threshold=0.7)  # [(boxes XYXY, scores, 0-based labels)]
classifier, _ = load_classifier("classifier_checkpoints/epoch_100.pth", "cuda")  # EMA weights if the run kept them
logits = classifier(preprocess(images_uint8))
```

### DETR Evaluation and Inference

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
python -m experiments.supervised_baselines.detr.detr --recipe improved --save-dir detr_corrected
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
python -m experiments.supervised_baselines.detr.detr --augment --save-dir detr_augmented
python -m experiments.supervised_baselines.detr.detr_dino --augment --save-dir detr_dino_augmented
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
python -m experiments.supervised_baselines.detr.detr_eval --checkpoint detr_checkpoints/epoch_100.pth \
    --data-root data/kaggle/coco/coco2017 --output metrics.json
python -m experiments.supervised_baselines.detr.detr_inference --checkpoint detr_checkpoints/epoch_100.pth \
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

### Semi-DETR 20% baseline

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

YOLO training validation still computes its COCO-style AP/AP50 for `v2` loss
(not official COCO crowd/area evaluation); legacy loss does not report AP.
Image inference remains available with the checkpoint's matching decoder:

```bash
python -m experiments.supervised_baselines.yolo.yolo_inference --checkpoint yolo_checkpoints/epoch_100.pth \
    -i input.jpg -o detections.png --image-size 640
```

Use `--loss-type v2` for metadata-free checkpoints trained with the v2 loss;
otherwise such old checkpoints default to the legacy decoder with a warning.

### ONNX Encoder Exports

Sonata reads its model, optimizer schedule, data, checkpoint, and export settings from
[`experiments/ssl/sonata_config.yml`](experiments/ssl/sonata_config.yml). Pass another YAML
file with `--path-config` to reload a different configuration for the run. Use `--small-gpu`
to apply the compact model profile and cap each cloud at 1024 points. Configure all other
runtime values in the YAML file.

```bash
python -m experiments.ssl.sonata --path-config experiments/ssl/sonata_config.yml
```

After training finishes, the image DINO, I-JEPA, and MAE scripts export their inference encoders to the configured
checkpoint directory (`image_dino_teacher_backbone.onnx`, `image_jepa_target_encoder.onnx`, and
`image_mae_encoder.onnx`). Install `onnx` in the active environment to enable these exports. The files accept
preprocessed NCHW images at the model's configured resolution and support a dynamic batch size.

Training saves the teacher encoder state dict, full teacher state dict, and both ONNX exports
using the configured paths. To export all four artifacts from an intermediate training
checkpoint, run the standalone exporter from the project root:

```bash
python -m experiments.ssl.export_sonata checkpoints/sonata/step_0000100.pt
```

By default, the outputs go into `checkpoints/sonata/exports`. The exporter produces
`sonata_teacher_backbone.pt` / `.onnx` (encoder only) and `sonata_full.pt` / `.onnx` (encoder
plus both prototype heads). New training checkpoints include the exact model configuration.
For older checkpoints, pass the matching YAML config with `--config`; add `--small-gpu` if that
checkpoint was trained with the compact profile. Use `--output-dir` and `--num-points` to
override the output location and fixed ONNX input point count.

Both ONNX exports accept `features`, `grid_coord`, and `batch`; the encoder returns
`encoded_features`, while the full export also returns `mask_logits` and `unmask_logits`.
Exports use a fixed point count and serialization grid; re-export if geometry, channels, or
model configuration change. PTv3 uses an ONNX-compatible neighborhood fallback during export.

### Point-JEPA and SSL comparison

Train the patch-based [Point-JEPA](https://arxiv.org/abs/2404.16432) alongside Sonata:

```bash
python -m experiments.ssl.point_jepa --config experiments/ssl/default_point_jepa.yml
python -m experiments.ssl.compare_ssl \
    --sonata-checkpoint checkpoints/sonata/step_0005000.pt \
    --point-jepa-checkpoint checkpoints/point_jepa/step_0005000.pt \
    --sonata-config experiments/ssl/sonata_config.yml \
    --data-dir /path/to/held-out-clouds --output ssl_comparison.json
```

Point-JEPA reads data paths, fields, ROI and voxelization from the Sonata YAML specified in its
config. It uses XYZ only and subsamples each voxelized scene to 1024 points by default. This is
an application of the object-centric paper architecture to scenes, not a reproduction of its
ShapeNet results or an implementation compatible with the official checkpoints. Its patch
encoder and positional embeddings are shared; the target transformer is an EMA of the context
transformer. Optimizer settings and scene preprocessing differ from the paper.

The comparison computes the same geometry targets and held-out-by-cloud ridge probes on the
same sampled input voxels. Sonata uses upcast teacher features; Point-JEPA uses context features
assigned from the nearest patch center. Models have different feature dimensions and spatial
resolutions, so probe scores are diagnostic rather than a controlled downstream benchmark.
The report does not include a random-initialization baseline. Use held-out clouds, the matching
Sonata training config, and multiple checkpoints/seeds. Resume Point-JEPA training by setting
`train.resume` to a saved `step_*.pt` file.

### Visualizing Sonata Features

Use the visualizer beside the Sonata training script to color a PCD/PLY cloud by its PTv3
features. It accepts a `.pt` checkpoint or either Sonata ONNX export; by default, feature
channels are reduced to PCA RGB colors. `--component N` displays one scalar channel instead.

```bash
python -m experiments.ssl.vis_sonata sonata_teacher_backbone.pt cloud.pcd
python -m experiments.ssl.vis_sonata sonata_teacher_backbone.onnx cloud.ply --screenshot features.png
python -m experiments.ssl.vis_sonata sonata_full.onnx cloud.pcd --output unmask_logits
```

Fixed-count ONNX exports determine their input point count automatically; dynamic-count models
require `--num-points`. Clouds are deterministically sampled or repeated to match the count.
Because the current ONNX export is traced on a synthetic cubic
grid, the visualizer maps points to that lattice in spatial Z-order. Use the `.pt` checkpoint
path when preserving metric-coordinate geometry is important. Checkpoint inference uses up to 4096
points by default (`--num-points` changes the cap); nonstandard checkpoints need their training
config via `--cfg`. Sonata training and visualization use the shared `BevParams` ROI and
anisotropic voxel size by default, filtering out-of-ROI points and aggregating each voxel.
`--grid-size` overrides this with an isotropic voxel size. Checkpoints created before this
preprocessing change may require their original geometry/configuration for faithful results.
Install `pyvista` for visualization and `onnxruntime` to run ONNX models.

---

### 📁 Dataset Configuration

**Mount local datasets into the container:**

Create `.devcontainer/local.env` with:

```
DATASET_DIR=/path/to/your/dataset
```

The compose file mounts this read-only at `/mnt/dataset`, or safely falls back to `/dev/null` if unset.

---

## 📋 Datasets & Licensing

This repository includes experiments with multiple datasets (e.g., Open Images, ImageNet, KITTI, BDD100K, A2D2). **No dataset files are included**—you must download them from official sources and comply with their respective licenses.

Dataset-specific setup instructions and notes are provided in each experiment folder.

### **Dataset Citations**

```
@InProceedings{bdd100k,
  author    = {Yu, Fisher and Chen, Haofeng and Wang, Xin and Xian, Wenqi
               and Chen, Yingying and Liu, Fangchen and Madhavan, Vashisht
               and Darrell, Trevor},
  title     = {BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning},
  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  month     = {June},
  year      = {2020}
}
```

```
@article{geyer2020a2d2,
  title   = {{A2D2}: {Audi Autonomous Driving Dataset}},
  author  = {Geyer, Jakob and Kassahun, Yohannes and Mahmudi, Mentar and
             Ricou, Xavier and Durgesh, Rupesh and Chung, Andrew S. and
             Hauswald, Lorenz and Pham, Viet Hoang and M{\"u}hlegg, Maximilian and
             Dorn, Sebastian and Fernandez, Tiffany and J{\"a}nicke, Martin and
             Mirashi, Sudesh and Savani, Chiragkumar and Sturm, Martin and
             Vorobiov, Oleksandr and Oelker, Martin and Garreis, Sebastian and
             Schuberth, Peter},
  journal = {arXiv preprint arXiv:2004.06320},
  year    = {2020}
}
```

```
@article{openimages,
  title={The Open Images Dataset V4: Unified image classification, object detection, and visual relationship detection at scale},
  author={Kuznetsova, Alina and Rom, Hassan and Alldrin, Neil and Uijlings, Jasper and Krasin, Ivan and Pont-Tuset, Jordi and Kamali, Shahab and Popov, Stefan and Malloci, Matteo and Kolesnikov, Alexander and Duerig, Tom and Ferrari, Vittorio},
  journal={International Journal of Computer Vision (IJCV)},
  year={2020}
}
```
