# **mlfield**

My private playground and notes collection for ML: self-supervised learning, vision transformers, detection,
multimodal perception, point clouds and a few learning projects, in one repository.

---

## Overview

- **Modular**: reusable building blocks in `components/`, one folder per question in `experiments/`.
- **Reproducible environment**: Docker / VS Code devcontainer setup in `.devcontainer/`.
- **Documented**: every experiment folder has its own `README.md` with entry points, commands and status; research notes
  live in `notes/`.
- **Honest status**: most experiments are tested on CPU with small or synthetic data. Each README says what has and has
  not been validated.

---

## Repository structure

```
mlfield/
├── components/     # reusable building blocks (see components/README.md)
├── experiments/    # one folder per experiment, runnable as modules
├── notes/          # research notes and design sketches
├── tools/          # standalone helper scripts
├── _to_clarify/    # code whose place is not decided yet
└── .devcontainer/  # Docker setup and devcontainer configuration
```

### Experiments

| Area | Experiment | Content |
| --- | --- | --- |
| Self-supervised vision | [`image_dino`](experiments/image_dino/README.md) | DINO on the shared ViT, comparison with official DINOv1, attention analysis |
| | [`image_mae`](experiments/image_mae/README.md) | masked autoencoder pre-training and reconstructions |
| | [`image_jepa`](experiments/image_jepa/README.md) | I-JEPA pre-training |
| | [`unlabeled_distillation`](experiments/unlabeled_distillation/README.md) | Proteus-style distillation of DINO / DINOv2 into ViT and YOLO students |
| Supervised baselines | [`supervised_baselines`](experiments/supervised_baselines/README.md) | YOLO, DETR, Faster R-CNN and image classifiers (transformer and CNN at equal capacity) |
| Semi-supervised classification | [`fixmatch`](experiments/fixmatch/README.md) | FixMatch with RandAugment or CTAugment, on the supervised classifier's data and checkpoints |
| Semi-supervised detection | [`semi_detr`](experiments/semi_detr/README.md) | EMA teacher and pseudo labels for DETR, supervised 20 % baseline |
| | [`mixed_pl`](experiments/mixed_pl/README.md) | mixed pseudo labels (MixPL) |
| | [`efficient_teacher`](experiments/efficient_teacher/README.md) | Efficient Teacher with Faster R-CNN or YOLOv8 |
| Perception | [`mmperc`](experiments/mmperc/README.md) | multimodal BEV perception (camera + LiDAR) on A2D2 |
| | [`itracker`](experiments/itracker/README.md) | gaze estimation, iTracker baseline (MPIIGaze, GazeCapture), ONNX export and photo visualization |
| Point clouds | [`ssl`](experiments/ssl/README.md) | Sonata and Point-JEPA self-supervised learning on Point Transformer V3, comparison, ONNX export, feature visualization |
| Generative | [`grey2rgb`](experiments/grey2rgb/README.md) | grayscale-to-color reconstruction, versions v1 (CNN), v2 (hybrid), v3 (flow matching) |
| Local LLM | [`scene_generation`](experiments/scene_generation/README.md) | text to editable 3D scene (PLY, OBJ, `.blend`) with a small llama.cpp model; not yet run with a real model |
| | [`coder`](experiments/coder/README.md) | coding agent: requirements in, a module with verified tests out |
| | [`coder_v2`](experiments/coder_v2/README.md) | second coding agent for small local models; only test or command results can mark a run successful |
| Learning projects | [`gpt`](experiments/gpt/README.md) | BERT from scratch in plain PyTorch |

Shared components, tools and notes: [`components/`](components/README.md), [`tools/`](tools/README.md),
[`notes/`](notes/README.md). Undecided code (quantization notes and more):
[`_to_clarify/`](_to_clarify/README.md).

---

## Getting started

### Option 1: Docker container (recommended)

```bash
git clone https://github.com/t-lou/mlfield
cd mlfield
bash .devcontainer/launch.sh
```

Alternatively, open the folder with VS Code's "Dev Containers" extension. Details, macOS notes and a custom CUDA base
image are described in [`.devcontainer/README.md`](.devcontainer/README.md).

### Option 2: local environment

With PyTorch and the dependencies of the experiment you want to run installed:

```bash
cd mlfield
export PYTHONPATH="$PWD"
```

### Running experiments

The repository root is the Python import root. Run project scripts as modules from the repository root so package
imports resolve there; import failures are intentionally left visible rather than hidden by per-script path fallbacks.

```bash
python -m experiments.image_dino.dino --path-config experiments/image_dino/dino_config.yaml
python -m experiments.ssl.sonata --path-config experiments/ssl/sonata_config.yml
```

Some scripts (`fixmatch`, `semi_detr`, `mixed_pl`, `efficient_teacher`, `supervised_baselines/*`) are started as files, for example
`python experiments/semi_detr/train.py ...`; each experiment README shows the exact command; the classifier, for example, is
`python experiments/supervised_baselines/classifier/classifier.py --data-root data/cifar10 --arch deit_tiny`. Configurations are YAML
files loaded into dataclasses; a missing file is written with the defaults on first use.

### Tests

Tests sit next to the code and run on CPU:

```bash
python -m pytest components experiments/<experiment>
```

### Dataset configuration

To mount a local dataset into the container, create `.devcontainer/local.env` with:

```
DATASET_DIR=/path/to/your/dataset
```

The compose file mounts it read-only at `/mnt/dataset`, or falls back to `/dev/null` if unset.

---

## Datasets & licensing

This repository includes experiments with multiple datasets (for example COCO, ImageNet, CIFAR, Open Images, KITTI,
BDD100K, A2D2, MPIIGaze, GazeCapture). **No dataset files are included**: download them from the official sources and
comply with their licenses. Dataset-specific setup is described in each experiment folder.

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
