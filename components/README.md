# components

Reusable building blocks shared by the experiments. Nothing here has a training entry point of its own; experiments
import it (`from components.vit... import ...`), so run scripts from the repository root.

| Package | Content |
| --- | --- |
| `vit/` | ViT encoder (patch embedding, positions, blocks, optional deformable attention), DeiT recipe, MAE, DINO, I-JEPA models and configs, DETR (and the configs of its supervised trainers), teacher wrappers for distillation |
| `cnn/` | CNN blocks, YOLOv8-style detector (`yolo.py`) and its multi-task variant (`yolo_multitask.py`, config in `yolo_multitask_config.py`), U-Net variants (residual, context, time-conditioned), pre-activation Wide ResNet for small images |
| `mmperc/` | multimodal BEV perception: backbones, camera / point cloud / CAN encoders (incl. Point Transformer V3), fusion blocks, heads, losses, A2D2 pipeline |
| `semi_detr/` | EMA teacher, pseudo-label matching, consistency and export for semi-supervised DETR |
| `efficient_teacher/` | pseudo-label assignment, losses and augmentation for Efficient Teacher (YOLO and two-stage Faster R-CNN) |
| `gaze/` | iTracker and GazeTR gaze-estimation models |
| `generative/` | flow matching |
| `colorization/` | Lab color-space preprocessing and color bins for colorization |
| `llm/` | local models via llama.cpp: hardware detection, model catalogs, in-process and `llama-server` backends, code / JSON extraction |
| `geometry/` | triangle meshes, parametric shapes, boolean cuts, checks, procedural materials, software renderer, PLY / OBJ, Blender export |
| `augmentation/` | image, DINO, YOLO, DETR, luminance and FixMatch (RandAugment, CTAugment, Cutout) augmentation recipes (they keep experiment-specific interpolation, normalization and target handling) |
| `dataset/` | loaders: A2D2 (labeled / unlabeled), COCO-style detection (optional masks and person keypoints), classification folders (CIFAR / ImageNet layouts) with the labeled / unlabeled views of FixMatch, image-only, point clouds, MPIIGaze, GazeCapture, cached image batches |
| `definitions/` | config dataclasses (`TrainConfig`, BEV and mmperc parameters) |
| `utils/` | config / YAML loading (`load_yaml` writes a missing file with defaults), checkpoint IO, device selection, logging, calibration and BEV helpers, ONNX export, metrics |

Conventions: configuration is a dataclass loaded with `components.utils.config.load_yaml`; checkpoints are written with
the helpers in `utils/checkpoint_io.py`; the model sizes of the self-supervised ViTs are the shared variants T/S/M/B/L/XL.

Tests sit next to the code: `python -m pytest components`.
