# Image DINO Experiment

DINOv1 on the shared ViT encoder (`components/vit`): trainer, official-model comparison, attention-entropy analysis
and visualization. Run as modules from the repository root.

| Entry point | Purpose |
| --- | --- |
| `dino` | training (`--path-config`, default `experiments/image_dino/dino_config.yaml`; written with defaults if missing) |
| `compare_with_official` | compare a checkpoint with official DINOv1 (see below) |
| `compare_epoch_resolution`, `attention_entropy` | analysis of checkpoints across epochs / resolutions and of attention entropy |
| `try_encoder`, `try_load`, `try_transforms` | small interactive checks |

After training the teacher backbone is exported to `image_dino_teacher_backbone.onnx` in the checkpoint directory
(needs `onnx`; NCHW input at the configured resolution, dynamic batch size). Notes: `notes/`, results: `reports/`.
Tests: `python -m pytest experiments/image_dino`.

## 🧠 Introduction
This experiment implements **DINOv1 (self‑distillation with no labels)** from scratch to explore how self‑supervised vision transformers learn visual features.
The goal is to understand the internal mechanisms of **feature emergence** and **representation learning** through self‑distillation, and to evaluate how different datasets influence the learned embeddings.

The visualization examples illustrate how the model interprets diverse scenes — from structured environments to natural and human‑made objects — and how feature maps evolve during training.

| Dataset | License | Use | Source |
| --- | --- | --- | --- |
| **Open Images Dataset** | Apache 2.0 | Used for visualization examples (e.g., parking lot, lanterns, food, soldier) | Open Images [(storage.googleapis.com in Bing)](https://www.bing.com/search?q="https%3A%2F%2Fstorage.googleapis.com%2Fopenimages%2Fweb%2Findex.html") |
| **Kaggle COCO Variant** | CC BY‑SA 4.0 | Used for additional training and evaluation | [Kaggle COCO](https://creativecommons.org/licenses/by-sa/4.0/) |
| **ImageNet‑256 (Kaggle)** | CC0 1.0 | Used for main training and feature extraction | ImageNet‑256 [(kaggle.com in Bing)](https://www.bing.com/search?q="https%3A%2F%2Fwww.kaggle.com%2Fdatasets%2Fdimensi0n%2Fimagenet-256") |

No dataset files are included in this repository.
Users must download datasets from their official sources and comply with their respective licenses.

---

## ⚖️ Copyright and License Statement

All **images** used for visualization are sourced from datasets with explicit redistribution rights:
- Open Images (Apache 2.0)
- Kaggle COCO (CC BY‑SA 4.0)
- ImageNet‑256 (CC0 1.0)

No copyrighted is used or redistributed.

## Comparing with official DINOv1

From the project root:

```bash
python -m experiments.image_dino.compare_with_official \
  --path-config path/to/training_config.yaml \
  --checkpoint path/to/epoch_099.pth \
  --images path/to/image.jpg \
  --official-model dino_vits16 \
  --output comparison.json
```

The config default is `./experiments/image_dino/dino_config.yaml`, as in training.
The checkpoint must be a `DINOSession.save` checkpoint; the teacher is used by
default (`--part-name student` selects the student). Config and architecture must
match the checkpoint. Final normalized **backbone features**, not projection-head
logits, are compared. Official choices are ViT-S/8, S/16, B/8 and B/16; the in-house
embedding dimension need not match.

`--images` accepts multiple files or recursive folders. Both models receive the
same deterministic resize-short-side / center crop. The in-house model receives
`[0,1]` RGB, matching this repository's training transforms; official DINO receives
ImageNet-normalized RGB. `--image-size` defaults to 224 and must be divisible by
both patch sizes. Different patch sizes are aligned by averaging finer-grid tokens
over the same coarser-grid regions. At most `--max-patches 256` matching patches
are deterministically sampled per image. All CLS embeddings are compared across
images. A single image therefore has patch metrics but no meaningful CLS
similarity score.

The JSON report contains:

- **Linear CKA** (0–1): agreement between centered sample Gram matrices. Invariant
  to dimension permutations, sign flips, orthogonal rotations, translation and
  global scaling; not invariant to arbitrary invertible transforms.
- **Cosine RSA Spearman** (-1–1): correlation between the rankings of within-model
  pairwise cosine similarities, not cosine between unrelated feature coordinates.
- **Neighbor overlap** (0–1): fraction of shared nearest neighbors in the two
  feature spaces, with self excluded and effective k reported.
- **Feature health**: relative spread, mean pairwise cosine and effective rank.
  Constant features yield unavailable similarity scores, not a perfect match.

Higher agreement does **not** establish semantic usefulness. Biased CKA can be
misleading with few samples and wide embeddings, and patch agreement may simply
reflect positional structure. Effective rank cannot exceed `min(samples-1, dim)`.
Use many varied, representative images; default `--max-images 256` bounds the
quadratic comparisons and errors rather than silently truncating larger datasets.
These scores compare training outcomes, not numerical implementation equivalence:
the official model uses learned positional embeddings, while the in-house encoder
uses fixed sinusoidal embeddings; training data and optimization also differ.

For a label-based usefulness check, supply class-organized images:

```bash
python -m experiments.image_dino.compare_with_official \
  --path-config training.yaml --checkpoint epoch_099.pth \
  --images evaluation_images --class-root evaluation_images --knn 1 \
  --features cls_features.npz --output comparison.json
```

Images must lie under `evaluation_images/<class>/...`, with at least two classes
and two images per class. A seeded stratified 80/20 reference/query split (at least
one image on each side per class) is shared by both models. Unweighted cosine kNN
reports accuracy, balanced accuracy and a majority baseline; vote ties select the
alphabetically first class. Keep duplicate images, related scenes and training
images out of the evaluation set yourself. This small frozen-feature evaluation is
not a standard ImageNet benchmark or a trained linear probe. Optional `.npz`
output stores paired CLS arrays and corresponding paths.

The official source is [facebookresearch/dino](https://github.com/facebookresearch/dino),
whose source files carry the Apache-2.0 license. By default Torch Hub downloads and
executes `facebookresearch/dino:main` and downloads the published pretrained
backbone weights. Use only a trusted repository; `--official-repo
facebookresearch/dino:<commit>` can pin the source revision. For offline use:

```bash
python -m experiments.image_dino.compare_with_official \
  --path-config training.yaml --checkpoint epoch_099.pth --images evaluation_images \
  --official-repo /path/to/official/dino --official-weights /path/to/backbone.pth
```

Local official weights must be the raw backbone state dict matching the selected
Hub model, not an entire training checkpoint. They are loaded strictly; there is
no random-weight fallback. Feature extraction is local; no images or checkpoints
are uploaded.
