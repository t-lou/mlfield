# Unlabeled distillation (Proteus, arXiv:2407.10366v2)

Distills a frozen **DINO / DINOv2** teacher into a smaller student using unlabeled images only.

| | Entry point | Student | Objectives |
|---|---|---|---|
| A | `distill.py` | plain ViT (DeiT-T/S/B, patch 14) | token + feature + masked-patch, as in Proteus |
| B | `distill_yolo.py` | YOLO-like CNN (N/S/M, P3/P4/P5) | per-level feature + token |

Shared code: `config.py` (configs), `data.py` (uint8 pipeline, iBOT block masking, held-out split), `common.py`
(distributed setup, LR schedule, optimizer, generic epoch loop `fit`), `fake_teacher.py` (tests).

## What Proteus does and how A maps to it

All losses act on features before any classifier head (no labels, no logits, no prototype head), the student starts from
random weights and has the teacher's patch size.

| Paper | Here (`DistillationModel`) |
|---|---|
| `L_token = ‖P_cls(student CLS) − teacher CLS‖²` | `token`: LayerNorm + Linear head on the student CLS |
| `L_feat = ‖P_feat(student last layer) − teacher last layer‖²` | `feature`: head on all student patch tokens (clean view) vs teacher patch tokens |
| `L_patch = ‖P_patch(student(masked view)) − teacher patch tokens(clean view)‖²` | `patch`: iBOT block masking, learnable mask token, loss on the masked positions |
| `L = λ_token L_token + λ_feat L_feat + λ_patch L_patch`, all λ = 1 | `token_weight`, `feature_weight`, `patch_weight` (default 1) |
| LN + Linear projector (Table 20) | `_projector` |
| DeiT recipe, Mixup off, 300 epochs, batch 1024, random init | AdamW, lr 5e-4·batch/512, wd 0.05, 5 warm-up epochs + cosine, RandAugment + RandomErasing, drop path 0.1, no Mixup |

Not specified in the paper (my choices, all configurable): mask ratio U(0.1, 0.5) with block-wise masking, patch loss on the
masked positions only (`patch_loss_on: "all"` covers every token), no normalisation of the teacher targets
(`target_norm: "layernorm"` standardises them), gradient clipping 3.0, constant-colour RandomErasing. I could not read the
authors' code (GitHub blocked automated access), so details beyond the paper text are not verified against it.

## Issues found in the first version (and fixed)

1. **Teacher got the wrong input.** The loader delivers ImageNet-normalised tensors, but the teacher was created with
   `input_norm="denormalize"`, which turns them back into [0, 1] before the official DINO/DINOv2 backbone, which expects
   normalised input. Now `input_norm="none"` (`test_teacher_tokens.py` checks the teacher sees exactly what the loader gave).
2. **Multi-GPU did not synchronise gradients.** The loop called `student.module.forward_features(...)` and
   `criterion.module(...)`, bypassing `DistributedDataParallel.forward`. Verified with two real processes
   (`python -m experiments.unlabeled_distillation.test_ddp`): weights of the two ranks drift apart (max difference
   0.0079 after 2 epochs) with that pattern, 0.0 with `common.fit`. Student, heads and loss now live in one module that DDP wraps.
   The device was also picked by the global rank instead of `LOCAL_RANK` (broke multi-node).
3. **No learning-rate schedule.** `warmup_epochs` was never used: constant lr 1e-4 at batch 32. Now per-step warm-up + cosine,
   lr scaled with the global batch, weight decay not applied to norms / biases / `pos_embed` / tokens, gradient clipping.
4. **The objective was not Proteus.** The teacher CLS token was discarded, the "global" loss compared mean-pooled patch
   tokens, there was no masked view, the projector was an MLP, and there was no held-out check. Implemented as in the table above.
5. **CNN branch:** targets were interpolated *without* anti-aliasing (16x16 → 7x7 for P5) and layer-normalised *after*
   interpolation; the "global" loss used mean patch tokens. Now: normalise at the native grid, anti-aliased resampling,
   CLS regression (`token`).
6. Smaller: a checkpoint with optimizer state was written every epoch (≈0.3 GB each for ViT-S, 100 epochs = 30 GB) →
   `last.pt` each epoch, `epoch_XXX.pt` every `save_every`; identical augmentation streams on all ranks (same seed) →
   `seed + rank`; `torch.hub` download on every rank at once → rank 0 first; `base_res` of the student was not set.

## Efficiency

* Workers return **uint8** (150 KB instead of 602 KB per 224² image); conversion and normalisation run on the GPU. Measured on
  CPU: the transform cost itself is unchanged (2.75 vs 2.77 ms/image), so the gain is queue / pinned-memory traffic and RAM, not CPU time.
  `augmentation: "deit"` (RandAugment + erasing) costs about +1.1 ms/image per worker; use `"crop"` if the loader is the bottleneck.
* The log line prints images/s and **data-wait %** (share of the step time spent blocked on the loader). If it is high, add
  workers or set `decode_min_size` (reduced-scale JPEG decoding); if it is ~0 the GPU is the limit.
* No GPU->CPU syncs in the step: the masked patch loss is a weighted sum (the old `pred[masks]` boolean indexing synchronised every
  step), normalisation constants are cached, metrics stay on the GPU until a log line. The clean and the masked student view run as one
  batch of 2B (`fuse_views`, default on; same maths, fewer kernel launches). Both are verified for equivalence in the tests, but their
  speed effect is a GPU effect that I could not measure (on CPU the step is compute-bound: 3.00 vs 2.99 s).
* The DINOv2 teacher and the DeiT student already use `scaled_dot_product_attention`, so attention is not the bottleneck.
* Fused AdamW, TF32, `cudnn.benchmark`, channels-last for the CNN, gradient accumulation (`grad_accum_steps`) with `no_sync`.
* The teacher forward dominates the cost (DINOv2-L ≈ 4x a ViT-S train step). Options that do not change the maths: larger batch
  per GPU, `patch_weight: 0` (skips the second, masked student pass), a smaller teacher.
* None of this was timed on a GPU (the development sandbox has none); check the `img/s` / `data-wait` figures on your pod.

## Config

`default_distill.yaml` (ViT) and `default_distill_yolo.yaml` (CNN) are created with all fields on the first run; `config.py` has all of them with comments.
`lr` (absolute) overrides `base_lr` (scaled by global batch / 512). The old key `global_weight` still loads as `token_weight`,
and old CNN `weights: {"global": …}` as `token`. Unknown keys raise an error.

```bash
python -m experiments.unlabeled_distillation.distill --config experiments/unlabeled_distillation/config.example.json --data /path/to/images
torchrun --nproc_per_node=N -m experiments.unlabeled_distillation.distill --config ... --data ...   # multi-GPU
python -m experiments.unlabeled_distillation.distill_yolo --config experiments/unlabeled_distillation/config_yolo.json --data ...
```

`--data` takes folders, ZIP or TAR archives. Output directory: `last.pt` (resumable, `--resume`), `epoch_XXX.pt`, `student.pt`
(plain DeiT weights / CNN backbone weights without heads, for the detector), `metrics.jsonl`, `config.yaml`, and the log file.
Checkpoints of the first version cannot be resumed by the ViT branch (different heads); the CNN branch loads their weights.

## Monitoring (no labels needed)

Each epoch logs train and **held-out** metrics (`val_images` images that are never trained on): the three losses and the cosine
similarity between projected student and teacher for CLS (`cos_cls`), patches (`cos_feat`) and masked patches (`cos_patch`).
These show whether the student tracks the teacher; they do not replace k-NN / linear-probe / dense evaluations.

## Suggested ablations (one change each, same seed and budget)

| Question | Override |
|---|---|
| Paper recipe | `config.example.json` |
| Does the masked view help? (paper Table 2: +2.6 mIoU on ADE20K for ViT-S) | `"patch_weight": 0` |
| Masked-only vs all tokens | `"patch_loss_on": "all"` |
| Target scale | `"target_norm": "layernorm"` |
| Loss shape | `"loss": "cosine"` or `"smooth_l1"` |
| Cleaner teacher tokens | `"teacher_registers": true` |
| Strong augmentation | `"augmentation": "crop"` |
| Teacher size | `"teacher_variant": "b"` / `"g"` |

## Tests

```bash
python -m pytest -q experiments/unlabeled_distillation components/distillation/test_teacher_tokens.py
```

They run on CPU with a fake teacher (including a complete 2-epoch training run with resume, and a 2-process DDP check). They
do **not** download DINOv2 or train on real data; the first real run should be a short one (a few epochs on a subset) to check
the held-out cosines rise and `data-wait` is small.

## Intended next stages

1. k-NN / linear probe of `student.pt` on a labeled set (Stage 0 before any detector work).
2. Attach the distilled backbone to a YOLO-like neck/head; frozen vs partial vs full fine-tuning.
3. Compare latency, parameter count and detector accuracy with baselines.
