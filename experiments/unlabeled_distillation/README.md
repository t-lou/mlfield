# Unlabeled DINOv2 Distillation

This experiment distills a frozen DINO or DINOv2 Vision Transformer teacher into smaller image encoders using
unlabeled images. It contains two independent research branches for comparison.

## Experiments

### A: ViT student

Distills the teacher into a DeiT-S, DeiT-Tiny, or DeiT-Base style plain ViT encoder.

- Entry point: `distill.py`
- Example config: `config.example.json`
- Test: `test_distill.py`
- Matches CLS-free patch tokens with teacher spatial features.
- Adds a global embedding cosine objective.
- Produces a plain ViT checkpoint that can later be attached to a YOLO-like neck and head.

Run:

```bash
/Users/tlou/.venv314/bin/python -m experiments.unlabeled_distillation.distill \
  --config experiments/unlabeled_distillation/config.example.json \
  --data /path/to/images
```

The command accepts folders, ZIP archives, and TAR archives as image sources.

### B: YOLO-like CNN student

Distills the same teacher into a separate CNN backbone that exposes P3, P4, and P5 feature maps.

- Entry point: `distill_yolo.py`
- Example config: `config_yolo.json`
- Test: `test_distill_yolo.py`
- Supports N, S, and M-sized YOLO-like variants.
- Matches each student feature level to the teacher map after native-grid resampling.
- Adds a global feature cosine objective.
- Produces a CNN backbone checkpoint for later detector integration.

Run:

```bash
/Users/tlou/.venv314/bin/python -m experiments.unlabeled_distillation.distill_yolo \
  --config experiments/unlabeled_distillation/config_yolo.json \
  --data /path/to/images
```

## Configuration

Both branches support:

- `dino-v1` or `dino-v2` frozen teachers
- Teacher variant and input resolution
- Student size and image resolution
- Batch size and worker count
- Epoch count and optimizer settings
- BF16, FP16, or disabled AMP
- Output directory
- Checkpoint resume

Experiment B also supports P3/P4/P5 and global loss weights through the `weights` config field.

## Shared Dataset and Teacher

Both entry points use `components.dataset.image_only_dataset.ImageOnlyDataset`, so no detection or classification
labels are required. Official DINO/DINOv2 teachers are loaded through `components.vit.teacher_models`.

Teacher extraction returns spatial feature maps. The teacher remains frozen and in evaluation mode during training.

## Distributed Training

Set the standard PyTorch distributed environment variables and launch with `torchrun`:

```bash
/Users/tlou/.venv314/bin/python -m torch.distributed.run --nproc_per_node=4 \
  -m experiments.unlabeled_distillation.distill \
  --config experiments/unlabeled_distillation/config.example.json \
  --data /path/to/images
```

For Experiment B, replace `distill` with `distill_yolo`.

## Resume

Resume either experiment with:

```bash
--resume /path/to/epoch_000.pt
```

Checkpoints contain the student or backbone weights, optimizer state, AMP scaler state, epoch number, and serialized
configuration.

## Validation

Run both test suites:

```bash
/Users/tlou/.venv314/bin/python -m pytest -q \
  experiments/unlabeled_distillation/test_distill.py \
  experiments/unlabeled_distillation/test_distill_yolo.py
```

## Intended Next Stages

1. Measure cosine and MSE alignment on a held-out unlabeled validation set.
2. Evaluate k-NN and linear-probe representation quality.
3. Attach the distilled backbone to a YOLO-like neck/head.
4. Compare frozen-backbone detection with partial and full fine-tuning.
5. Compare student latency, parameter count, and detector accuracy against baselines.

The existing `experiments/image_mae/yolo.py` is not modified or imported by these distillation-pretraining entry points.
