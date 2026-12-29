# fixmatch

FixMatch (Sohn et al., [arXiv:2001.07685](https://arxiv.org/abs/2001.07685)) for the classifiers of
[`supervised_baselines`](../supervised_baselines/README.md): a few labeled images per class, all images unlabeled.

```bash
# CIFAR-10 with 250 labels (the defaults); run from the repository root
python experiments/fixmatch/fixmatch.py --data-root data/cifar10

# CTAugment instead of RandAugment
python experiments/fixmatch/fixmatch.py --data-root data/cifar10 --strong-augment cta --output-dir runs/fixmatch_cta

# supervised baseline on the same 250 labeled images: same model, schedule and weak augmentation
python experiments/fixmatch/fixmatch.py --data-root data/cifar10 --mu 0 --output-dir runs/fixmatch_supervised

# continue an interrupted run
python experiments/fixmatch/fixmatch.py --data-root data/cifar10 --resume
```

Every field of `FixMatchTrainConfig` (`components/definitions/baseline_train_config.py`) is a flag and a key of the YAML file
given by `--path-config`, as for the supervised baselines.

## Method

Per step, `B = 64` labeled and `mu * B = 448` unlabeled images:

* `l_s`: cross-entropy of the weakly augmented labeled images.
* `l_u`: the prediction on a weak view of an unlabeled image is its hard pseudo label if its largest probability is at
  least `tau = 0.95`; it supervises the strong view of the same image. Averaged over all `mu * B` images, so it grows
  as more of them pass the threshold.
* `loss = l_s + lambda_u * l_u`, SGD (Nesterov 0.9), learning rate `0.03 cos(7 pi k / 16 K)`, `K = 2^20` steps.
* The evaluated model is the exponential moving average (0.999) of weights and BatchNorm statistics.
* Weak: flip and shift by up to 12.5 % (reflection padding). Strong: the same kind of geometry, then two operations of
  RandAugment (random magnitudes) or CTAugment (magnitude ranges learned from labeled probe images), then Cutout.

## Settings of the paper

| Dataset | `--arch` | `--weight-decay` | `--image-size` | `--num-labels` | Other |
| --- | --- | --- | --- | --- | --- |
| CIFAR-10 | `wrn_28_2` | `5e-4` | 32 | 40 / 250 / 4000 | |
| CIFAR-100 | `wrn_28_8` | `1e-3` | 32 | 400 / 2500 / 10000 | |
| SVHN | `wrn_28_2` | `5e-4` | 32 | 40 / 250 / 1000 | `--no-flip` |
| STL-10 | `wrn_37_2` | `5e-4` | 96 | 1000 | `--unlabeled-root <folder with the unlabeled images>` |

ImageNet in the paper uses other values (ResNet-50, RandAugment, `--mu 5 --threshold 0.7 --lambda-u 10`, its own
schedule); this trainer accepts them but was not written to reproduce that experiment.

Reported test error (%) on CIFAR-10 with 40 / 250 / 4000 labels: 13.8 / 5.1 / 4.3 (RandAugment),
11.4 / 5.1 / 4.3 (CTAugment). **These numbers have not been reproduced here.** `--label-seed 0..4` gives different
labeled sets; with 40 labels the result depends strongly on which images are drawn.

## Data, output, checkpoints

* `--data-root` is read by `components/dataset/classifier_dataset.py`: `train/<class>/*` and `val/` or `test/`. The
  labeled images are drawn from `train/`, the same number per class; all training images are also unlabeled data.
* Images that already have `--image-size` are decoded once into memory (`--cache-max-mb`, per split); others are
  resized and center-cropped on every access.
* Every `--eval-interval` steps (1024): EMA accuracy, appended to `metrics.jsonl` with the losses, the share of pseudo
  labels above the threshold and their accuracy (from the labels the trainer otherwise ignores). `median_top1` is the
  median of the last 20 evaluations, the figure the authors report.
* `epoch_<n>.pth` (`n` = evaluations so far; the newest `--keep-checkpoints` are kept) loads with
  `classifier_model.load_classifier`, which takes the EMA weights.
* `--resume` with RandAugment repeats an uninterrupted run exactly on CPU. With CTAugment and workers, the prefetched
  batches see the learned ranges slightly differently.

## Cost

A full run is `2^20` steps of 960 images each (64 labeled, 448 weak, 448 strong). For a quicker comparison shorten it,
e.g. `--steps 65536`; the schedule scales with `--steps`. Expect lower accuracy than the paper's. Run times on a GPU
were not measured.

* **GPU memory** grows with `(1 + 2 mu) B`: all views share one forward pass, as in the method (BatchNorm sees them
  together). For `wrn_28_2` at 32 px the activations kept for the backward pass are about 3.5 GB in float32; with the
  default bfloat16 AMP on CUDA they should be roughly half (not measured). Lowering `--batch-size` or `--mu` changes
  the method.
* **CPU**: per unlabeled sample (one weak and one strong view, 32 px) one core takes about 0.14 ms with RandAugment and
  0.2 ms with CTAugment in a `DataLoader` worker, so a step of 448 needs 60 to 90 ms of CPU time. Choose
  `--num-workers` so that the workers keep ahead of the GPU.
* **Host memory**: decoded images are stored once and shared by the labeled and unlabeled views. With many workers and
  large images, the container needs enough shared memory (`--shm-size`).
* CTAugment adds a forward pass of `B` probe images per step.

## Differences from the authors' code

* Inputs are normalized with the ImageNet statistics (`classifier_model.preprocess`, so that checkpoints work with the
  rest of the repository), not with the statistics of each dataset.
* Strong augmentation follows the paper's text: two operations, then always Cutout. Operations use PIL.
* One GPU: a single forward pass over all views, without the authors' batch interleaving (it exists for multi-GPU
  BatchNorm).
* The labeled split is drawn from `--label-seed`; it is not one of the authors' published folds.
* CTAugment's probe results are applied one step later, so that a step does not wait for the device.

Tests: `python -m pytest experiments/fixmatch`.
