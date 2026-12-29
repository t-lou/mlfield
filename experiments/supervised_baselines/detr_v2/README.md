# DETR V2: Deformable DETR

A rewrite from the paper (Zhu et al., ICLR 2021, [arXiv:2010.04159](https://arxiv.org/abs/2010.04159)) and its
[official code](https://github.com/fundamentalvision/Deformable-DETR), beside [`../detr`](../detr/) (unchanged).
It uses nothing from the YOLO detector. Model: [`components/detection/detr_v2.py`](../../../components/detection/detr_v2.py)
(deformable attention from `components/vit/deformable_attention.py`); [`data.py`](data.py), [`losses.py`](losses.py),
[`detr_v2.py`](detr_v2.py).

| Part | Setting |
| --- | --- |
| Backbone | ResNet-50, ImageNet weights, frozen BatchNorm, stem and layer1 frozen |
| Features | strides 8 / 16 / 32 / 64, 256 channels |
| Transformer | 6 + 6 layers, 8 heads, 4 sampling points, FFN 1024, dropout 0.1, 300 queries |
| Variants | iterative box refinement and two-stage, both on (`--no-two-stage`, `--no-box-refine`) |
| Loss | focal 2, L1 5, GIoU 2 on every decoder layer and on the encoder proposals |
| Optimizer | AdamW 2e-4; backbone, sampling offsets, reference points 2e-5; weight decay 1e-4; clip 0.1 |
| Schedule | 50 epochs, rates / 10 after 40 |
| Images | flip, random crop, short side 480..800, long side <= 1333, padded per batch |

## Usage

From the repository root. Options are the fields of `DetrV2TrainConfig` (`components/detection/detr_train_config.py`): flags,
or a YAML file via `--path-config` (default `experiments/supervised_baselines/detr_v2/default_detr_v2.yaml`, created
with the defaults if missing; flags win). `--scales` is a list and only available in the YAML file; `--tasks` is a
quoted string such as `"det seg"`.

```bash
python experiments/supervised_baselines/detr_v2/detr_v2.py \
    --data-root ./data/kaggle/coco/coco2017/ --output-dir runs/detr_v2
python experiments/supervised_baselines/detr_v2/detr_v2.py --resume runs/detr_v2/last.pth --eval-only \
    --data-root ./data/kaggle/coco/coco2017/
```

`--resume` continues up to the total `--epochs` (repeat the run's other options). `last.pth` is written after each
epoch and every `--save-interval` optimizer steps (default 1000), so an interrupted epoch continues with the batches
that are left; augmentation and dropout draw new random numbers, so it is not bit-identical to an unbroken run. `--deformable-impl torch` runs
without the hub kernel (slow). `--backbone-weights none` trains the backbone from random weights with GroupNorm.
Out of memory: `--grad-checkpoint`, then smaller `--scales` / `--max-size`.

## Multi-task (optional)

```bash
for tasks in "det" "det seg" "det pose" "det seg pose"; do
  python experiments/supervised_baselines/detr_v2/detr_v2.py --tasks "$tasks" \
      --data-root ./data/kaggle/coco/coco2017/ --output-dir "runs/detr_v2_${tasks// /_}"
done
```

Needs the dataset with `include_masks` / `include_keypoints` (added with `yolo_multitask`); `det` alone works
without it. `pose` reads `person_keypoints_*2017.json`.

| Task | Head on each decoder query | Loss (summed over layers) |
| --- | --- | --- |
| `det` | unchanged | unchanged |
| `seg` | mask embedding x stride 4 pixel map (C2 + encoder stride 8 map) | 5 BCE + 5 dice on sampled points |
| `pose` | keypoint decoder, one query per joint, persons only | 10 L1 + 4 OKS + 1 visibility |

* Mask loss: 1 point per 16 mask pixels, mostly on the uncertain boundary (PointRend, as in Mask2Former and
  RF-DETR), instead of every pixel.
* Pose head (ED-Pose arXiv:2302.01593, GroupPose arXiv:2308.07313, DETRPose arXiv:2506.13027): 4 layers of
  attention within a person, across persons, and deformable attention at each joint, refining the position.
  It runs on the 100 queries with the best person score (all 300 took several times the memory), so a matched
  person outside those gets no pose loss in that step.
  `--pose-head query` is the cheaper MLP on the detection query. Which is better here is not measured; compare
  them on COCO. The OKS loss uses the segment area, as pycocotools does.
* Not adopted: mask costs in the matching (it would make detection depend on the task set), DETRPose's keypoint
  denoising and OKS-weighted class score.
* The extra losses use the queries matched for detection; the matching itself is the same for every task set.
* For one seed, the detector starts from the same weights. Each head is gradient-clipped on its own.
* The loss weights are untuned choices (`--mask-weight`, `--keypoint-weight` scale them). "Task X hurts
  detection" may only mean its weight is too high; compare 2-3 seeds.
* Evaluation adds `segm_ap` / `segm_ap50` and `kpt_ap` / `kpt_ap50`. Masks are encoded for 100 detections per
  image, so it is much slower (`--eval-interval`).
* Start a multi-task run from scratch: a `det` checkpoint cannot be resumed with more tasks.

## Time and memory

* **Memory** is dominated by the encoder. Kept for the backward pass, one 640x832 image, bfloat16, the kernel code
  path (measured on CPU with a stand-in for the CUDA ops, so a GPU peak will differ and be higher): 1.53 GB, with
  `--grad-checkpoint` 0.54 GB. The recompute cost about 50 % more step time in a CPU run with torch sampling.
  `--deformable-impl torch` keeps more (3.2 GB instead of 2.0 GB in fp32).
* `--accumulate N` gives N times the images per optimizer step at the same memory (paper: 32 images).
* The loss moves all matching costs to the CPU in one transfer per step.
* Images stay uint8 until they are on the device: in a CPU test the augmentation took 4 ms instead of 14 ms per
  image, at a quarter of the bytes.
* Training batches hold one orientation (`--no-group-aspect` turns it off). Mixing a landscape and a portrait
  4:3 image at short side 800 pads both from 800x1066 to 1066x1066, a third more pixels.
* Every `--log-interval` batches: images/s, share of time waiting for data, peak GPU memory.

## Differences from the official code

* Batch size 2 on one GPU by default, at the paper's rates (the paper trains with 32 images per step).
* Images are grouped by orientation only, not by finer aspect-ratio bins.
* bfloat16 autocast on CUDA (`--no-amp` turns it off).
* 80 classes with contiguous ids (the official code uses the 91 COCO category ids).

## What was checked

* With identical random weights, resnet18 and 5 classes, on two padded images: outputs, loss and parameter
  gradients equal those of the official code to float precision, for the plain model, with box refinement and
  two-stage. This used the official modules with a plain-PyTorch stand-in for their CUDA sampling kernel.
  Data loading, augmentation, optimizer and the training loop are not covered by that comparison.
* Overfit on 8 synthetic images (resnet18 from random weights, 100 queries, no augmentation, 400 steps): COCO AP
  0.997 on those same images. This shows the parts train together, not how well it generalizes.
* The tests in `test_detr_v2.py`.
* Not run: COCO, a GPU, `--deformable-impl kernels`, loading the ImageNet weights.

COCO AP here is pycocotools. `yolo/yolo.py` uses `components.detection.metrics.average_precision`, so compare the two with care.
