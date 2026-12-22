# ssl: self-supervised point cloud learning (Sonata, Point-JEPA)

Sonata draft (Wu et al., CVPR 2025) on top of the pure-PyTorch Point Transformer V3 encoder
(`components/mmperc/encoder/point_transformer_v3.py`): DINO-style self-distillation with a PTv3 encoder only. Point-JEPA is a patch-based alternative on the same data pipeline.
Run everything as modules from the repository root.

| Entry point | Purpose |
| --- | --- |
| `sonata` | training (configuration in `sonata_config.yml`) |
| `export_sonata` | export encoder / full model from a checkpoint to `.pt` and ONNX |
| `vis_sonata` | color a PCD/PLY cloud by its PTv3 features |
| `point_jepa` | Point-JEPA training (`--config`, default `experiments/ssl/default_point_jepa.yml`) |
| `compare_ssl` | probe comparison of Sonata and Point-JEPA checkpoints on held-out clouds |
| `eval_sonata`, `eval_sonata_checkpoints`, `sonata_metrics`, `sonata_report` | evaluation and reports |

## Training

Sonata reads its model, optimizer schedule, data, checkpoint, and export settings from
`experiments/ssl/sonata_config.yml`. Pass another YAML
file with `--path-config` to reload a different configuration for the run. Use `--small-gpu`
to apply the compact model profile and cap each cloud at 1024 points. Configure all other
runtime values in the YAML file.

```bash
python -m experiments.ssl.sonata --path-config experiments/ssl/sonata_config.yml
```

## Exports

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

## Visualizing features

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

## Point-JEPA and SSL comparison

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

Training details (model options in `model:`, all clouds of a batch run through the transformers together):

* `normalize_scene` centers every cloud and scales it to the unit ball inside the model (the returned patch centers keep
  the input units), `normalize_patches` feeds unit-radius patch shapes plus an embedding of the patch radius, and
  `min_context_patches` makes the mask sampler redraw masks that leave too small a context. Clouds are cut to the
  smallest cloud of the batch; clouds with fewer points than one patch layout needs are skipped.
* `target_norm` selects the regression target: `layer` (default, layer norm of the EMA encoder output, as in I-JEPA),
  `global` (additionally centered over all tokens of the batch with one scale) or `dim` (per-dimension standardization).
  The last two make small token differences count more; on small synthetic scenes they made the targets hard to
  predict, so they are options and not the default.
* `train.amp` uses bfloat16 autocast on CUDA. The optimizer applies no weight decay to biases, norm scales and the mask
  token. A non-finite gradient skips the update, like in the Sonata trainer. Training prepares only the XYZ view it
  uses; equal-length target blocks share a predictor call without changing the mean-per-block objective.
* The training log prints `tgt_std` (spread of the target features over tokens), `pred_std` and `rank` (effective rank
  of the target features) next to loss, gradient norm, learning rate, EMA momentum, seconds per step and time waiting
  for data. A `tgt_std` near zero or a `rank` close to 1 means the targets collapsed. If data wait dominates, try
  adjusting `train.num_workers` or moving the dataset to faster storage; preprocessing still reads every input cloud.
* `compare_ssl --point-jepa-encoder target` probes the EMA target encoder instead of the context encoder.
* Checkpoints written before these options load with the old behavior (no normalization), so their features are
  unchanged; their optimizer state is restarted when resuming.


Tests: `python -m pytest experiments/ssl`.
