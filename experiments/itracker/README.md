# iTracker ("Eye Tracking for Everyone", arXiv:1606.05814v1)

Status: runnable iTracker-style baseline, tested with synthetic data only. It has not been validated on the
real datasets or against the paper's accuracy; it is not an exact reproduction of the Caffe model.

## Setup
Run from the project root with Python 3.12 and PyTorch, torchvision, NumPy, Pillow and PyYAML installed.
Obtain and extract [GazeCapture](https://github.com/CSAILVision/GazeCapture) or
[MPIIGaze](https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/research/gaze-based-human-computer-interaction/appearance-based-gaze-estimation-in-the-wild)
separately, subject to their research-use licenses. No dataset or pretrained weights are included.
GazeCapture expects numbered session folders containing `frames/` and JSON metadata; the Kaggle layout with
an additional same-numbered folder inside each session is also supported. MPIIGaze expects
`Data/Original/pXX/dayXX/` with JPEGs and `annotation.txt`; the root can also be the parent of the extracted
`MPIIGaze/` folder. Incomplete sessions are skipped with a warning.

## Usage
```bash
# train on GazeCapture (train split), validate on its val split; writes default_itracker.yaml if missing
python -m experiments.itracker.train --gazecapture /data/GazeCapture --output-dir runs/itracker1

# MPIIGaze: leave-one-person-out, p00 is the validation set
python -m experiments.itracker.train --mpiigaze /data/MPIIGaze --held-out p00

# change single values / resume (config comes from the checkpoint)
python -m experiments.itracker.train --gazecapture /data/GazeCapture --set train.batch_size=64 train.max_steps=20000
python -m experiments.itracker.train --resume runs/itracker1/last.pt

# evaluate (mean Euclidean error in cm)
python -m experiments.itracker.evaluate --checkpoint runs/itracker1/best.pt --gazecapture /data/GazeCapture --split test

# export either architecture, then process a folder of photos on CPU
python -m experiments.itracker.export_onnx --checkpoint runs/itracker1/best.pt --output runs/itracker1/model.onnx
python -m experiments.itracker.visualize --onnx runs/itracker1/model.onnx --input-dir /data/photos \
    --output-dir runs/itracker1/visualizations
```
Sources can also be listed in YAML under `data.train_sources` / `data.val_sources`, e.g.
`{name: gazecapture, root: /data/GazeCapture, split: train, eye_scale: 1.2}`. First check on a new setup:
overfit a few samples, e.g. `--set data.max_train_samples=8 train.max_steps=300 train.lr_drop_step=200
train.val_every=100 data.max_val_samples=64`. Validation remains on the separate validation split, so it
need not improve when overfitting. Training and validation fail early if any configured source is empty.

## ONNX and visualization
Export requires `onnx`; visualization additionally requires `onnxruntime` and OpenCV 4 with Haar cascades
(`opencv-python-headless>=4.12,<5` or the corresponding `opencv-python` package). OpenCV 5 does not provide
the Haar cascade API. Run the commands from the project root using an environment with these dependencies.
The ONNX inputs are batched RGB uint8 face and eye crops `(B, 3, S, S)` and a float32 face grid `(B, G, G)`;
the output `gaze` is `(B, 2)` in cm. Normalization is included in the exported graph. GazeTR exports omit
unused eye inputs and, when disabled, the grid input. Image and grid sizes are saved in ONNX metadata.

The visualizer scans the input folder (not subfolders) for JPEG, PNG, BMP and WebP files. It detects the
largest frontal face and, for iTracker, both eyes with OpenCV's Haar cascades. It writes one PNG per image
named `<original filename>.png`, with crop boxes and a separate camera-relative coordinate plot (x right,
y up). The plot auto-scales and is **not** a gaze arrow or a pixel position in the photo: screen dimensions
and camera calibration are not available. Detection failures are logged and saved as annotated images;
if every image fails, the command exits with an error.

Detector boxes differ from the training datasets' annotations, so results may be inaccurate and are not
validated on real images. Use `--face-scale`, `--eye-scale` and `--square-eyes` to adjust the detected
crops for the checkpoint; these default to 1, 1 and false, respectively. Training-source preprocessing
options are not applied automatically. Mirrored images, rotated faces and occlusions may not be detected.

## Paper to code
| Paper | Here |
|---|---|
| Inputs: face, left eye, right eye (224x224), 25x25 face grid | `components/dataset/gaze_dataset.py` sample format |
| Two eye streams with shared weights, one face stream, face grid MLP, joint FC | `components/gaze/itracker.py`; grouped convolution follows the released PyTorch model |
| Output: gaze point in cm relative to the camera, Euclidean loss | `euclidean_loss`, `mean_error_cm` |
| SGD, lr 1e-3 dropped to 1e-4 after 75k of 150k iterations, momentum 0.9, weight decay 5e-4, batch 256 | `TrainConfig` defaults in `config.py` |
| GazeCapture train / val / test by subject | `GazeCaptureDataset(split=...)` from `info.json` |

## Two models: iTracker and GazeTR (transformer)
`arch` in the config (or `--arch`) selects the model; both use the same datasets, trainer, metrics and checkpoints.
```
python -m experiments.itracker.train --arch itracker --gazecapture ROOT   # SGD, paper setup  -> runs/itracker
python -m experiments.itracker.train --arch gazetr   --gazecapture ROOT   # AdamW, warmup     -> runs/gazetr
python -m experiments.itracker.compare --checkpoints runs/itracker/best.pt runs/gazetr/best.pt \
    --gazecapture ROOT --split test                                      # table + runs/compare/comparison.json
```
The two runs are independent processes (separate output dirs), so they can run side by side.
- GazeTR is the hybrid model of "Gaze Estimation using Transformer" (arXiv:2105.14424), `components/gaze/gazetr.py`:
  ResNet-18 trunk, 49 tokens of dim 32, extra token, learnable positions, 6 layers, 8 heads, MLP 512, dropout 0.1.
- Adaptations (see the module docstring): screen gaze point in cm instead of angles, face grid as one extra token
  (`gazetr.use_grid`), pre-norm `VitBlock`, eye crops unused (they are still loaded and transferred).
- `gazetr.pretrained` downloads ImageNet ResNet-18 weights when a run starts (not on resume / evaluate).
- GazeTR defaults (`default_config("gazetr")`: AdamW lr 5e-4, wd 0.05, warmup 2000, L1 loss, clip 1.0, batch 128)
  are untuned starting points. The logged train `loss` differs between the two (Euclidean vs L1); compare
  `error_cm`, and `evaluate` / `compare` always report the Euclidean loss.

## Efficiency notes
- `ChannelLRN` replaces `nn.LocalResponseNorm` (same numbers, 2-3x faster).
- The training loop reads loss / error from the device only every `log_every` steps; a non-finite loss is still
  caught before any validation or checkpoint.
- Mixed GazeCapture + MPIIGaze sources keep the threaded batch reads; validation workers persist.
- `train.channels_last` and `train.prefetch_factor` are honored.

## Limitations
- 25-fold augmentation by shifting eyes and face (and the face grid); the dataset `transform` hook is the place.
- Dot-wise evaluation (averaging predictions per fixation dot) and the paper's per-device / orientation breakdown.
- The small real-time network on 80x80 eye crops.
- Mean-image subtraction as in the Caffe model (ImageNet statistics are used instead).
- The released PyTorch network shares the final eye convolution; the released Caffe network does not. This
  implementation follows the former, and uses its floor-mode pooling. It does not import official checkpoints.
- MPIIGaze face boxes are derived from eye landmarks. Its default target conversion unfolds camera-frame
  coordinates using `hypot(y, z)` and is only an approximation: it does not use monitor calibration and is not
  guaranteed to match GazeCapture's screen-coordinate convention. Its cm error is not the standard MPIIGaze
  angular metric. Do not mix datasets or compare reported errors as equivalent without validating calibration.
- `evaluate` reuses the preprocessing options (`eye_scale`, `face_scale`, ...) of the checkpoint's training sources.
- MPIIGaze days whose eye landmarks lie outside the images are skipped with a warning (the release page calls the
  images "cropped" but gives landmarks in "whole image" coordinates; unchecked on the real data).
- Representative real GazeCapture and MPIIGaze samples have been loaded, but pairing MPIIGaze annotations with
  sorted image filenames and the approximate target conversion still need validation.

## Tests
`python3 -m pytest experiments/itracker components/dataset/test_gaze_datasets.py components/gaze`
