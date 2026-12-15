# iTracker ("Eye Tracking for Everyone", arXiv:1606.05814v1)

Status: **structural skeleton**. Smoke-tested on synthetic data only; no real training run, no numbers,
nothing is validated against the paper.

## Setup
Run from the project root. Uses `components.dataset.gaze_dataset` (GazeCapture / MPIIGaze),
`components.gaze.itracker` (model) and the usual `components.utils`.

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
```
Sources can also be listed in YAML under `data.train_sources` / `data.val_sources`, e.g.
`{name: gazecapture, root: /data/GazeCapture, split: train, eye_scale: 1.2}`. Mixing both datasets works because
they share one sample format. First check on a new setup: overfit a few samples
(`--set train.max_steps=300 train.lr_drop_step=200 train.val_every=100 data.max_val_samples=64`).

## Paper to code
| Paper | Here |
|---|---|
| Inputs: face, left eye, right eye (224x224), 25x25 face grid | `components/dataset/gaze_dataset.py` sample format |
| Two eye streams with shared weights, one face stream, face grid MLP, joint FC | `components/gaze/itracker.py` |
| Output: gaze point in cm relative to the camera, Euclidean loss | `euclidean_loss`, `mean_error_cm` |
| SGD, lr 1e-3 dropped to 1e-4 after 75k of 150k iterations, momentum 0.9, weight decay 5e-4, batch 256 | `TrainConfig` defaults in `config.py` |
| GazeCapture train / val / test by subject | `GazeCaptureDataset(split=...)` from `info.json` |

## Open items (not implemented)
- 25-fold augmentation by shifting eyes and face (and the face grid); the dataset `transform` hook is the place.
- Dot-wise evaluation (averaging predictions per fixation dot) and the paper's per-device / orientation breakdown.
- The small real-time network on 80x80 eye crops.
- Mean-image subtraction as in the Caffe model (ImageNet statistics are used instead).
- Strides, pooling and LRN of the conv stack are assumptions (the paper only gives kernel counts and sizes).
- Cross-dataset protocol on MPIIGaze: its face box is derived from eye landmarks, see `mpiigaze_dataset.py`.
- Real GazeCapture / MPIIGaze files have not been tried; the loaders follow the published file descriptions.

## Tests
`python3 -m pytest experiments/itracker components/dataset/test_gaze_datasets.py components/gaze`
