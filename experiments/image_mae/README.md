# Image MAE

Masked Autoencoder pre-training (He et al., 2021) on the shared ViT encoder (`components/self_supervised/mae.py`, `mae_defs.py`).
Run as modules from the repository root.

| Entry point | Purpose |
| --- | --- |
| `mae` | training (`--path-config`, default `experiments/image_mae/mae_config.yaml`, written with defaults if missing; `--mini` uses CIFAR-10 and a smaller model) |
| `reconstruct` | visualize reconstructions of a checkpoint |

Model sizes follow the shared ViT variants T/S/M/B/L/XL. The encoder attention can be switched with the shared
`--encoder-attention` options (for example deformable attention). After training the encoder is exported to
`image_mae_encoder.onnx` in the checkpoint directory (needs `onnx`; NCHW input, dynamic batch size).

Results and reconstruction examples: [`result.md`](result.md). Notes on using MAE weights downstream (for example for
detection): `notes/`. Tests for the shared model code: `python -m pytest components/vit`.
