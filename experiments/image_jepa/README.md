# Image I-JEPA

I-JEPA self-supervised pre-training: a predictor regresses the latent representations of masked target blocks from a
context block, with an EMA target encoder (`components/self_supervised/i_jepa.py`, `i_jepa_defs.py`, `i_jepa_masks.py`).
Run as modules from the repository root.

| Entry point | Purpose |
| --- | --- |
| `i_jepa` | training (`--path-config`, default `experiments/image_jepa/i_jepa_config.yaml`, written with defaults if missing; `--ema-momentum`, `--start-epoch`, `--disable-amp`) |
| `try_encoder` | small check that builds the encoder and runs a forward pass |

The model sizes follow the shared ViT variants T/S/M/B/L/XL. After training the target encoder is exported to
`image_jepa_target_encoder.onnx` in the checkpoint directory (needs `onnx`; NCHW input, dynamic batch size).
JEPA has no pixel output, so monitor latent-space metrics instead; see `notes/visualization.md`.
Tests for the shared model code: `python -m pytest components/vit`.
