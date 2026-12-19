"""Training entry point: python -m experiments.grey2rgb.v3.train --data /path/to/images"""

from pathlib import Path

from experiments.grey2rgb.cli import train_main

from .config import MODEL_PRESETS, ColorizationConfigV3, config_from_dict, validate
from .trainer import Trainer

DEFAULT_CONFIG = Path("experiments/grey2rgb/v3/default_grey2rgb_v3.yaml")


def main():
    train_main(
        __doc__,
        "colorization_v3_train",
        DEFAULT_CONFIG,
        ColorizationConfigV3,
        config_from_dict,
        MODEL_PRESETS,
        Trainer,
        init_from_help="warm start (weights only) from a v2, v1 or v3 checkpoint",
        validate=validate,
    )


if __name__ == "__main__":
    main()
