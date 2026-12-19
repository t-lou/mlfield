"""Training entry point: python -m experiments.grey2rgb.v1.train --data /path/to/images"""

from pathlib import Path

from experiments.grey2rgb.cli import train_main

from .config import MODEL_PRESETS, ColorizationConfig, config_from_dict
from .trainer import Trainer

DEFAULT_CONFIG = Path("experiments/grey2rgb/default_grey2rgb.yaml")


def main():
    train_main(
        __doc__,
        "colorization_train",
        DEFAULT_CONFIG,
        ColorizationConfig,
        config_from_dict,
        MODEL_PRESETS,
        Trainer,
    )


if __name__ == "__main__":
    main()
