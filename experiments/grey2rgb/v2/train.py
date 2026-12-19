"""Training entry point: python -m experiments.grey2rgb.v2.train --data /path/to/images"""

from pathlib import Path

from experiments.grey2rgb.cli import train_main

from .config import MODEL_PRESETS, ColorizationConfigV2, config_from_dict
from .trainer import Trainer

DEFAULT_CONFIG = Path("experiments/grey2rgb/v2/default_grey2rgb_v2.yaml")


def main():
    train_main(
        __doc__,
        "colorization_v2_train",
        DEFAULT_CONFIG,
        ColorizationConfigV2,
        config_from_dict,
        MODEL_PRESETS,
        Trainer,
        init_from_help="warm start (weights only) from a v1 checkpoint or a v2 pretrain checkpoint",
    )


if __name__ == "__main__":
    main()
