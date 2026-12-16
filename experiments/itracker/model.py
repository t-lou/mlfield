"""Model registry. Contract: common gaze batch (see components.dataset.gaze_dataset) -> gaze (B, 2) in cm."""

from components.gaze.gazetr import GazeTR
from components.gaze.itracker import ITracker
from torch import nn

from .config import ARCHS, ITrackerExperimentConfig


def build_model(cfg: ITrackerExperimentConfig, init_pretrained: bool = False) -> nn.Module:
    """The data config is the single source of truth for the crop and grid sizes.

    ``init_pretrained`` (GazeTR only) loads ImageNet weights for the ResNet trunk; leave it off when the weights
    come from a checkpoint anyway.
    """
    if cfg.arch not in ARCHS:
        raise ValueError(f"Unknown arch {cfg.arch!r}; expected one of {ARCHS}")
    section = cfg.model if cfg.arch == "itracker" else cfg.gazetr
    section.image_size = cfg.data.image_size
    section.grid_size = cfg.data.grid_size
    if cfg.arch == "itracker":
        return ITracker(cfg.model)
    return GazeTR(cfg.gazetr, init_pretrained=init_pretrained)
