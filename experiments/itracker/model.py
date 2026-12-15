"""Model registry. Contract: common gaze batch (see components.dataset.gaze_dataset) -> gaze (B, 2) in cm."""

from components.gaze.itracker import ITracker
from torch import nn

from .config import ITrackerExperimentConfig


def build_model(cfg: ITrackerExperimentConfig) -> nn.Module:
    """The data config is the single source of truth for the crop and grid sizes."""
    cfg.model.image_size = cfg.data.image_size
    cfg.model.grid_size = cfg.data.grid_size
    return ITracker(cfg.model)
