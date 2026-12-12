"""Configuration of the time-conditioned hybrid U-Net."""

from dataclasses import dataclass

from components.cnn.context_unet_config import ContextUNetConfig


@dataclass
class TimeUNetConfig(ContextUNetConfig):
    """Every field of ``ContextUNetConfig`` (same names, so hybrid-CNN weights are interchangeable)."""

    time_dim: int = 256  # width of the time embedding that modulates each stage
