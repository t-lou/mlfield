"""Configuration of the iTracker model ("Eye Tracking for Everyone", Krafka et al., CVPR 2016)."""

from dataclasses import dataclass


@dataclass
class ITrackerConfig:
    image_size: int = 224  # face and eye crops, must match SampleFormat.image_size
    grid_size: int = 25  # face grid, must match SampleFormat.grid_size
    # Widths below are from the paper (Fig. 5 caption): CONV-E1..E4 / CONV-F1..F4, FC-E1, FC-F1/F2, FC-FG1/FG2, FC1.
    conv_channels: tuple[int, int, int, int] = (96, 256, 384, 64)
    fc_eyes: int = 128
    fc_face: tuple[int, int] = (128, 64)
    fc_grid: tuple[int, int] = (256, 128)
    fc_joint: int = 128
    out_dim: int = 2  # gaze x, y in cm relative to the camera
    # Not given in the paper text (it only says "similar to AlexNet"): strides, pooling, LRN, dropout.
    use_lrn: bool = True
    dropout: float = 0.0
