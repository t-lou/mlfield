"""Configuration of the GazeTR-Hybrid model ("Gaze Estimation using Transformer", Cheng & Lu, 2021)."""

from dataclasses import dataclass


@dataclass
class GazeTRConfig:
    image_size: int = 224  # face crop, must match SampleFormat.image_size
    grid_size: int = 25  # face grid, must match SampleFormat.grid_size
    # Paper: ResNet-18 convolutional layers -> 7x7x512 map, 1x1 conv to 32 channels, 49 tokens of dim 32,
    # a learnable extra token, learnable positions, 6 encoder layers, 8 heads, MLP hidden size 512, dropout 0.1.
    dim: int = 32
    depth: int = 6
    num_heads: int = 8
    mlp_hidden: int = 512
    dropout: float = 0.1
    pretrained: bool = True  # ImageNet weights for the ResNet-18 trunk (downloaded when training from scratch)
    # Not in the paper: it predicts gaze *angles* from a normalized face. The iTracker datasets give the gaze point
    # on the screen, which also depends on where the face is in the frame, so the face grid is added as one token.
    use_grid: bool = True
    out_dim: int = 2  # gaze x, y in cm relative to the camera
