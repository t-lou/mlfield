"""iTracker: face, both eyes and a face grid to an on-screen gaze point.

Layer widths follow the paper ("Eye Tracking for Everyone", CVPR 2016, Fig. 5): the eye and face streams
use CONV 11x11x96, 5x5x256, 3x3x384, 1x1x64; FC-E1 128, FC-F1 128, FC-F2 64, FC-FG1 256, FC-FG2 128,
FC1 128 and FC2 2. Strides, pooling and grouped convolutions follow the authors' PyTorch implementation,
which gives a 12x12 feature map for 224x224 inputs. Both eyes share the entire eye stream, as in that
implementation; the original Caffe model has separate final eye convolutions.

Inputs use the common sample format of ``components.dataset.gaze_dataset``. uint8 images are scaled to
[0, 1] and ImageNet-normalized inside the model; float images are assumed to be normalized already.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from components.dataset.coco_like_detection_dataset import IMAGENET_MEAN, IMAGENET_STD
from components.gaze.itracker_config import ITrackerConfig


class ChannelLRN(nn.Module):
    """Cross-channel local response normalization, numerically equal to ``nn.LocalResponseNorm``.

    The channel window sum is one 1x1 convolution with a banded 0/1 matrix instead of pad + 3D average pooling,
    which is 2-3x faster for the 96 and 256 channel layers of iTracker. No parameters, nothing in checkpoints.
    """

    def __init__(self, channels: int, size: int = 5, alpha: float = 1e-4, beta: float = 0.75, k: float = 1.0):
        super().__init__()
        self.alpha, self.beta, self.k = alpha / size, beta, k
        index = torch.arange(channels)
        band = ((index[:, None] - index[None, :]).abs() <= size // 2).float()
        self.register_buffer("band", band.view(channels, channels, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = F.conv2d(x.float().square(), self.band).mul_(self.alpha).add_(self.k).pow_(-self.beta)
        return x * scale.to(x.dtype)


def feature_map_size(image_size: int) -> int:
    """Side of the square feature map after the conv/pool stack of ``ImageStream``."""
    size = (image_size - 11) // 4 + 1  # conv 11x11, stride 4
    size = (size - 3) // 2 + 1  # pool 3x3, stride 2
    size = (size - 3) // 2 + 1  # conv 5x5 (padded, size kept), then pool 3x3, stride 2
    if size < 1:
        raise ValueError(f"image_size {image_size} is too small for the iTracker conv stack")
    return size


class ImageStream(nn.Module):
    """CONV-E1..E4 / CONV-F1..F4: the same conv stack is used for the eyes and the face."""

    def __init__(self, cfg: ITrackerConfig):
        super().__init__()
        c1, c2, c3, c4 = cfg.conv_channels

        def lrn(channels: int) -> nn.Module:
            return ChannelLRN(channels) if cfg.use_lrn else nn.Identity()

        self.net = nn.Sequential(
            nn.Conv2d(3, c1, 11, stride=4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2),
            lrn(c1),
            nn.Conv2d(c1, c2, 5, padding=2, groups=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2),
            lrn(c2),
            nn.Conv2d(c2, c3, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c3, c4, 1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).flatten(1)


def _mlp(sizes: list[int], dropout: float) -> nn.Sequential:
    """Linear + ReLU blocks (the ReLU is kept after the last layer, as in the FC-E/F/FG branches)."""
    layers: list[nn.Module] = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Dropout(dropout), nn.Linear(n_in, n_out), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


class ITracker(nn.Module):
    def __init__(self, cfg: ITrackerConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or ITrackerConfig()
        side = feature_map_size(cfg.image_size)
        features = cfg.conv_channels[-1] * side * side

        self.eye_stream = ImageStream(cfg)  # shared by both eyes
        self.face_stream = ImageStream(cfg)
        self.eye_fc = _mlp([2 * features, cfg.fc_eyes], cfg.dropout)
        self.face_fc = _mlp([features, *cfg.fc_face], cfg.dropout)
        self.grid_fc = _mlp([cfg.grid_size**2, *cfg.fc_grid], cfg.dropout)
        joint = cfg.fc_eyes + cfg.fc_face[-1] + cfg.fc_grid[-1]
        self.head = nn.Sequential(
            nn.Linear(joint, cfg.fc_joint), nn.ReLU(inplace=True), nn.Linear(cfg.fc_joint, cfg.out_dim)
        )

        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def _prepare(self, image: torch.Tensor) -> torch.Tensor:
        if image.dtype == torch.uint8:
            image = (image.float() / 255.0 - self.mean) / self.std
        return image

    def forward(
        self, face: torch.Tensor, left_eye: torch.Tensor, right_eye: torch.Tensor, face_grid: torch.Tensor
    ) -> torch.Tensor:
        """``face`` / eyes ``(B, 3, S, S)``, ``face_grid`` ``(B, G, G)`` -> gaze ``(B, 2)``."""
        batch = face.shape[0]
        eyes = self.eye_stream(self._prepare(torch.cat([left_eye, right_eye])))  # one pass for both eyes
        eyes = self.eye_fc(torch.cat(eyes.split(batch), dim=1))
        face_features = self.face_fc(self.face_stream(self._prepare(face)))
        grid = self.grid_fc(face_grid.flatten(1).float())
        return self.head(torch.cat([eyes, face_features, grid], dim=1))

    def forward_batch(self, batch: dict) -> torch.Tensor:
        """Run on a collated batch of the common gaze sample format."""
        return self(batch["face"], batch["left_eye"], batch["right_eye"], batch["face_grid"])


def euclidean_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Euclidean loss of the paper (Caffe style, 1/2 of the mean squared distance)."""
    return 0.5 * (pred - target).square().sum(dim=-1).mean()


def mean_error_cm(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean Euclidean distance between predicted and true gaze point, in cm."""
    return (pred - target).norm(dim=-1).mean()


def _smoke_test():
    model = ITracker().eval()
    b, s, g = 2, model.cfg.image_size, model.cfg.grid_size
    out = model(torch.rand(b, 3, s, s), torch.rand(b, 3, s, s), torch.rand(b, 3, s, s), torch.rand(b, g, g))
    assert out.shape == (b, 2), out.shape
    print("ITracker output", tuple(out.shape), "parameters", sum(p.numel() for p in model.parameters()))


if __name__ == "__main__":
    _smoke_test()
