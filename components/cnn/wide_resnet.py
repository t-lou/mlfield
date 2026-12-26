"""Pre-activation Wide ResNet for small images, as used by FixMatch (arXiv:2001.07685) on CIFAR, SVHN and STL-10.

Follows the authors' network: leaky ReLU (0.1), BatchNorm with a slow running average, and three residual groups
(four for the 96 px STL-10 network) of widths ``16 * width * 2**group``.
"""

import math

import torch.nn as nn
import torch.nn.functional as F

_SLOPE = 0.1
_BN_MOMENTUM = 0.001  # the reference's 0.999 moving average


def _norm(channels: int) -> nn.BatchNorm2d:
    return nn.BatchNorm2d(channels, momentum=_BN_MOMENTUM)


class _Block(nn.Module):
    def __init__(self, inputs: int, outputs: int, stride: int, activate_before_residual: bool):
        super().__init__()
        self.bn1 = _norm(inputs)
        self.conv1 = nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False)
        self.bn2 = _norm(outputs)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False)
        self.shortcut = nn.Conv2d(inputs, outputs, 1, stride, bias=False) if inputs != outputs or stride != 1 else None
        self.activate_before_residual = activate_before_residual

    def forward(self, x):
        # in place: the backward pass then keeps one activation per BatchNorm instead of two (a third less memory)
        out = F.leaky_relu(self.bn1(x), _SLOPE, inplace=True)
        if self.activate_before_residual:
            x = out
        residual = self.conv2(F.leaky_relu(self.bn2(self.conv1(out)), _SLOPE, inplace=True))
        return (x if self.shortcut is None else self.shortcut(x)) + residual


class WideResNet(nn.Module):
    """``depth`` = 2 * groups * blocks + groups + 1: 28 (3 groups of 4 blocks), 37 (4 groups of 4 blocks)."""

    def __init__(self, num_classes: int, width: int = 2, blocks: int = 4, groups: int = 3):
        super().__init__()
        layers = [nn.Conv2d(3, 16, 3, 1, 1, bias=False)]
        channels = 16
        for group in range(groups):
            outputs = 16 * width * 2**group
            for block in range(blocks):
                first = block == 0
                stride = 2 if first and group > 0 else 1
                layers.append(_Block(channels, outputs, stride, activate_before_residual=first and group == 0))
                channels = outputs
        self.features = nn.Sequential(*layers)
        self.norm = _norm(channels)
        self.fc = nn.Linear(channels, num_classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):  # He initialization over the outputs, as in the reference
                fan_out = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
                nn.init.normal_(module.weight, std=math.sqrt(2 / fan_out))
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        x = F.leaky_relu(self.norm(self.features(x)), _SLOPE, inplace=True)
        return self.fc(x.mean(dim=(2, 3)))


# name -> (width, blocks per group, groups)
WIDE_RESNETS = {"wrn_28_2": (2, 4, 3), "wrn_28_8": (8, 4, 3), "wrn_37_2": (2, 4, 4)}
