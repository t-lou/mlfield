"""Model registry. Contract: normalized L (B, 1, H, W) -> ab / AB_SCALE (B, 2, H, W) in [-1, 1]."""

from components.cnn.res_unet import ResUNet
from torch import nn

from .config import ModelConfig


def _res_unet(cfg: ModelConfig) -> nn.Module:
    return ResUNet(cfg, in_channels=1, out_channels=2, output_activation=nn.Tanh())


MODELS = {"resunet": _res_unet}  # register future architectures here


def build_model(cfg: ModelConfig) -> nn.Module:
    return MODELS[cfg.name](cfg)
