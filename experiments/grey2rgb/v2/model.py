"""Model registry. Contract is identical to v1: normalized L (B, 1, H, W) -> ab / AB_SCALE (B, 2, H, W) in [-1, 1].

``model(x, return_aux=True)`` is a v2 extension (ctxunet only) used for feature distillation.
"""

from components.cnn.context_unet import ContextUNet
from components.cnn.res_unet import ResUNet
from torch import nn

from .config import ModelConfig


def _context_unet(cfg: ModelConfig, out_channels: int = 2) -> nn.Module:
    return ContextUNet(cfg, in_channels=1, out_channels=out_channels, output_activation=nn.Tanh())


def _res_unet(cfg: ModelConfig, out_channels: int = 2) -> nn.Module:
    """The v1 architecture. Same ``ModelConfig`` object: context-only fields are ignored."""
    return ResUNet(cfg, in_channels=1, out_channels=out_channels, output_activation=nn.Tanh())


MODELS = {"ctxunet": _context_unet, "resunet": _res_unet}  # register future architectures here


def build_model(cfg: ModelConfig, out_channels: int = 2) -> nn.Module:
    """``out_channels=1`` builds the masked-luminance pretraining variant (same body, one-channel head)."""
    return MODELS[cfg.name](cfg, out_channels)
