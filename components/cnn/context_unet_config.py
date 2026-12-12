"""Configuration of the hybrid CNN + global-context U-Net."""

from dataclasses import dataclass

from components.cnn.res_unet_config import ResUNetConfig


@dataclass
class ContextUNetConfig(ResUNetConfig):
    """Inherits every CNN field of ``ResUNetConfig`` (same names, so CNN weights are interchangeable)."""

    attention_blocks: int = 0  # unused: the bottleneck attention of the plain ResUNet is replaced by the context module
    context_depth: int = 4  # transformer blocks at the bottleneck; 0 = no global module (CNN + refine only)
    context_heads: int = 8
    context_mlp_ratio: float = 4.0
    scene_tokens: int = 16  # learned global summary tokens; 0 = no scene tokens (and no decoder fusion)
    fusion_stages: int = 2  # decoder stages (from the coarsest) that query the scene tokens
    refine_blocks: int = 2  # full-resolution residual blocks that also see the raw input (local strengthening)
    memory_efficient: bool = True  # recompute GroupNorm+SiLU in backward (same outputs/keys, fewer saved activations)
    fused_upsample: bool = True  # decoder up-convolution at low resolution (exact, same weights, less compute/memory)
    semantic_dim: int = 0  # > 0: extra 1x1 head on the context output for feature distillation (training only)
