"""Configuration of the residual U-Net."""

from dataclasses import dataclass, field


@dataclass
class ResUNetConfig:
    base_channels: int = 64
    channel_mults: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 8])
    blocks_per_stage: int = 2
    attention_heads: int = 8
    attention_blocks: int = 2  # at the bottleneck; 0 = pure CNN
    dropout: float = 0.0
    # 2 runs the network at half resolution (input pixel-unshuffled, output upsampled):
    # roughly 4x less compute and activation memory, coarser output.
    patch_size: int = 1
    activation_checkpointing: bool = False  # less training memory, more compute
