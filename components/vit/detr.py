"""Reusable transformer architecture components for DETR experiments."""

from dataclasses import dataclass
from enum import Enum

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


class DetrVariant(Enum):
    """DETR scale variants with encoder/decoder dimensions."""

    S = (192, 3, 50, 6)
    M = (384, 6, 100, 6)
    L = (512, 9, 150, 8)
    XL = (768, 12, 300, 12)

    def __init__(self, embed_dim, num_layers, num_queries, num_heads):
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.num_queries = num_queries
        self.num_heads = num_heads


@dataclass(frozen=True)
class DetrArchConfig:
    """Architecture configuration for flexible DETR models."""

    variant: DetrVariant = DetrVariant.S
    vit_patch_size: int = 16
    vit_base_res: int = 224

    @property
    def embed_dim(self):
        return self.variant.embed_dim

    @property
    def num_layers(self):
        return self.variant.num_layers

    @property
    def num_queries(self):
        return self.variant.num_queries

    @property
    def num_heads(self):
        return self.variant.num_heads


@dataclass(frozen=True)
class DetrTrainConfig:
    """Configuration for DETR training."""

    arch: DetrArchConfig = DetrArchConfig(variant=DetrVariant.S)
    image_size: int = 640
    batch_size: int = 32
    num_classes: int = 80
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 100
    warmup_epochs: int = 5


class DetrEncoder(nn.Module):
    def __init__(self, embed_dim=384, num_layers=6, num_heads=6):
        super().__init__()
        self.gradient_checkpointing = False
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=embed_dim,
                    nhead=num_heads,
                    dim_feedforward=embed_dim * 4,
                    dropout=0.1,
                    activation="relu",
                    batch_first=True,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, x):
        for layer in self.layers:
            x = (
                checkpoint(layer, x, use_reentrant=False)
                if self.gradient_checkpointing and self.training and torch.is_grad_enabled()
                else layer(x)
            )
        return x


class DetrDecoder(nn.Module):
    def __init__(self, embed_dim=384, num_queries=100, num_layers=6, num_heads=6):
        super().__init__()
        self.gradient_checkpointing = False
        self.query_embed = nn.Embedding(num_queries, embed_dim)

        self.layers = nn.ModuleList(
            [
                nn.TransformerDecoderLayer(
                    d_model=embed_dim,
                    nhead=num_heads,
                    dim_feedforward=embed_dim * 4,
                    dropout=0.1,
                    activation="relu",
                    batch_first=True,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, memory):
        batch_size = memory.shape[0]
        queries = self.query_embed.weight.unsqueeze(0).expand(batch_size, -1, -1)

        x = queries
        for layer in self.layers:
            x = (
                checkpoint(layer, x, memory, use_reentrant=False)
                if self.gradient_checkpointing and self.training and torch.is_grad_enabled()
                else layer(x, memory)
            )
        return x


class DetrHead(nn.Module):
    def __init__(self, num_classes, embed_dim=384):
        super().__init__()
        self.class_head = nn.Linear(embed_dim, num_classes + 1)
        self.bbox_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 4),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return {
            "pred_logits": self.class_head(x),
            "pred_boxes": self.bbox_head(x),
        }
