"""GazeTR-Hybrid: ResNet-18 feature map -> transformer encoder -> gaze (Cheng & Lu, "Gaze Estimation using
Transformer", arXiv:2105.14424).

Face crop ``(B, 3, S, S)`` -> ResNet-18 trunk (stride 32) -> 1x1 conv to ``dim`` channels -> one token per spatial
position, plus a learnable extra token (and optionally one face-grid token) -> learnable positions -> encoder ->
regression from the extra token.

Differences to the paper, all deliberate and small:
- targets are the on-screen gaze point in cm of the iTracker datasets, not yaw / pitch angles;
- the face grid is an optional additional token (``use_grid``), because the screen point depends on face position;
- the encoder reuses ``VitBlock`` (pre-norm, ReLU MLP) instead of the post-norm ``nn.TransformerEncoderLayer``;
- the eye crops of the common sample format are ignored.

The model has the same call signature as ``ITracker``, so the experiment treats both alike.
"""

import torch
import torch.nn as nn
import torchvision

from components.dataset.coco_like_detection_dataset import IMAGENET_MEAN, IMAGENET_STD
from components.gaze.gazetr_config import GazeTRConfig
from components.vit.vit_block import VitBlock


def trunk_side(image_size: int) -> int:
    """Side of the ResNet-18 feature map: conv stride 2, max-pool stride 2 and three stride-2 stages."""
    side = image_size
    for _ in range(5):
        side = (side - 1) // 2 + 1
    return side


class GazeTR(nn.Module):
    def __init__(self, cfg: GazeTRConfig | None = None, init_pretrained: bool = False):
        """``init_pretrained`` loads ImageNet weights into the trunk (only wanted for a fresh training run)."""
        super().__init__()
        self.cfg = cfg = cfg or GazeTRConfig()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if init_pretrained and cfg.pretrained else None
        resnet = torchvision.models.resnet18(weights=weights)
        self.trunk = nn.Sequential(*list(resnet.children())[:-2])  # up to layer4, drops avgpool and fc
        self.reduce = nn.Conv2d(512, cfg.dim, 1)

        side = trunk_side(cfg.image_size)
        self.grid_embed = (
            nn.Sequential(nn.Linear(cfg.grid_size**2, 128), nn.GELU(), nn.Linear(128, cfg.dim))
            if cfg.use_grid
            else None
        )
        n_tokens = 1 + int(cfg.use_grid) + side * side
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_tokens, cfg.dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.blocks = nn.ModuleList(
            VitBlock(
                cfg.dim,
                cfg.num_heads,
                mlp_ratio=cfg.mlp_hidden / cfg.dim,
                attn_drop=cfg.dropout,
                proj_drop=cfg.dropout,
                qkv_bias=True,
                act_layer="ReLU",
            )
            for _ in range(cfg.depth)
        )
        self.norm = nn.LayerNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, cfg.out_dim)

        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def _prepare(self, image: torch.Tensor) -> torch.Tensor:
        if image.dtype == torch.uint8:
            image = (image.float() / 255.0 - self.mean) / self.std
        return image

    def forward(
        self,
        face: torch.Tensor,
        left_eye: torch.Tensor | None = None,
        right_eye: torch.Tensor | None = None,
        face_grid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``face`` ``(B, 3, S, S)``, ``face_grid`` ``(B, G, G)`` -> gaze ``(B, 2)``. The eyes are unused."""
        tokens = self.reduce(self.trunk(self._prepare(face))).flatten(2).transpose(1, 2)  # (B, side^2, dim)
        extra = [self.cls_token.expand(tokens.shape[0], -1, -1).to(tokens.dtype)]
        if self.grid_embed is not None:
            if face_grid is None:
                raise ValueError("use_grid=True needs face_grid")
            extra.append(self.grid_embed(face_grid.flatten(1).float()).unsqueeze(1).to(tokens.dtype))
        x = torch.cat([*extra, tokens], dim=1) + self.pos_embed.to(tokens.dtype)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x[:, 0]))

    def forward_batch(self, batch: dict) -> torch.Tensor:
        return self(batch["face"], batch["left_eye"], batch["right_eye"], batch["face_grid"])


def _smoke_test():
    model = GazeTR().eval()
    b, s, g = 2, model.cfg.image_size, model.cfg.grid_size
    out = model(torch.rand(b, 3, s, s), None, None, torch.rand(b, g, g))
    assert out.shape == (b, 2), out.shape
    print("GazeTR output", tuple(out.shape), "parameters", sum(p.numel() for p in model.parameters()))


if __name__ == "__main__":
    _smoke_test()
