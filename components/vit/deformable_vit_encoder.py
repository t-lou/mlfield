"""ViT encoder with deformable self-attention on the patch grid, a drop-in for ``VitEncoder``.

``DeformableVitEncoder`` keeps the whole ``VitEncoder`` API (``forward``, ``forward_full`` with a patch keep mask,
``forward_visible``, ``forward_detr``, positional interpolation, config) and only swaps the blocks for
``DeformableVitBlock``. Dropped patches (MAE masking, JEPA context blocks, padding) stay at their grid position as
holes, see ``deformable_vit_block``. ``make_vit_encoder(config)`` builds the encoder that ``config.attention`` asks for.
"""

import torch

from components.vit.deformable_vit_block import DeformableVitBlock
from components.vit.vit_config import ViTConfig
from components.vit.vit_encoder import VitEncoder


class DeformableVitEncoder(VitEncoder):
    def __init__(self, config: ViTConfig):
        if config.attention != "deformable":
            raise ValueError(
                f"DeformableVitEncoder needs a config with attention='deformable', got {config.attention!r}"
            )
        super().__init__(config)
        depth = config.depth
        dpr = [config.drop_path_rate * i / max(depth - 1, 1) for i in range(depth)]
        self.blocks = torch.nn.ModuleList(
            [
                DeformableVitBlock(
                    dim=self.embed_dim,
                    num_heads=config.num_heads,
                    mlp_ratio=config.mlp_ratio,
                    proj_drop=config.proj_drop,
                    drop_path=dpr[i],
                    qkv_bias=config.qkv_bias,
                    norm_layer=config.norm_layer,
                    act_layer=config.act_layer,
                    num_points=config.deformable_points,
                    impl=config.deformable_impl,
                    has_cls=self.add_cls_token,
                )
                for i in range(depth)
            ]
        )
        self.blocks.apply(self._init_module)
        for block in self.blocks:  # the generic Linear init above must not touch the sampling offsets
            block.attn._reset_parameters()

    def _grid(self, imgs) -> tuple[int, int]:
        return imgs.shape[2] // self._patch_size, imgs.shape[3] // self._patch_size

    def _forward_tokens(self, imgs, patch_keep_mask=None):
        x = self._tokenize(imgs)
        grid_hw = self._grid(imgs)
        num_cls = 1 if self.add_cls_token else 0

        padding_mask = None
        has_padding = False
        grid_index = None
        if patch_keep_mask is not None:
            if patch_keep_mask.ndim != 2:
                raise ValueError("patch_keep_mask must have shape (B, num_patches)")
            if patch_keep_mask.shape[1] != x.shape[1] - num_cls:
                raise ValueError(
                    f"patch_keep_mask has {patch_keep_mask.shape[1]} patches per sample, "
                    f"but the input produces {x.shape[1] - num_cls}"
                )
            patch_keep_mask = patch_keep_mask.to(torch.bool)
            if self.add_cls_token:
                cls_keep = torch.ones((patch_keep_mask.shape[0], 1), dtype=torch.bool, device=patch_keep_mask.device)
                token_keep_mask = torch.cat([cls_keep, patch_keep_mask], dim=1)
            else:
                token_keep_mask = patch_keep_mask

            keep_counts = token_keep_mask.sum(dim=1)
            min_keep, max_keep = torch.stack([keep_counts.min(), keep_counts.max()]).tolist()
            if min_keep == token_keep_mask.shape[1]:
                padding_mask = torch.zeros_like(token_keep_mask)  # nothing dropped
            else:
                # stable: kept tokens stay in grid order and the CLS token stays at index 0
                keep_order = torch.sort(token_keep_mask.to(torch.uint8), dim=1, descending=True, stable=True)[1]
                keep_idx = keep_order[:, :max_keep]
                x = torch.gather(x, dim=1, index=keep_idx.unsqueeze(-1).expand(-1, -1, x.shape[2]))
                selected = torch.gather(token_keep_mask, dim=1, index=keep_idx)
                padding_mask = ~selected
                has_padding = min_keep != max_keep
                if has_padding:
                    x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)
                grid_index = keep_idx[:, num_cls:] - num_cls  # grid position of every patch token

        block_mask = padding_mask if has_padding else None
        for blk in self.blocks:
            x = blk(x, padding_mask=block_mask, grid_hw=grid_hw, grid_index=grid_index)
        return x, padding_mask, has_padding

    def forward_visible(self, imgs, keep_idx):
        """As ``VitEncoder.forward_visible``; the visible patches keep their grid positions for the sampling."""
        x = self._tokenize(imgs)
        if keep_idx.ndim != 2 or keep_idx.shape[0] != x.shape[0]:
            raise ValueError("keep_idx must have shape (B, K)")
        grid_index = keep_idx.long()
        idx = grid_index + (1 if self.add_cls_token else 0)
        if self.add_cls_token:
            idx = torch.cat([idx.new_zeros(idx.shape[0], 1), idx], dim=1)
        x = torch.gather(x, dim=1, index=idx.unsqueeze(-1).expand(-1, -1, x.shape[2]))
        grid_hw = self._grid(imgs)
        for blk in self.blocks:
            x = blk(x, grid_hw=grid_hw, grid_index=grid_index)
        return self.norm(x)

    def get_last_selfattention(self, imgs):
        raise NotImplementedError("Deformable attention has no attention matrix")


def make_vit_encoder(config: ViTConfig) -> VitEncoder:
    """``VitEncoder`` or, for ``config.attention == "deformable"``, ``DeformableVitEncoder``."""
    return DeformableVitEncoder(config) if config.attention == "deformable" else VitEncoder(config)
