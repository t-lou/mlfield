from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from components.self_supervised.dino_inf import preprocess_image


def _reshape_token_vector_to_grid(vec: torch.Tensor) -> torch.Tensor | None:
    """Reshape [num_tokens] to [h, w] if token count is a square."""
    n = vec.numel()
    side = int(n**0.5)
    if side * side != n:
        return None
    return vec.reshape(side, side)


def _grid_to_heatmap(grid: torch.Tensor, out_h: int, out_w: int) -> np.ndarray:
    """Upsample a [gh, gw] grid to [out_h, out_w] and normalize it to [0, 1]."""
    grid = grid.unsqueeze(0).unsqueeze(0)  # [1, 1, gh, gw]
    g = F.interpolate(grid, size=(out_h, out_w), mode="bilinear", align_corners=False)[0, 0]
    g = (g - g.min()) / (g.max() - g.min() + 1e-8)
    return g.numpy()


def _cls_attention_grid(attn_tensor: torch.Tensor) -> torch.Tensor | None:
    """CLS-to-patch attention as a square grid, for attention of shape [B, H, N, N] or [B, N, N]."""
    a = attn_tensor.detach().float().cpu()
    if a.ndim == 4:
        cls_to_all = a[0, :, 0, :].mean(dim=0)  # average the heads
    elif a.ndim == 3:
        cls_to_all = a[0, 0, :]
    else:
        return None
    if cls_to_all.numel() <= 1:
        return None
    return _reshape_token_vector_to_grid(cls_to_all[1:])  # drop CLS->CLS


def _token_energy_grid(token_tensor: torch.Tensor) -> torch.Tensor | None:
    """Token norms as a square grid, for tokens of shape [B, N, C], optionally with CLS token."""
    t = token_tensor.detach().float().cpu()
    if t.ndim != 3:
        return None
    tokens = t[0]  # [N, C]
    if tokens.shape[0] > 1:
        no_cls = tokens[1:]
        side = int(no_cls.shape[0] ** 0.5)
        if side * side == no_cls.shape[0]:
            tokens = no_cls
    return _reshape_token_vector_to_grid(tokens.norm(dim=-1))


def extract_maps_from_activations(
    attn_tensor: torch.Tensor | None,
    token_tensor: torch.Tensor | None,
    out_h: int,
    out_w: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Build attention and token-energy heatmaps from captured tensors."""
    attn_grid = None if attn_tensor is None else _cls_attention_grid(attn_tensor)
    token_grid = None if token_tensor is None else _token_energy_grid(token_tensor)
    attn_map = None if attn_grid is None else _grid_to_heatmap(attn_grid, out_h, out_w)
    token_map = None if token_grid is None else _grid_to_heatmap(token_grid, out_h, out_w)
    return attn_map, token_map


class ActivationCatcher:
    """Capture one representative attention tensor and one token tensor per forward pass.

    Legacy forward-hook helper, no longer used by ``get_features`` (the fused-SDPA ViT never calls an
    attention module, so hooks cannot see the attention matrix); kept for backward compatibility.
    """

    def __init__(self):
        self.last_attn: torch.Tensor | None = None
        self.last_tokens: torch.Tensor | None = None

    def make_hook(self, module_name: str):
        def _hook(_module, _inputs, output):
            out = output[0] if isinstance(output, (tuple, list)) else output
            if not torch.is_tensor(out):
                return

            # Attention-like tensors usually 3D/4D and module names include "attn".
            if "attn" in module_name.lower() and out.ndim in (3, 4):
                self.last_attn = out

            # Token tensors are typically [B, N, C]. Keep last seen.
            if out.ndim == 3:
                self.last_tokens = out

        return _hook


def _find_vit(encoder: torch.nn.Module) -> torch.nn.Module:
    """Return the VitEncoder of a DINOModel, a ViTBackbone or a bare VitEncoder."""
    if hasattr(encoder, "backbone"):
        encoder = encoder.backbone
    return encoder.vit if hasattr(encoder, "vit") else encoder


@torch.no_grad()
def get_features(
    encoder: torch.nn.Module,
    image_paths: list[Path],
    image_size: int,
    device: torch.device,
) -> tuple[list[np.ndarray], list[np.ndarray | None], list[np.ndarray | None]]:
    """Create attention maps and patch-token feature maps for the given images.

    Attention maps are the CLS-to-patch attention of the last block (averaged over heads); token maps
    are the norms of the final patch tokens.
    """
    vit = _find_vit(encoder).eval()

    rgbs = []
    attn_maps = []
    token_maps = []

    for p in image_paths:
        x, rgb = preprocess_image(p, image_size)
        x = x.unsqueeze(0).to(device)

        attn_map, token_map = extract_maps_from_activations(
            vit.get_last_selfattention(x),  # [1, heads, N, N]
            vit.forward_full(x),  # [1, N, C]
            out_h=image_size,
            out_w=image_size,
        )

        rgbs.append(rgb)
        attn_maps.append(attn_map)
        token_maps.append(token_map)

    return rgbs, attn_maps, token_maps
